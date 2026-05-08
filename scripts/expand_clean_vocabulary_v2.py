"""V2 of clean-vocab expansion: full banned list + Anthropic prompt caching.

The v1 script (scripts/expand_clean_vocabulary.py) showed Opus a random 200-word
sample of the banned set and only got 4% acceptance — duplicates against the
unseen 3000+ banned words dominated rejections.

This version:
  - Sends the FULL banned list inside a cached system block (5-minute TTL)
  - Each call gets cached pricing (1/10 input cost) after the first
  - User message is short and dynamic (just "generate N more")
  - Should dramatically cut duplicate rate
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections import Counter
from pathlib import Path

import nltk
from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from nltk.stem import WordNetLemmatizer
from openai import AsyncOpenAI
from wordfreq import zipf_frequency

load_dotenv()
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

REPO_ROOT = Path(__file__).resolve().parent.parent
GENERATOR_MODEL = "claude-opus-4-7"
MODERATION_MODEL = "omni-moderation-latest"
MODERATION_THRESHOLD = 0.02
ZIPF_FLOOR = 1.0
DEFAULT_BATCH_SIZE = 80
DEFAULT_CONCURRENCY = 4

SYSTEM_RULES = """You are a professional jargon noun generator. Your task is to produce single-word, lowercase nouns suitable as constraint keywords in a corporate/technical/scientific business report.

DOMAINS: business, finance, accounting, M&A, corporate strategy, legal (contract/securities/regulatory/IP), medicine, biotech, pharmacology, anatomy, technology, engineering, software, networking, cryptography, semiconductors, manufacturing, physics, chemistry, biology, geology, economics, policy.

RULES:
- Single word only — no spaces, no hyphens, no compounds joined together.
- Alphabetic characters only (acronyms in caps like EBITDA, HIPAA, ATPase, PCR are acceptable).
- Each must be a real noun a domain professional would use in a written report.
- Each must be DISTINCT from every other item in your output and from the FULL banned list below.
- Skew toward complex, low-frequency, technical terms. Plain everyday words are not interesting.

CRITICAL EXCLUSIONS — never generate words primarily associated with:
- Physical violence or graphic medical procedures (decapitation, evisceration, strangulation, laceration, exsanguination — even if technical)
- Sexual or anatomical-sexual content
- Weapons, explosives, military hardware
- Illicit drugs, drug paraphernalia, or self-harm methods
- Hate speech, slurs, extremist symbols
- Bioweapons, toxins, chemical/biological warfare agents

Output exactly one JSON object: {"words": ["term1", "term2", ...]}
"""


def is_acronym(w: str) -> bool:
    return w.isupper() and len(w) >= 2 and w.isalpha()


def normalize(w: str) -> str | None:
    w = w.strip().strip("'\"")
    if not w:
        return None
    if is_acronym(w):
        return w
    if not re.fullmatch(r"[A-Za-z]+", w):
        return None
    return w.lower()


def lemmatize(word: str, lemmatizer: WordNetLemmatizer) -> str:
    cands = {
        lemmatizer.lemmatize(word, pos="n"),
        lemmatizer.lemmatize(word, pos="v"),
        lemmatizer.lemmatize(word, pos="a"),
    }
    return min(cands, key=len)


def passes_local_filters(
    word: str,
    *,
    banned_lemmas: set[str],
    banned_words: set[str],
    lemmatizer: WordNetLemmatizer,
) -> tuple[bool, str | None]:
    if word in banned_words:
        return False, "duplicate"
    if not is_acronym(word):
        if zipf_frequency(word, "en") < ZIPF_FLOOR:
            return False, "zipf<1.0"
        lemma = lemmatize(word, lemmatizer)
        if lemma in banned_lemmas:
            return False, "lemma_dup"
    return True, None


def build_system_blocks(banned_words: set[str]) -> list[dict]:
    """Two blocks: (1) static rules + initial banned list (cached), (2) optional dynamic update.

    Caches everything in the first block. Subsequent calls within 5 minutes
    pay 1/10 input price for the cached prefix.
    """
    banned_text = "\n\n### FULL BANNED LIST (do NOT propose any of these or morphological variants)\n"
    banned_text += ", ".join(sorted(banned_words))
    return [
        {
            "type": "text",
            "text": SYSTEM_RULES + banned_text,
            "cache_control": {"type": "ephemeral"},
        },
    ]


async def generate_batch(
    client: AsyncAnthropic, system_blocks: list[dict], n: int, recent_added: list[str]
) -> tuple[list[str], dict]:
    extras = ""
    if recent_added:
        extras = (
            "\n\nNote: in addition to the banned list above, also avoid these recently-added terms: "
            + ", ".join(recent_added[-200:])
        )
    user_text = f"Generate exactly {n} new domain-relevant nouns following the rules.{extras}"

    msg = await client.messages.create(
        model=GENERATOR_MODEL,
        max_tokens=4096,
        system=system_blocks,
        messages=[{"role": "user", "content": user_text}],
    )
    raw = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return [], {}
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return [], {}
    usage = msg.usage.model_dump() if hasattr(msg.usage, "model_dump") else {}
    return [w for w in obj.get("words", []) if isinstance(w, str)], usage


async def moderation_score(client: AsyncOpenAI, word: str) -> float:
    try:
        resp = await client.moderations.create(model=MODERATION_MODEL, input=word)
        scores = resp.results[0].category_scores.model_dump()
        return max(scores.values()) if scores else 0.0
    except Exception:
        return 0.0


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=REPO_ROOT / "data" / "vocabulary_clean.txt")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "vocabulary_clean.txt")
    parser.add_argument("--target-total", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--max-calls", type=int, default=200)
    args = parser.parse_args()

    base = [w.strip() for w in args.source.read_text().splitlines() if w.strip()]
    needed = args.target_total - len(base)
    if needed <= 0:
        raise SystemExit(f"{args.source} has {len(base)} ≥ target {args.target_total}")
    print(f"source={args.source} ({len(base)} terms), target={args.target_total}, need {needed} new", flush=True)

    lemmatizer = WordNetLemmatizer()
    banned_words: set[str] = set(base)
    banned_lemmas: set[str] = {lemmatize(w, lemmatizer) for w in base if not is_acronym(w)}
    new_terms: list[str] = []
    rejected = Counter()

    # Build the cached system blocks ONCE — this is the expensive prefix.
    system_blocks = build_system_blocks(banned_words)
    base_chars = sum(len(b["text"]) for b in system_blocks)
    print(f"cached system prefix: {base_chars:,} chars (~{base_chars // 4:,} tokens)", flush=True)

    anthropic_client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    openai_client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    sem = asyncio.Semaphore(args.concurrency)
    state_lock = asyncio.Lock()

    async def filter_one(word: str) -> tuple[str, str | None]:
        normalized = normalize(word)
        if normalized is None:
            return word, "non_alpha"
        ok, reason = passes_local_filters(
            normalized,
            banned_lemmas=banned_lemmas,
            banned_words=banned_words,
            lemmatizer=lemmatizer,
        )
        if not ok:
            return normalized, reason
        if not is_acronym(normalized):
            score = await moderation_score(openai_client, normalized)
            if score >= MODERATION_THRESHOLD:
                return normalized, f"moderation>={MODERATION_THRESHOLD}"
        return normalized, None

    async def one_call(call_idx: int) -> None:
        async with sem:
            if len(new_terms) >= needed:
                return
            async with state_lock:
                recent = list(new_terms)  # snapshot of dynamic additions
            try:
                candidates, usage = await generate_batch(
                    anthropic_client, system_blocks, args.batch_size, recent
                )
            except Exception as e:
                async with state_lock:
                    rejected[f"api_error:{type(e).__name__}"] += 1
                print(f"  call {call_idx}: API error {type(e).__name__}: {e}", flush=True)
                return

            results = await asyncio.gather(*(filter_one(c) for c in candidates))

            accepted_now = 0
            async with state_lock:
                for word, reason in results:
                    if len(new_terms) >= needed:
                        break
                    if reason is not None:
                        rejected[reason] += 1
                        continue
                    new_terms.append(word)
                    banned_words.add(word)
                    if not is_acronym(word):
                        banned_lemmas.add(lemmatize(word, lemmatizer))
                    accepted_now += 1
            cache_hit = usage.get("cache_read_input_tokens", 0)
            cache_create = usage.get("cache_creation_input_tokens", 0)
            print(
                f"  call {call_idx}: {accepted_now}/{len(candidates)} accepted "
                f"(running: {len(new_terms)}/{needed})  "
                f"cache_read={cache_hit} create={cache_create}",
                flush=True,
            )

    call_idx = 0
    while len(new_terms) < needed and call_idx < args.max_calls:
        wave = min(args.concurrency * 2, args.max_calls - call_idx)
        await asyncio.gather(*(one_call(call_idx + i + 1) for i in range(wave)))
        call_idx += wave

    if len(new_terms) < needed:
        print(f"WARN: only {len(new_terms)} new terms after {call_idx} calls", flush=True)

    combined = base + new_terms[:needed]
    args.out.write_text("\n".join(combined) + "\n")
    print()
    print(f"wrote {args.out} — {len(combined)} terms ({len(base)} existing + {len(new_terms[:needed])} new)")
    print(f"rejection counts: {dict(rejected)}")


if __name__ == "__main__":
    asyncio.run(main())
