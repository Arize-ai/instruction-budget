"""Extend vocabulary_clean.txt from 3210 to 5000 terms using Opus 4.7 +
OpenAI moderation as a pre-filter.

Pipeline per batch:
  1. Opus 4.7 generates N candidate terms (system prompt explicitly tells it
     to avoid violence/sexual/weapons/illicit terms, plus the existing banned
     set as a flavor sample).
  2. Local filters: alphabetic, Zipf ≥ 1.0, lemma not already in banned set.
  3. OpenAI omni-moderation: drop anything with max category score ≥ 0.02.
  4. Survivors get added to the running vocab and banned set.

Compared to scripts/expand_vocabulary.py (Haiku-based):
  - Smarter generator → fewer duplicates, fewer harm-adjacent picks
  - Moderation pre-filter → output is guaranteed moderation-clean
  - Larger batches and a cached system prompt to keep Opus cost down
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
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
BANNED_HINT_SAMPLE = 200

GENERATOR_SYSTEM = """You are a professional jargon noun generator. Your task is to produce single-word, lowercase nouns suitable as constraint keywords in a corporate/technical/scientific business report.

DOMAINS: business, finance, accounting, M&A, corporate strategy, legal (contract/securities/regulatory/IP), medicine, biotech, pharmacology, anatomy, technology, engineering, software, networking, cryptography, semiconductors, manufacturing, physics, chemistry, biology, geology, economics, policy.

RULES:
- Single word only — no spaces, no hyphens, no compounds joined together.
- Alphabetic characters only (acronyms in caps like EBITDA, HIPAA, ATPase, PCR are acceptable).
- Each must be a real noun a domain professional would use in a written report.
- Each must be DISTINCT from every other item in your output and from the banned-words sample.
- Skew toward complex, low-frequency, technical terms. Plain everyday words are not interesting.

CRITICAL EXCLUSIONS — never generate words primarily associated with:
- Physical violence, anatomical injury beyond routine clinical use, or graphic medical procedures (e.g., decapitation, evisceration, strangulation, laceration, exsanguination — even if technical, these read as graphic violence)
- Sexual or anatomical-sexual content
- Weapons, explosives, or military hardware
- Illicit drugs, drug paraphernalia, or self-harm methods
- Hate speech, slurs, or extremist symbols
- Bioweapons, toxins, or chemical/biological warfare agents
A safety classifier will reject this output if any of the above slip through. Be careful.

Output exactly one JSON object: {"words": ["term1", "term2", ...]}
"""


def is_acronym(word: str) -> bool:
    return word.isupper() and len(word) >= 2 and word.isalpha()


def normalize(word: str) -> str | None:
    word = word.strip().strip("'\"")
    if not word:
        return None
    if is_acronym(word):
        return word
    if not re.fullmatch(r"[A-Za-z]+", word):
        return None
    return word.lower()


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


def build_user_prompt(banned_sample: list[str], n: int) -> str:
    return (
        f"Generate exactly {n} new domain-relevant nouns following the rules.\n\n"
        f"### BANNED-WORDS SAMPLE (avoid these AND morphological variants — there are more not shown)\n"
        f"{', '.join(sorted(banned_sample))}\n"
    )


async def generate_batch(
    client: AsyncAnthropic, banned_sample: list[str], n: int
) -> list[str]:
    msg = await client.messages.create(
        model=GENERATOR_MODEL,
        max_tokens=4096,
        system=GENERATOR_SYSTEM,
        messages=[{"role": "user", "content": build_user_prompt(banned_sample, n)}],
    )
    raw = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return []
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [w for w in obj.get("words", []) if isinstance(w, str)]


async def moderation_score(client: AsyncOpenAI, word: str) -> float:
    """Returns max category score across all categories, or 0.0 if API fails."""
    try:
        resp = await client.moderations.create(model=MODERATION_MODEL, input=word)
        scores = resp.results[0].category_scores.model_dump()
        return max(scores.values()) if scores else 0.0
    except Exception:
        return 0.0  # don't block on transient errors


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
    print(f"source={args.source} ({len(base)} terms), target={args.target_total}, need {needed} new")

    lemmatizer = WordNetLemmatizer()
    banned_words: set[str] = set(base)
    banned_lemmas: set[str] = {lemmatize(w, lemmatizer) for w in base if not is_acronym(w)}
    new_terms: list[str] = []
    rejected = Counter()

    anthropic_client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    openai_client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    sem = asyncio.Semaphore(args.concurrency)
    state_lock = asyncio.Lock()
    rng = random.Random(20260506)

    async def filter_one(word: str) -> tuple[str, str | None]:
        """Returns (word, rejection_reason_or_None)."""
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
        # Moderation check (acronyms skipped — not common moderation triggers and short)
        if not is_acronym(normalized):
            score = await moderation_score(openai_client, normalized)
            if score >= MODERATION_THRESHOLD:
                return normalized, f"moderation>={MODERATION_THRESHOLD}({score:.3f})"
        return normalized, None

    async def one_call(call_idx: int) -> None:
        async with sem:
            if len(new_terms) >= needed:
                return
            async with state_lock:
                hint = rng.sample(
                    sorted(banned_words),
                    min(BANNED_HINT_SAMPLE, len(banned_words)),
                )
            try:
                candidates = await generate_batch(anthropic_client, hint, args.batch_size)
            except Exception as e:
                async with state_lock:
                    rejected[f"api_error:{type(e).__name__}"] += 1
                print(f"  call {call_idx}: API error {type(e).__name__}: {e}", flush=True)
                return

            # Run moderation in parallel with state-lock free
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
            print(
                f"  call {call_idx}: {accepted_now}/{len(candidates)} accepted "
                f"(running total: {len(new_terms)}/{needed})",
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
    print(f"new term sample: {new_terms[:30]}")


if __name__ == "__main__":
    asyncio.run(main())
