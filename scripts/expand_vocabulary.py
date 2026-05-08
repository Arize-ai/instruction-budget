"""Generate a vocabulary file by extending an existing one.

Calls Claude Haiku 4.5 in parallel batches to produce candidate terms,
applies the original paper's Zipf ≥ 1.0 filter and WordNet
lemmatization/dedupe, and writes the union (existing + new) to disk.

Used twice in this project:
  - 500 → 1000: business-jargon prompt
  - 1000 → 5000: broadened "professional / technical / scientific jargon"
    prompt to find enough distinct nouns

The banned-list strategy: at large vocab sizes, dumping all banned words
into the prompt is expensive and ineffective (Haiku still proposes
duplicates regardless). We pass a small random sample as a flavor hint
and rely on local Python dedupe to enforce uniqueness.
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
from typing import Iterable

import nltk
from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from nltk.stem import WordNetLemmatizer
from wordfreq import zipf_frequency

load_dotenv()
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

REPO_ROOT = Path(__file__).resolve().parent.parent
GENERATOR_MODEL = "claude-haiku-4-5-20251001"
ZIPF_FLOOR = 1.0
DEFAULT_BATCH_SIZE = 50
DEFAULT_CONCURRENCY = 6
BANNED_HINT_SAMPLE = 100  # pass this many random banned words per call

PROMPTS = {
    "business": """You are a business-jargon noun generator. Your task is to produce single-word, lowercase business-jargon nouns suitable for a corporate business report.

Rules:
- Each item must be a single word — no spaces, no hyphens, no compounds joined together.
- Each item must be alphabetic only (no digits, no punctuation). Established acronyms in caps (e.g. EBITDA, HIPAA) are acceptable.
- Each item must be a noun used in real business writing.
- Each item must be DISTINCT from every other item in your output and from the banned-words sample.
- Skew toward complex, low-frequency, jargon-heavy terms — auditors, accountants, regulators, M&A bankers, healthcare administrators, and corporate counsel use these.

Output exactly one JSON object: {"words": ["term1", "term2", ...]}
""",
    "broad": """You are a professional jargon noun generator. Your task is to produce single-word, lowercase nouns drawn from any of the following domains:

  - business, finance, accounting, M&A, corporate strategy
  - legal (contract, securities, regulatory, IP, tort, constitutional)
  - medicine and biotech (clinical, pharmacology, anatomy, epidemiology)
  - technology and engineering (software, networking, cryptography, semiconductors, manufacturing)
  - science (physics, chemistry, biology, geology, astronomy)
  - economics and policy

Rules:
- Each item must be a single word — no spaces, no hyphens, no compounds joined together.
- Each item must be alphabetic only (no digits, no punctuation). Established acronyms in caps (e.g. EBITDA, HIPAA, ATPase, PCR) are acceptable.
- Each item must be a noun a domain professional would actually use in a written report.
- Each item must be DISTINCT from every other item in your output and from the banned-words sample.
- Skew toward complex, low-frequency, technical terms. Plain everyday words are not interesting.

Output exactly one JSON object: {"words": ["term1", "term2", ...]}
""",
}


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
    candidates = {
        lemmatizer.lemmatize(word, pos="n"),
        lemmatizer.lemmatize(word, pos="v"),
        lemmatizer.lemmatize(word, pos="a"),
    }
    return min(candidates, key=len)


def passes_filters(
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


def build_user_prompt(banned_sample: Iterable[str], n: int) -> str:
    sample_str = ", ".join(sorted(banned_sample))
    return (
        f"Generate exactly {n} new domain-relevant nouns following the rules.\n\n"
        f"### BANNED-WORDS SAMPLE (for flavor — there are more not shown)\n{sample_str}\n"
    )


async def generate_batch(
    client: AsyncAnthropic,
    system_prompt: str,
    banned_sample: list[str],
    n: int,
) -> list[str]:
    msg = await client.messages.create(
        model=GENERATOR_MODEL,
        max_tokens=4096,
        system=system_prompt,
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


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Existing vocab file")
    parser.add_argument("--out", type=Path, required=True, help="Output vocab file")
    parser.add_argument("--target-total", type=int, required=True, help="Total terms in --out")
    parser.add_argument("--prompt", choices=PROMPTS, default="broad")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--max-calls", type=int, default=400)
    args = parser.parse_args()

    base = [w.strip() for w in args.source.read_text().splitlines() if w.strip()]
    needed = args.target_total - len(base)
    if needed <= 0:
        raise SystemExit(f"{args.source} already has {len(base)} terms ≥ target {args.target_total}")

    print(f"source={args.source} ({len(base)} terms), target_total={args.target_total}, need {needed} new")
    print(f"prompt={args.prompt}, batch_size={args.batch_size}, concurrency={args.concurrency}")

    lemmatizer = WordNetLemmatizer()
    banned_words: set[str] = set(base)
    banned_lemmas: set[str] = {lemmatize(w, lemmatizer) for w in base if not is_acronym(w)}
    new_terms: list[str] = []
    rejected = Counter()

    client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    sem = asyncio.Semaphore(args.concurrency)
    state_lock = asyncio.Lock()
    prompt_text = PROMPTS[args.prompt]
    rng = random.Random(20260506)

    async def one_call(call_idx: int) -> None:
        async with sem:
            if len(new_terms) >= needed:
                return
            async with state_lock:
                hint_sample = rng.sample(
                    sorted(banned_words),
                    min(BANNED_HINT_SAMPLE, len(banned_words)),
                )
            try:
                candidates = await generate_batch(client, prompt_text, hint_sample, args.batch_size)
            except Exception as e:
                async with state_lock:
                    rejected[f"api_error:{type(e).__name__}"] += 1
                print(f"  call {call_idx}: error {type(e).__name__}: {e}")
                return

            accepted = 0
            async with state_lock:
                for c in candidates:
                    if len(new_terms) >= needed:
                        break
                    n = normalize(c)
                    if n is None:
                        rejected["non_alpha"] += 1
                        continue
                    ok, reason = passes_filters(
                        n,
                        banned_lemmas=banned_lemmas,
                        banned_words=banned_words,
                        lemmatizer=lemmatizer,
                    )
                    if not ok:
                        rejected[reason or "?"] += 1
                        continue
                    new_terms.append(n)
                    banned_words.add(n)
                    if not is_acronym(n):
                        banned_lemmas.add(lemmatize(n, lemmatizer))
                    accepted += 1
            print(
                f"  call {call_idx}: {accepted}/{len(candidates)} accepted "
                f"(running total: {len(new_terms)}/{needed})"
            )

    # Schedule calls in waves so we can stop early when we hit the target.
    call_idx = 0
    while len(new_terms) < needed and call_idx < args.max_calls:
        wave = min(args.concurrency * 2, args.max_calls - call_idx)
        await asyncio.gather(*(one_call(call_idx + i + 1) for i in range(wave)))
        call_idx += wave

    if len(new_terms) < needed:
        print(f"WARN: only generated {len(new_terms)} new terms after {call_idx} calls")

    combined = base + new_terms[:needed]
    args.out.write_text("\n".join(combined) + "\n")
    print()
    print(f"wrote {args.out} — {len(combined)} terms ({len(base)} existing + {len(new_terms[:needed])} new)")
    print(f"rejection counts: {dict(rejected)}")
    print(f"new term sample: {new_terms[:30]}")


if __name__ == "__main__":
    asyncio.run(main())
