"""Build a 10,000-term clean vocabulary by pulling from wordfreq's English
word-frequency list rather than asking an LLM to invent words.

The LLM-generation pipeline saturated around 5000 (Opus kept hitting words
already in the banned set). English has hundreds of thousands of words, so
the bottleneck was the generator, not the language. This script:

  1. Pulls top-N most-common English words (Zipf 1.0..4.5: jargon range).
  2. Drops anything already in our 5000-term clean vocab.
  3. Drops short / non-alpha / lemma-duplicate words.
  4. Scores the survivors with OpenAI moderation.
  5. Keeps those below the strict threshold (0.005).
  6. Writes vocabulary_huge.txt with the top-up to TARGET_TOTAL terms.

Output preserves the existing clean vocab as a prefix; new terms append.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

import nltk
from dotenv import load_dotenv
from nltk.stem import WordNetLemmatizer
from openai import AsyncOpenAI
from wordfreq import top_n_list, zipf_frequency

load_dotenv()
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_VOCAB = REPO_ROOT / "data" / "vocabulary_clean.txt"
DEFAULT_OUT = REPO_ROOT / "data" / "vocabulary_huge.txt"
DEFAULT_MOD_CACHE = REPO_ROOT / "data" / "vocabulary_huge_moderation.json"

ZIPF_MIN = 1.0
ZIPF_MAX = 4.5
MIN_LEN = 4
MOD_THRESHOLD = 0.005
DEFAULT_CONCURRENCY = 50
DEFAULT_PROBE = 30000  # how many of wordfreq's top to consider


def lemmatize(word: str, lemmatizer: WordNetLemmatizer) -> str:
    cands = {
        lemmatizer.lemmatize(word, pos="n"),
        lemmatizer.lemmatize(word, pos="v"),
        lemmatizer.lemmatize(word, pos="a"),
    }
    return min(cands, key=len)


async def score_one(client: AsyncOpenAI, word: str) -> float:
    try:
        resp = await client.moderations.create(model="omni-moderation-latest", input=word)
        scores = resp.results[0].category_scores.model_dump()
        return max(scores.values()) if scores else 0.0
    except Exception:
        return 1.0  # treat errors as "flag, skip"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-total", type=int, default=10000)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--probe", type=int, default=DEFAULT_PROBE,
                        help="how many of wordfreq's top words to consider")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    args = parser.parse_args()

    base = [w.strip() for w in SOURCE_VOCAB.read_text().splitlines() if w.strip()]
    needed = args.target_total - len(base)
    if needed <= 0:
        raise SystemExit(f"existing vocab has {len(base)} ≥ target {args.target_total}")
    print(f"existing: {len(base)} terms, need {needed} more")

    lemmatizer = WordNetLemmatizer()
    base_lower = {w.lower() for w in base}
    base_lemmas = {lemmatize(w.lower(), lemmatizer) for w in base if w == w.lower()}

    # Pull wordfreq candidates
    raw_candidates = top_n_list("en", args.probe)
    print(f"pulled top {args.probe} from wordfreq")

    # Filter to qualified candidates
    qualified: list[str] = []
    for w in raw_candidates:
        if not re.fullmatch(r"[a-z]+", w):
            continue
        if len(w) < MIN_LEN:
            continue
        z = zipf_frequency(w, "en")
        if not (ZIPF_MIN <= z <= ZIPF_MAX):
            continue
        if w in base_lower:
            continue
        lemma = lemmatize(w, lemmatizer)
        if lemma in base_lemmas:
            continue
        qualified.append(w)
    print(f"qualified after lexical filters: {len(qualified)}")

    # Cache moderation scores so re-runs are cheap
    cache: dict[str, float] = {}
    if DEFAULT_MOD_CACHE.exists():
        cache = {k: float(v) for k, v in json.loads(DEFAULT_MOD_CACHE.read_text()).items()}
        print(f"loaded {len(cache)} cached moderation scores")

    to_score = [w for w in qualified if w not in cache]
    print(f"scoring {len(to_score)} via OpenAI moderation (concurrency={args.concurrency})")

    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    sem = asyncio.Semaphore(args.concurrency)

    async def gated(w: str) -> None:
        async with sem:
            cache[w] = await score_one(client, w)

    # progress prints every 1000
    completed = 0

    async def gated_progress(w: str) -> None:
        nonlocal completed
        await gated(w)
        completed += 1
        if completed % 1000 == 0:
            print(f"  scored {completed}/{len(to_score)}")

    await asyncio.gather(*(gated_progress(w) for w in to_score))
    DEFAULT_MOD_CACHE.write_text(json.dumps(cache))

    # Final filter and append
    accepted: list[str] = []
    moderation_dropped = 0
    seen_lemmas = set(base_lemmas)
    for w in qualified:
        score = cache.get(w, 1.0)
        if score >= MOD_THRESHOLD:
            moderation_dropped += 1
            continue
        # Re-check lemma against accumulated accepted set (in case two
        # qualified candidates collapse to the same lemma)
        lemma = lemmatize(w, lemmatizer)
        if lemma in seen_lemmas:
            continue
        seen_lemmas.add(lemma)
        accepted.append(w)
        if len(accepted) >= needed:
            break

    print(f"accepted: {len(accepted)}, moderation_dropped: {moderation_dropped}")
    if len(accepted) < needed:
        print(f"WARN: only {len(accepted)} accepted (target {needed}); raise --probe or relax thresholds")

    combined = base + accepted[:needed]
    args.out.write_text("\n".join(combined) + "\n")
    print(f"\nwrote {args.out} — {len(combined)} terms ({len(base)} existing + {len(accepted[:needed])} new)")
    print(f"sample of new terms: {accepted[:30]}")


if __name__ == "__main__":
    asyncio.run(main())
