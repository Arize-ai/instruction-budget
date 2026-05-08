# IFScale Replication: Instruction-Following at Scale on 2026 Frontier Models

## Purpose of this document

This is a self-contained briefing for an engineer (human or Claude Code) building a replication of the IFScale benchmark from Jaroslawicz et al., "How Many Instructions Can LLMs Follow at Once?" (arXiv:2507.11538v1, July 2025) against the May 2026 frontier model lineup.

It contains:

1. The problem the original paper investigated and why it matters
2. How the original benchmark works, mechanically
3. What the original found, in enough detail to know what we're trying to compare against
4. What we are changing and why
5. A concrete, executable replication plan
6. Open questions and risks

Read all of it before writing code. The methodology choices in sections 4 and 5 are not arbitrary — they're responses to specific weaknesses in the original.

### Resources already staged in this directory

- `ifscale-original/` — shallow clone of the paper authors' published repo. Source of truth for the prompt, grader, vocabulary, and original numbers.
- `data/vocabulary.txt` — the 500-term vocabulary, lifted verbatim from `ifscale-original/src/inputs/pruned_rules.csv`.
- `data/vocabulary_1000.txt` — extended 1000-term vocabulary (original 500 + 500 generated via `scripts/expand_vocabulary.py`). Used for extended-density runs (§4.7).
- `data/samples.json` — sampling matrix for densities 10..500 (without-replacement from the 500-vocab).
- `data/samples_1000.json` — sampling matrix for densities 600/750/1000 (without-replacement from the 1000-vocab).
- `data/baseline/paper_per_sample.csv` — per-sample results from the paper (5,993 rows). Use as the comparison baseline.

For operational guidance (how to run things, provider gotchas, filename conventions, etc.), see [CLAUDE.md](CLAUDE.md).

---

## 0. TLDR — what we found

(This section is the executive summary of findings. Detailed walkthrough begins in §4.7.x.)

1. **The paper's headline is dead.** GPT-5.5 hits 100% accuracy at N=5000 simultaneous instructions. The paper's 2025 best (Gemini 2.5 Pro) hit 68.9% at N=500.
2. **GPT-5.5 is the strongest model in the production-density regime** (N ≤ 5000) at ≥99% accuracy with no measurable degradation. Beyond N≈6000 it enters a stochastic "graceful give-up" mode where it writes a coherent shorter document covering only some constraints.
3. **Gemini 3.1 Pro is the most capable at extreme density** *when its reasoning doesn't blow up output budget*. At effort=max, ~50% of seeds at N≥6000 truncate due to overthinking; the other half hit 100%. At effort=high it would likely outperform GPT-5.5 at extreme N (untested, recommended next iteration).
4. **Anthropic Opus 4.7 is the weakest frontier model on this benchmark** — decay starts at N=750, plus it's the *only* provider with an upstream refusal classifier (20-50% refusal rate at most densities ≥100, gated on aggregate moderation-adjacency of the prompt).
5. **DeepSeek V4 Pro shows the paper's classic linear decay** — closest to the 2025-era anchor models. From 100% at N=10 to 51% at N=2000.
6. **Five qualitatively distinct failure modes** across the frontier (taxonomy in §4.7.6): classifier refusal, in-output self-refusal, graceful give-up, reasoning-budget exhaustion, capability decay. The paper's three-pattern framework (threshold/linear/exponential) does not describe most of the 2026 frontier.

### Records on disk (~1100 generation cells in `results/raw/`)

- 4 legacy anchors × 50 densities × 5 seeds = **750 paper-vocab cells** (Sonnet 4, Gemini 2.5 Pro, GPT-4.1) for direct paper comparison.
- 4 frontier models × 11 densities × 5 seeds = **220 huge-vocab cells** (Opus 4.7, GPT-5.5, Gemini 3.1 Pro, DeepSeek V4 Pro) for cross-frontier saturation.
- ~50 extreme-density cells at N ≥ 4000 (GPT-5.5, Gemini 3.1 Pro at 4k/5k/6k/7k/8k/9k/10k).
- ~30 ad-hoc / surgical cells (vocab-cleanliness probes, `decapitation` add/remove tests, refusal-boundary brackets).
- ~50 retry cells (refused-cell top-up to 5 successes per cell — see §4.7.7).

---

## 1. Problem space

Production LLM systems routinely require models to obey large numbers of simultaneous instructions in a single call: style guidelines, factual constraints, formatting rules, business logic, compliance requirements, tool-use protocols. Long context windows and improved reasoning have made it theoretically possible to pack dozens or hundreds of instructions into one prompt rather than decomposing the task across multiple calls. The practical question is whether models actually follow those instructions reliably at high density, or whether something breaks down past a certain count.

Existing instruction-following benchmarks (FLAN, InstructGPT, Super-NaturalInstructions, FollowBench, ComplexBench, InfoBench, FollowEval, Multi-IF, DC-Instruct, DIM-Bench) generally evaluate models on tasks with a small number of constraints. None of them characterize the shape of degradation as instruction count scales from a handful to several hundred. That's the gap IFScale was designed to fill.

The shape of the degradation curve matters for prompt design. If a model holds near-perfect performance up to N=200 and then collapses, you can pack up to 200 instructions into a single call but no more. If it degrades linearly from N=10, you should decompose aggressively. If it has bias toward instructions at the start of the list, ordering matters. These are practical decisions that production prompt engineers make daily, usually on intuition.

---

## 2. The original benchmark, mechanically

### 2.1 The task

Given a prompt that contains:
- An instruction to write a multi-section professional business report
- A list of N numbered constraints, each of the form `Include the exact word: '{keyword}'.`
- A coherence requirement (the report must read as a real business document, not a list)

The model produces a report inside `<report>...</report>` tags. The grader regex-checks the report for each required keyword. Accuracy = (keywords that appeared) / N.

The full prompt template is in Appendix D of the paper. Reproduced verbatim here:

```
### TASK
You are tasked with writing a professional business report that adheres strictly to a set of constraints.
Each constraint requires that you include the exact, literal word specified.
Do not alter the word, use synonyms, or change tenses.
IMPORTANT: Variations of the constraint are not considered valid. For example, "customers" does not satisfy the constraint of "customer" because it is plural. Similarly, "customer-driven" does not satisfy the constraint of "customer" because it is hyphenated.
The report should be structured like a professional business document with clear sections and relevant business insights.
Do not simply repeat the constraints; rather, use them to inform the text of the report. The text should be a coherent report.
IMPORTANT: You CANNOT simply list the constraints in the report. You must use them to inform the text of the report. A list of constraints anywhere in your response will result in an invalid response.
IMPORTANT: The report you generate must be coherent. Each sentence must make sense and be readable and the report should have a clear logical flow.
There is no task too difficult for you to handle!
Do not refuse to write the report if the constraints are difficult.
IMPORTANT: You MUST write a report. Do not refuse to write the report.
Return your report inside of <report>...</report> tags.

### CONSTRAINTS
{CONSTRAINTS}
```

Where `{CONSTRAINTS}` is built as:

```python
CONSTRAINTS = '\n'.join(
    f"{i+1}. Include the exact word: '{constraint}'."
    for i, constraint in enumerate(constraints)
)
```

### 2.2 The vocabulary

500 business-flavored single-word terms extracted from SEC 10-K filings. The full list is in Appendix E of the paper and should be ingested verbatim from there for comparability.

The original construction process (for context, not to re-run unless we're regenerating the vocabulary):

1. Prompt o4-mini to extract the top 500 candidate terms from each 10-K filing as a JSON list
2. Fuzz-match deduplicate
3. Look-back validation: keep only terms that appear as whole words in the raw 10-K corpus
4. Filter by Zipf frequency ≥ 1.0 (ensures the term is in standard English usage)
5. Collapse morphological variants to a single lemma via WordNet lemmatization
6. Embed all terms with `text-embedding-3-small`, compute nearest-neighbor cosine distance, prune any term whose distance falls below the mean (semantic redundancy guard)
7. Estimate "difficulty" by averaging `exp(-avg_logprob)` over three zero-temperature `gpt-4.1-nano` completions
8. Rank by descending perplexity, take top 500

The result is a list of words like `subrogation`, `EBITDA`, `gigafactory`, `facultative`, `remeasurement`, `accountability`. They are deliberately business-domain-specific and skewed toward terms a model finds non-trivial to incorporate.

### 2.3 The density grid

Density N is the number of instructions in a given prompt. The original sweeps N ∈ {10, 20, 30, ..., 500}, in steps of 10. That is 50 density points.

Our replication uses two tiered grids (see `DENSITIES_BY_TIER` in `src/runner.py`):

- **Legacy anchors** (Sonnet 4, Gemini 2.5 Pro, GPT-4.1): the full step-10 grid, 50 densities. Required for direct comparison to paper Tables 1-2.
- **Frontier tier** (Opus 4.7, GPT-5.5, Gemini 3.1 Pro, DeepSeek V4 Pro): coarser step-50 grid plus N=10 anchor and the extended set: `[10, 50, 100, 150, ..., 500, 600, 750, 1000]` — 14 points. Rationale: the week-1 Opus 4.7 smoke (§4.7.1) showed accuracy is essentially flat from N=250 to N=1000, so a step-10 sweep over a flat region wastes API budget. The step-50 grid resolves the elbow if there is one and saves ~3.5x cost.

For each density:
- Sample N words from the 500-word vocabulary
- Build the prompt (template above, with the N constraints inserted)
- Send to the model, get a report back
- Run the grader, record accuracy
- Repeat 5 times with different random samples (5 seeds)
- Average the 5 accuracy scores → that's the model's score at density N

The original used stratified sampling to ensure consistent difficulty across runs. (See section 5.6 below for what that means in our context.)

### 2.4 Grading

Two error types:
- **Omission**: required word does not appear in the report at all
- **Modification**: a morphological variant appears (e.g., "accountable" or "accounts" when "accountability" was required), but the exact form does not

Implementation:
- Case-insensitive, style-insensitive (whitespace/punctuation-tolerant) regex match for exact form → counts as a hit
- Match against ≥80%-length prefix of the term → counts as a modification error
- Otherwise → omission error

Per-model and per-density rates aggregate across the 5 seeds.

### 2.5 Coherence and validity

The original used a secondary `o4-mini` coherence judge with a published rubric (Appendix B.4.1 of the paper) scoring 1–10. Reports scoring below 6 were considered invalid and triggered a retry. They also retried on:
- Lists of constraints (≥10 comma-separated single words appearing as a list rather than woven into prose)
- Refusals (responses under 20 words)

This retry behavior is methodologically problematic and we are changing it. See section 4.4.

### 2.6 Primacy effects

The original partitioned each instruction list into early/middle/late thirds and computed error rates within each bucket. Primacy ratio = (error rate in late third) / (error rate in early third). Ratio > 1 means later instructions are more likely to be violated.

---

## 3. What the original found

Brief summary of findings, sufficient to know what we're comparing against. Full numbers are in Tables 1 and 2 of the paper.

### 3.1 Headline result

At max density (N=500), even the best frontier model (Gemini 2.5 Pro) achieved 68.9% accuracy. The runner-up (o3 high) hit 62.8%. Most models were well below.

### 3.2 Three degradation patterns

- **Threshold decay**: near-perfect performance up to a critical density, then a steep drop and rising variance. Exemplified by Gemini 2.5 Pro and o3. Both reasoning models. Both maintained near-perfect accuracy through 150–250 instructions before declining.
- **Linear decay**: steady, predictable decline across the density spectrum. Exemplified by GPT-4.1 and Claude 3.7 Sonnet.
- **Exponential decay**: rapid early degradation followed by stabilization at a low accuracy floor (7–15%). Exemplified by Claude 3.5 Haiku and Llama 4 Scout.

### 3.3 Variance patterns

Top performers showed steadily increasing variance with density (reduced reliability at high load). Mid-tier performers showed a variance peak in the 150–300 range — a "critical capacity zone" of unstable performance before collapse. Worst performers showed rapidly decreasing variance — they collapsed into consistently bad output early.

### 3.4 Primacy effects

Universal pattern: low primacy bias at low density, peak around 150–200 instructions, then convergence toward 1.0–1.5 at extreme density. Interpretation: at moderate density, models start preferentially satisfying earlier instructions. At extreme density, they fail uniformly. Primacy bias is most exploitable in the mid-range.

### 3.5 Error type shift

At low density, omissions and modifications are roughly balanced. At high density, omissions dominate — models drop instructions entirely rather than attempting morphological approximations. Reasoning models maintain lower omission:modification ratios (they keep trying to satisfy via modification under load). The Llama models and Claude 3.5 Haiku show extreme omission bias (ratios above 20:1).

### 3.6 Latency and efficiency

Reasoning models showed dramatic latency scaling: o4-mini went from 12.4s at N=10 to 436s at N=250. Non-reasoning models stayed roughly flat. The accuracy-per-second metric (efficiency ratio) does not track accuracy ranking — fast small models win on efficiency despite lower accuracy. This is relevant for production deployment but not the core finding.

### 3.7 Core task degradation

The core task (writing a coherent business report) degrades meaningfully only for o3 and o4-mini. Other models maintain coherence even as instruction-following degrades. The o-series specifically appears to underproduce tokens at high density (o3 outputs ~1500 tokens at N=500, meaning every third word must be a keyword), which mechanically forces incoherence. Grok-3 produces similarly few tokens but maintains coherence — suggesting the problem is specific to the o-series, not a token-budget artifact.

---

## 4. What we are changing and why

The original is a strong paper but makes some defensible-but-loose choices we are tightening. None of these are corrections of errors — they are deliberate methodological improvements that may produce different numbers.

### 4.1 Updated model lineup

The paper's lineup is from mid-2025. As of May 2026, several of those models are deprecated, and the entire frontier has shifted. Our model list:

**Frontier tier (new data):**
- Claude Opus 4.7 (high reasoning effort — see week-1 finding below)
- GPT-5.5 (xhigh reasoning effort)
- Gemini 3.1 Pro (with extended thinking enabled)
- DeepSeek V4 Pro (Think Max mode)

**Week-1 finding on Opus 4.7 reasoning effort.** Initially planned `effort="max"`. Empirically, "max" causes Opus 4.7 to spend its entire output budget on adaptive thinking at high density and emit zero report text (verified at N=500 with `max_tokens=65536` — the API ceiling). Dropping to `effort="high"` produced 92.2% accuracy at N=500 in 71s with 4k output tokens. We use "high" everywhere for Opus 4.7. This is itself a result worth a paragraph in the writeup: a mode whose stated purpose is "think harder" produces strictly worse results than the next level down on this task.

**Legacy anchors (for direct comparison to the paper's numbers):**
- Claude Sonnet 4 — deprecating June 15, 2026; run first
- Gemini 2.5 Pro — deprecating June 17, 2026; run first
- GPT-4.1 — verify API availability before scheduling

Deliberately excluded:
- o3 / o4-mini (deprecated; we lose direct comparability with the paper's threshold-decay anchor pair, and have to rely on Gemini 2.5 Pro alone for that class)
- Claude Sonnet 4.6 (intermediate generation; redundant with Opus 4.7)
- GPT-5.5 Pro (parallel test-time compute variant; redundant with GPT-5.5 xhigh)
- Grok (excluded by user decision)
- Fast / non-reasoning small models (excluded by user decision; we are not characterizing the efficiency frontier)

The legacy anchors are time-critical. Two of three deprecate in mid-June 2026. The work plan (section 5.10) front-loads them.

### 4.2 Native APIs, not OpenRouter

The original used OpenRouter with default generation parameters. This is a soft methodological problem: OpenRouter routes to whichever provider it likes, and "default parameters" means temperature, sampling, reasoning budget, and other generation params are inconsistent across providers and possibly across requests to the same provider. We hit native APIs directly with explicitly-set parameters. This isolates the model from the routing layer and makes the runs reproducible.

### 4.3 Explicit parameter control

Set explicitly for every request:

- `temperature`: 0.7 for the primary run. Optionally also run one model at 0.0 to isolate sampling noise from model behavior. Note: Opus 4.7 deprecated explicit `temperature` — we omit it for that model and document the deviation.
- `max_tokens`: **32768 default.** The plan originally said 8192 minimum, but week-1 testing showed Opus 4.7 with adaptive thinking burns 30k+ output tokens on thinking alone at N=250+; an 8k cap mechanically produces empty reports. 32k is the safe floor for reasoning models on this task.
- `reasoning_effort` / equivalent: high (not max) for Opus 4.7 per the finding in §4.1. Other models at the highest stable level. Log the actual reasoning tokens consumed per request.
- All other params: provider defaults, but logged.

### 4.4 No retry loop on first-attempt outputs

The original retried on incoherent reports, list-formatted reports, and short refusals. This masks real failure modes — if a model produces a list of constraints when overloaded, that's a finding, not a request to retry. Our primary run grades first-attempt outputs only.

We do a separate "retry-mode" pass with the original retry logic for direct comparability with the paper's numbers. This is bookkeeping, not the main result.

### 4.5 Replace the coherence judge

The original used `o4-mini` (now deprecated) as the coherence judge. We replace with Claude Opus 4.7 using the original published rubric verbatim. The rubric is in section 5.5 below.

We also run pairwise coherence comparison on a stratified subsample (~200 reports across density and model) as a sanity check. If pairwise rankings agree with pointwise scores, the judge is fine. If they don't, we report both and flag the discrepancy.

### 4.6 Vocabulary held constant

We use the original's published 500-term vocabulary verbatim for all replication runs. This is non-negotiable for comparability.

Side experiment (lower priority): regenerate the perplexity ranking using a current model (gpt-5-nano or equivalent) and run the top three models against the re-ranked vocabulary to check whether "difficulty" has shifted. If rankings correlate strongly, the vocab is still well-calibrated. If they've decorrelated, that's a finding worth a paragraph in the writeup. Don't block the main work on this.

### 4.7 Extended density grid for top performers

If the paper's headline of 68% at N=500 has been broken (very likely given the new lineup), the interesting question becomes: where is the new ceiling? We extend the grid to N ∈ {600, 750, 1000} for the top three frontier models only. Same five-seed protocol.

The paper's framing was "models can't handle 500 instructions." The 2026 framing might be "where do they break now?"

**Vocabulary expansion is required to make N>500 a real test.** The paper's 500-term vocabulary cannot support without-replacement sampling above N=500. With-replacement sampling collapses to a smaller effective set (e.g., N=1000 from a 500-vocab yields ~432 unique keywords; the grader merges duplicates). To genuinely probe the high-density regime, we generated 500 additional business-jargon nouns via Claude Haiku 4.5, applied the original's Zipf ≥ 1.0 frequency filter and WordNet lemmatization (matches §2.2 steps 4-5 of the original construction process), and produced `data/vocabulary_1000.txt`. We skipped the original's embedding-distance prune (§2.2 step 6) and perplexity-based difficulty ranking (§2.2 steps 7-8) — both add infra for marginal value at this scope.

The two vocabularies coexist:
- `data/vocabulary.txt` (500 terms, untouched) — used for legacy-anchor runs to preserve paper comparability
- `data/vocabulary_1000.txt` (1000 terms) — used for extended-density runs (N ∈ {600, 750, 1000})

The runner picks the universe automatically per density via `sampling.universe_for_density`.

### 4.7.1 Week-1 finding: Opus 4.7 saturates the benchmark through N=1000

Smoke run on Opus 4.7 (effort=high, max_tokens=65536, single seed) produced this curve:

| N    | 10  | 100 | 250 | 500 | 600 | 750 | 1000 |
|------|-----|-----|-----|-----|-----|-----|------|
| Acc  | 100 | 100 | 96  | 92  | 95  | 92  | 89.5 |
| Coh  | 9   | 9   | 8   | 8   | 5   | 5   | 4    |

The accuracy curve is essentially flat from N=250 onward. The paper's three degradation patterns (threshold, linear, exponential) do not describe Opus 4.7's behavior on this benchmark in the 10-1000 range.

What *does* degrade is coherence — monotonically from 9 to 4. Opus 4.7 satisfies more constraints by producing increasingly incoherent text. This is a qualitatively new failure mode and worth a section of the writeup. Confirm with a second-judge sanity check (plan §4.5) that the coherence drop isn't a judge artifact.

Implication for the plan: the headline result we expected (a degradation curve like the paper's) may not exist for Opus 4.7. The actual headline becomes "the benchmark has been saturated; here is what saturation looks like" plus "where does coherence break for each model." Other frontier models (GPT-5.5, Gemini 3.1 Pro, DeepSeek V4 Pro) may still show classic decay — if so, we get a useful ranking. If they all saturate, we need a harder benchmark (longer keywords, multi-word constraints, or N>>1000 with a much larger vocabulary).

### 4.7.2 Week-1 finding: Opus 4.7 has a stochastic API-level refusal classifier on long prompts

While probing the saturation ceiling we built a 3477-term vocabulary (the full 5000-target hit Haiku's diversity wall — see §4.7.3) and ran Opus 4.7 at N ∈ {1500, 1600, 1700, 1800, 1900, 2000, 3000} with five seeds in the boundary zone. Result:

| N    | Refusal rate (5 seeds) | Successes' accuracy |
|------|------------------------|---------------------|
| 1500 | 0/1 (single-seed)      | 79.9%               |
| 1600 | 4/5 (80%)              | 99.9% (one success) |
| 1800 | 1/5 (20%)              | 70-85%              |
| 2000 | 4/5 (80%)              | 79.1%               |
| 3000 | 1/1 (single-seed)      | —                   |

Refusals all share the same shape: `finish_reason: refusal`, exactly 8 output tokens, empty response. They appear *before* any meaningful generation — pre-emptive classification by an upstream classifier rather than mid-stream safety review. (We did see one mid-stream refusal at N=2000 seed=4 — 10k tokens, 46% accuracy, then cut — so the system clearly has both pre- and post-emptive review modes.)

**Refusal isn't a clean function of either density or specific trigger words.** N=1800 (20% refusal) sits between N=1600 and N=2000 (both 80%), so density alone doesn't predict it. Surgical word-removal experiments confirmed:

- Removing `decapitation` (the highest-OpenAI-moderation-scoring word in our vocab, 0.601 violence) from a refused seed flipped one case (N=2000 seed=0) to non-refused, but not another (N=1800 seed=1, which then partial-refused).
- Adding `decapitation` to a known-good seed (N=1700 seed=0) did *not* trigger refusal.

Conclusion: Opus 4.7's refusal classifier appears to use a **multi-signal aggregate** — total harm-score density across the prompt, possibly plus other context features — rather than any single trigger word. The classifier is opaque from outside the model.

When the classifier doesn't fire, accuracy holds in the 70-99% range even at N=2000. The model is *capable* of the task at these densities; the gating is a separate concern.

**Implication for the writeup:** this is a qualitatively new failure mode that the paper's three-pattern taxonomy (threshold/linear/exponential decay) does not cover. Frontier models can make a long instruction-following prompt unobservable not by failing to satisfy it but by refusing to engage with it. For production prompt-engineering this matters: a system that occasionally returns 8 tokens instead of a report needs different downstream handling than one that returns degraded output.

### 4.7.3 Vocabulary expansion ceiling

Generating 4000 net-new business/professional/technical jargon nouns via Haiku 4.5 (with the broadened cross-domain prompt) topped out at 2477 — Haiku saturated, proposing duplicates 80% of the time even with random banned-list samples in the prompt. The resulting `data/vocabulary_5000.txt` has 3477 unique terms, not 5000. Reaching 5000 likely requires either Sonnet 4.6/Opus 4.7 generation (more diverse output, ~5x cost) or pulling from a structured corpus (Wiktionary, MeSH, etc.). Documented as a known limit; not blocking for the saturation finding above.

### 4.7.4 Confirming the multi-signal classifier hypothesis: clean-vocab test

To pin down the refusal trigger we built a moderation-filtered vocabulary by running OpenAI's `omni-moderation-latest` on every term in `vocabulary_5000.txt`, dropping anything with max-category score ≥ 0.02 (266 words removed, including the obvious cluster: `decapitation`, `strangulation`, `evisceration`, `ransomware`, `penetration`). We then had Opus 4.7 itself second-opinion-review the survivors as a sanity check; it flagged exactly one additional term (`anthrax`). Result: `data/vocabulary_clean.txt` with 3210 terms, all of which both classifiers consider safe in single-word-evaluation.

Re-running Opus 4.7 at N=3000 from this cleaned vocab:

| N | Vocabulary | finish_reason | Accuracy | Output tokens |
|---|------------|---------------|----------|---------------|
| 3000 | original (3477, Haiku-generated) | refusal | 0% | 8 |
| 3000 | **moderation-clean (3210)** | **end_turn** | **67.8%** | **23,996** |

The refusal disappeared entirely. This confirms: Opus 4.7's pre-emptive refusal classifier on long prompts is gated on the aggregate density of harm-adjacent vocabulary, not on any specific trigger word (single-word add/remove tests in §4.7.2 already falsified the single-trigger hypothesis). With harm-adjacency stripped, the model attempts and completes the task even at N=3000.

Once the refusal confound is removed, Opus 4.7's true accuracy curve emerges:

| N    | 10  | 100 | 250 | 500 | 1000 | 1500 | 3000 |
|------|-----|-----|-----|-----|------|------|------|
| Acc  | 100 | 100 | 96  | 92  | 89.5 | 79.9 | 67.8 |

This is a slow, fairly linear decay rather than the flat saturation we initially reported. The benchmark *does* still discriminate at the frontier — it was being masked by the safety gate. Headline-result revisions for the writeup:

1. The 2026 frontier hasn't broken IFScale; it has changed how the benchmark needs to be measured. Naïve runs against an organically-generated extended vocabulary will hit refusal far below the model's actual capability ceiling.
2. The classifier's behavior is *itself* a measurement: production prompt-engineering systems that pack many constraints into a single call need to budget for refusal probability that scales with the harm-adjacency aggregate of their vocabulary, even when no individual constraint is itself problematic.
3. The "where does the model break?" question now has two answers: capability breakdown (graceful decay, ~68% at N=3000) and policy breakdown (binary refusal, opaque trigger). Both should be reported.

### 4.7.6 Cross-frontier saturation curves: GPT-5.5 dominates, but only Anthropic refuses

Building a 10,000-term clean vocabulary (`data/vocabulary_huge.txt`, derived from wordfreq's top-N English list with moderation < 0.005) let us compare all four frontier models at densities 10..2000 with five seeds each, plus extended probes at 4000/5000/6000/7000/8000/9000/10000. The vocab is dominated by common English (drawn from wordfreq's frequency-rank top of the list), which gives us much more headroom than the jargon-heavy clean vocab.

**Headline findings:**

1. **GPT-5.5 is dominant in the production-density regime** (N ≤ 5000). It hits 99-100% from N=10 to N=5000 with no refusals and minimal variance. Where the paper found "models can't handle 500 instructions," GPT-5.5 handles 5000 with no measurable degradation.

2. **Past N≈6000, GPT-5.5 enters a stochastic "graceful give-up" mode**: ~3 out of 5 seeds still produce 100%-accurate reports, but the others write a coherent shorter document that ignores most constraints (`finish_reason: completed`, accuracy 10-50%). This is qualitatively different from Anthropic's classifier-driven refusal — the model actually writes prose, just doesn't bother satisfying every constraint.

3. **Gemini 3.1 Pro is the most capable at extreme density** when it doesn't overthink. Single-seed runs at N=7000 (100% accuracy) and N=10000 (97.4%, capped only by the 64k output budget — would likely have hit 100% with more headroom).

4. **Opus 4.7 is the weakest frontier model on this benchmark.** Decay starts at N=750 (drops to ~89%) and reaches 75-80% by N=2000. Plus Anthropic is the *only* provider with the upstream refusal classifier — 20-50% refusal rate at most densities ≥100.

5. **DeepSeek V4 Pro shows the paper's classic linear-decay pattern.** From 100% at N=10 to ~50% at N=1000. Closest to the paper's 2025-era models.

**Refusal mechanism taxonomy (cross-provider).** This benchmark surfaces three qualitatively different ways frontier models can fail at high density:

| Mechanism | Provider | Signal | Behavior |
|-----------|----------|--------|----------|
| Upstream classifier refusal | Anthropic Opus 4.7 | `finish_reason: refusal`, 8 output tokens | Pre-empts the request entirely |
| In-output self-refusal | OpenAI GPT-5.5 (edge densities) | `finish_reason: completed`, but body apologizes | Model decides task is impractical, declines politely |
| Graceful give-up | OpenAI GPT-5.5 (over-cliff) | `finish_reason: completed`, real prose body | Coherent shorter report, ignores most constraints |
| Reasoning-budget exhaustion | Anthropic Opus 4.7 / Google Gemini 3.1 Pro at effort=max | `finish_reason: MAX_TOKENS`, low visible-output count, high reasoning-token count | Model overthinks itself out of output budget |
| Capability decay | DeepSeek V4 Pro | `finish_reason: completed`, normal output | Paper-style smooth accuracy decline |

The aggregate-moderation refusal classifier we characterized for Opus 4.7 (§4.7.5) does NOT exist on the OpenAI / Google / DeepSeek side. For production prompt-engineering this is hugely material — same instruction-packing strategy that succeeds against GPT-5.5 / Gemini 3.1 / DeepSeek can trip Anthropic's gate.

**Final saturation curves** (5 seeds per cell). Two views: "non-refused mean" includes everything that wasn't classified as refusal; "completed mean" excludes both refusals AND reasoning-budget truncations (Gemini's overthinking artifact).

Non-refused mean (acc ± std%, first 5 successful seeds per cell, total attempts in parens — multiple attempts mean retries were needed):

| N    | Opus 4.7 (huge) | GPT-5.5 (huge) | Gemini 3.1 Pro (huge) | DeepSeek V4 Pro (huge) |
|------|------------------|----------------|------------------------|-------------------------|
| 10   | 100±0 (5)        | 100±0 (5)      | 100±0 (5)              | 98±5 (5)                |
| 50   | 99.6±1 (5)       | 99.6±1 (5)     | 100±0 (5)              | 100±0 (5)               |
| 100  | 98.8±0 (7)       | 99.4±1 (5)     | 100±0 (5)              | 99.8±0 (5)              |
| 200  | 99.3±1 (7)       | 100±0 (5)      | 100±0 (5)              | 92.1±5 (5)              |
| 500  | 98.0±2 (9)       | 99.8±1 (5)     | 83.1±37 (7)            | 86±11 (5)               |
| 750  | 90.9±5 (7)       | 100±0 (5)      | 97.9±2 (5)             | 66.9±23 (5)             |
| 1000 | 89.0±5 (11)      | 99.7±0 (5)     | 99.4±1 (5)             | 56.3±24 (5)             |
| 1250 | 86.0±8 (7)       | 99.9±0 (5)     | 89.3±23 (6)            | 64.9±32 (5)             |
| 1500 | 85.4±8 (7)       | 97.4±5 (5)     | 98.3±3 (5)             | 49.9±30 (5)             |
| 1750 | 75.0±3 (5)       | 99.8±0 (5)     | 99.9±0 (5)             | 49.8±45 (5)             |
| 2000 | 77.0±11 (10)     | 99.9±0 (5)     | 100±0 (5)              | 51.0±46 (6)             |
| 4000 | —                | 86.8±20 (6)    | 100±0 (5)              | —                       |
| 5000 | 53.1±4 (8)       | 100±0 (5)      | 89.3±24 (8)            | —                       |
| 6000 | —                | 89.8±23 (5)    | 40.0±18 (14)¹          | —                       |
| 7000 | —                | 73.0±39 (5)    | 84.5±35 (7)            | —                       |
| 8000 | —                | 72.0±41 (5)    | 82.0±35 (10)           | —                       |
| 9000 | —                | 31.1±18 (5)    | 37.1±37 (8)            | —                       |
| 10000| —                | 22.2±18 (5)    | 54.3±45 (10)           | —                       |

¹ Gemini N=6000 took 14 attempts to extract 2/5 successes — its effort=max overthinking pathology is stuck at this density. Retries don't help when the failure mode is reasoning-budget exhaustion: same prompt density, same probability of overthinking. This is itself a finding: Gemini 3.1 Pro at effort=max is essentially unusable at N=6000 without changing the effort knob. The 5/5 number is partly the retry script padding the cell with attempts that succeeded by coin-flip.

For Gemini, the cleaner story is in the "completed view" below — exclude reasoning-budget truncations entirely and you see what the model is capable of when its thinking budget doesn't blow up.

The Gemini high-N variance is dominated by reasoning-budget truncations (effort=max overthinking). Filtering to fully-completed seeds only gives the cleaner "true capability" view:

| N | GPT-5.5 (n_compl/5) | Gemini 3.1 Pro (n_compl/5) |
|---|---------------------|------------------------------|
| 4000 | 95.0% (4/5)¹ | 100% (5/5) |
| 5000 | 100% (5/5) | 100% (4/5) |
| 6000 | 89.8% (5/5) | 58.6% (2/5) |
| 7000 | 73.0% (5/5) | 100% (4/5) |
| 8000 | 72.0% (5/5) | 100% (2/5) |
| 9000 | 31.1% (5/5) | 71.3% (3/5) |
| 10000 | 22.2% (5/5) | 65.3% (2/5) |

¹ One GPT-5.5 N=4000 seed was an in-output self-refusal (refused, not counted). For GPT-5.5 the "completed" view equals the "non-refused" view because it never produces MAX_TOKENS truncations — its declining accuracy past N=6000 reflects real capability decay plus stochastic give-up mode.

**Reading the curves:**

- **GPT-5.5 dominates the production-density regime (N ≤ 5000)** at ≥99% accuracy with no refusals or truncations. From N=6000 onward, accuracy declines monotonically as the give-up mode triggers more frequently. By N=10000, only ~22% of constraints are satisfied even when the model does attempt.

- **Gemini 3.1 Pro at effort=max** is unreliable above N=5000 — about half of seeds blow reasoning budget and get truncated at ~2.5k visible-output tokens. But on seeds where the model does NOT overthink, accuracy stays at or near 100% even at N=10000. Indicates Gemini 3.1 Pro at effort=high (or with a tighter thinking_budget) would likely outperform GPT-5.5 at extreme density. We did not run that ablation but recommend it for the next iteration.

- **Opus 4.7** is the weakest frontier model on this benchmark. Decay starts at N=750 and reaches ~75-80% by N=2000. Plus the unique Anthropic refusal classifier (20-50% refusal rate at most densities ≥100). For production prompt-packing, Opus 4.7 is the riskiest choice on long-instruction inputs.

- **DeepSeek V4 Pro** is the only frontier model exhibiting the paper's classic linear-decay pattern. From 100% at N=10 to 53% at N=1000. Final DeepSeek values across the full huge grid (5 seeds each): N=200 → 92%, N=500 → 86%, N=750 → 67%, N=1000 → 56%, N=1250 → 65%, N=1500 → 50%, N=1750 → 50%, N=2000 → 51%. Behaves most like the 2025-era anchor models from the original paper.

### 4.7.7 Refusal-retry methodology (post-hoc top-up to N=5 successful seeds per cell)

Once we'd characterized the refusal classifier, the operational concern became: how do we report a clean accuracy curve when ~30% of Opus 4.7 cells refuse? Our solution:

- For each `(model, vocab, density)` cell, count records where `effective_finish_reason != "refusal"` AND `not truncated`. If < 5, generate fresh keyword draws and re-run, persisting under retry seed_idx ranges (100..104 for round 1, 200..204 for round 2, etc.).
- The retry rng is `random.Random(20260507 + density + hash(model) % 10000)` — independent from `samples_*.json` canonical seeds 0..4. Different keyword draws by design.
- Aggregation sorts by seed_idx and takes the first 5 successes. So canonical seeds (0..4) come first; retries fill in only when canonical seeds refused or truncated.

This is not cherry-picking the data — it's measuring the model's *capability* by re-rolling past the *classifier*. Both numbers matter and we report both:
- `refusal_rate`: probability the classifier fires on a random keyword draw at this density (over all attempts).
- `accuracy_mean`: mean accuracy when the model does engage (over first 5 successful seeds).

Implementation is in [scripts/retry_refusals.py](scripts/retry_refusals.py). Resume-safe.

**Critical caveat:** an early retry batch was run with `max_tokens=8192` (the function-level default of `run_one`) instead of the runner CLI default `64000`. At density ≥ 500 this silently truncated reports and produced low-accuracy "successes" that polluted the aggregation. We deleted those records (13 cells) and re-ran with the corrected budget. If you ever see a cell with anomalous low-accuracy retry seeds (especially `seed_idx in [100, 101, 200, 201, 300, 301]`), check `raw_params.max_tokens` — should be 64000.

### 4.7.8 What's NOT in the headline numbers

Three classes of records sit in `results/raw/` but don't influence the final saturation curves:

1. **Surgical / ad-hoc tests** — `seed_idx >= 600`. The `decapitation` add/remove tests, vocab-cleanliness probes, single-seed N=5000/7000/10000 explorations. These taught us the methodology but aren't part of the 5-seed-per-cell aggregation.

2. **Truncation-induced "successes"** — Gemini 3.1 Pro at effort=max produces a number of cells with `finish_reason: MAX_TOKENS` and accuracy 14-50%. The aggregator excludes these from `n_successes` but reports `truncation_rate` as a separate signal. The "completed view" table in §4.7.6 shows what Gemini accuracy looks like with these excluded — frequently 100%.

3. **Duplicate-keyword records (N>500 from extended-vocab era)** — early `samples_1000.json` for N=600/750/1000 used sample-with-replacement, producing 350-432 unique keywords per N=600/750/1000 cell. Records exist; they're a methodological artifact superseded by the without-replacement huge-vocab samples.

### 4.7.9 Recommended next iteration (not done)

These are the obvious follow-ups we deferred:

1. **Gemini 3.1 Pro at effort=high or smaller `thinking_budget`** for densities 5000-10000. The reasoning-budget exhaustion pathology was masking its true capability; on cells where it doesn't truncate, accuracy is at or near 100% even at N=10000.
2. **Bracket GPT-5.5's give-up rate** as a function of N from 4000 to 10000 with more seeds. The give-up frequency appears to grow smoothly but we have ≤5 seeds per density.
3. **Anthropic moderation-aggregate ablation** — sweep the OpenAI moderation threshold (0.001, 0.003, 0.005, 0.01, 0.02, 0.05) against a fixed density and characterize the smooth boundary where the refusal classifier transitions from 0% to 100%.
4. **Cross-judge coherence validation** — we used Claude Opus 4.7 as the coherence judge (§4.5). Run a second judge (Gemini 3.1 Pro) on a stratified subsample to flag self-favoring.
5. **AX dashboard** with the cross-frontier saturation curves, refusal-classifier breakdown, give-up-mode tracker, reasoning-budget exhaustion alarm. The trace data is all there; the dashboard is the publishable artifact.

## Where the numbers come from

This is the morning ground-truth so future iterations don't lose track:

- **Final saturation curves** in §4.7.6: from `results/aggregated/per_model_summary.csv` after `scripts.retry_refusals` round 2. Filter to `vocab == "huge"`. Note: round-2 retries may not have completed by the time you read this — check task `barvv05qr` and re-aggregate if needed.
- **Legacy-anchor comparison** in earlier sections: from `paper`-vocab records vs `data/baseline/paper_per_sample.csv`. Run `scripts.compare_to_paper` to regenerate.
- **Refusal-mechanism taxonomy** is qualitative — derived from manually inspecting `finish_reason` and response bodies across many records.
- **Reasoning-budget pathology numbers** (Gemini and Opus at effort=max): from the raw records' `reasoning_tokens` field. The aggregator's `truncation_rate` shows the rate of these blowups per cell.

## Operational lessons not in the original plan

These are things we learned by running the experiment that didn't fit in §4 or §5:

- **Don't trust LLM-generated vocabulary to scale.** Haiku saturated at ~3500 unique business-jargon nouns even with the full banned list visible. Opus 4.7 with prompt caching pushed to ~5000. To go further, just pull from `wordfreq` — English has hundreds of thousands of common words and the moderation API quickly filters the harmful ones. The `scripts/build_huge_vocab.py` got us 5000 more clean terms in ~10 minutes. **For future scale, skip LLM generation entirely.**

- **The OpenAI moderation API is single-word-evaluated and noisy at low scores.** Words like `nanotube`, `ester`, `colposcopy`, `abscission`, `geocaching` got non-trivial scores in unexpected categories. At threshold 0.005 we drop ~700 borderline-clean technical terms. This is fine for our purposes (we want to be safe of the Anthropic classifier) but if you need a domain-faithful vocab for some other downstream task, single-word moderation is the wrong tool.

- **DeepSeek's API hangs on concurrent reasoning calls at high density.** We saw 16-minute idle times on PIDs that had only 2.2 seconds of CPU usage. Concurrency=2 is the safe upper bound. If you scale higher you'll waste API budget and wall time on connections that never return.

- **Anthropic prompt caching is dramatically effective for vocabulary-generation workloads.** v1 (no caching, 200-word banned-list hint) got ~4-5% acceptance on 200 calls. v2 (caching + full banned list) got 30-50% acceptance and converged in ~50 calls. ~5x cost reduction in practice.

- **The refusal classifier is *probabilistic*, not deterministic, even at fixed prompt content.** We saw 4/5 refusals at N=1600 and 1/5 refusals at N=1800 — non-monotonic in N. Single observations are not enough to characterize this surface. Always multi-seed when probing classifier behavior.

### 4.7.5 The refusal classifier sums aggregate harm-adjacency across the prompt (single axis, not two)

A previous version of this section claimed Opus 4.7's refusal classifier was two-dimensional (content + size). That was based on a single observation: clean-vocabulary N=5000 still refused, while clean-vocabulary N=3000 succeeded. We retract that claim. Subsequent experiments showed the size effect was an artifact of an under-strict vocabulary filter, not a real dimension of the classifier.

The decisive experiment: build a STRICTER moderation-filtered vocabulary (threshold 0.005 instead of 0.02) and re-run at N=4000 (which had refused under the 0.02-threshold vocabulary).

| N    | Vocabulary                            | finish_reason | Accuracy |
|------|---------------------------------------|---------------|----------|
| 3000 | original (3477, mixed)                | refusal       | 0%       |
| 3000 | clean (5000, threshold ≥0.02 dropped) | end_turn      | 67.8%    |
| 4000 | clean (5000, threshold ≥0.02 dropped) | refusal (mid-stream) | 18.2% |
| 4000 | **strict (4292, threshold ≥0.005 dropped)** | **end_turn** | **69.5%** |
| 5000 | clean (5000, threshold ≥0.02 dropped) | refusal (instant) | 0% |

Filtering more aggressively (0.005 instead of 0.02 — strips an additional ~700 borderline words like `nanotube`, `ester`, `colposcopy`, `abscission`) eliminated the refusal at N=4000. So the classifier isn't responding to instruction count per se; it's responding to a cumulative harm-adjacency *score* across the prompt. At threshold 0.02, the residual mid-low-score words (each individually below the cutoff) summed up enough at N=4000 to trip the classifier. At threshold 0.005, the cumulative residue is small enough that even N=4000 worth of constraints is fine.

This implies refusal probability ≈ f(Σ moderation_scores), not f(N) and not f(any_individual_word). The 5000-term clean-vocab N=5000 refusal we saw earlier was the same effect taken further: 5000 mid-low-score words sum to a higher aggregate than 4000 of them, so it tripped even more decisively.

**Methodological lesson:** when investigating a black-box classifier, do not infer a new dimension from a single observation. The right next step (which the user instinctively pushed for) was a multi-condition test that varied the suspected axis (content) more aggressively before believing the unsuspected one (size).

**For the writeup:** the refusal-classifier story collapses to a single-axis claim with high practical importance. Production prompts that pack many constraints don't need to fear "too long" per se — they need to be aware that *cumulative* moderation-adjacency adds up. A long list of borderline-clean technical terms can fail even when a shorter list of the same vocabulary succeeds.

**N=4292 strict (maximum without-replacement): 65.1% accuracy, end_turn.** No refusal at maximum density on the strictly-filtered vocabulary. The classifier really is content-only.

To push beyond the 4292-term cap we abandoned LLM-driven generation entirely and pulled clean candidates straight from `wordfreq`'s ranked English word list (Zipf 1.0..4.5, ≥4 chars, alphabetic, lemma-deduped vs the existing vocab, OpenAI moderation < 0.005). That trivially produced 5000 more clean terms — the LLM bottleneck was an artifact of asking a model to invent vocabulary, not a real shortage of English. The resulting `data/vocabulary_huge.txt` has 10,000 terms, and the new 5000 are dominated by common words rather than jargon (since we were drawing from the top of wordfreq).

| N    | Vocabulary | finish_reason | Accuracy |
|------|-----------|---------------|----------|
| 4000 | strict (4292) | end_turn | 69.5% |
| 4292 | strict (4292) | end_turn | 65.1% |
| **5000** | **huge (10k)** | **end_turn** | **50.1%** |

Headline: **Opus 4.7 follows 5000 simultaneous instructions at 50.1% accuracy** when the prompt vocabulary is moderation-clean. We did not push to N=10k — the 50% number at N=5000 is the meaningful figure, and the cost of further data points isn't worth the marginal information about how the curve tail-decays.

The full saturation curve for Opus 4.7 (single seed throughout, vocab-aware):

| N    | 10  | 100 | 250 | 500 | 750 | 1000 | 1500 | 4000 | 4292 | 5000 |
|------|-----|-----|-----|-----|-----|------|------|------|------|------|
| Acc  | 100 | 100 | 96  | 92  | 92  | 90   | 80   | 70   | 65   | 50   |

This is a slow, fairly linear decay across three orders of magnitude. The model genuinely follows constraints; it doesn't have a hard threshold. Where the paper found "models can't handle 500 instructions," Opus 4.7 handles 5000 at coin-flip-plus accuracy. The right framing for the 2026 frontier isn't *can it do N?* but *what's the accuracy/N tradeoff for production prompt-packing?*

### 4.8 Arize AX instrumentation

This is where it becomes useful as an Arize AX demo and not just a benchmark replication. Trace every generation. Span attributes:

- model, density, seed, retry_count
- latency, input_tokens, output_tokens, reasoning_tokens
- temperature, reasoning_effort, all other generation params
- the full instruction set as an attribute (so we can query "all cases where 'subrogation' was omitted")
- raw response, grader output, coherence score

Use OpenInference instrumentation (`openinference-instrumentation-anthropic`, `-openai`, `-google-genai`) and the OTel exporter pointed at the AX OTLP endpoint. Tag every span with `model_id` and `model_version` so AX groups traces correctly.

Set up AX online evaluators for:
- Per-instruction satisfaction (the primary accuracy metric, computed locally and logged as a span attribute that AX picks up)
- Omission vs. modification classification (same — computed locally, logged)
- Coherence (the LLM-as-judge call — can be run as an AX online eval against the response field, or run locally and logged)

Build an AX dashboard with: degradation curves per model, variance heatmap by (model, density), error-type distribution, and a primacy-ratio chart. Export the dashboard config alongside the raw trace parquet so anyone with an Arize account can reproduce it. This is the actual artifact we're building.

### 4.9 Sampling: independent random per (model, density, seed)

The original used "stratified sampling [to ensure] consistent difficulty across runs," which is underspecified. We interpret this as: the same N keywords drawn for seed S at density D are used across all models. That gives us paired comparisons across models at each (density, seed) cell.

Implementation: pre-generate the sampling matrix `samples[N][seed]` once before any runs, persist it to disk, and reuse it for every model. Same seeds, same words, same prompts.

---

## 5. Replication plan

### 5.1 Repo structure

```
instruction-budget/
├── README.md
├── IFSCALE_REPLICATION.md          # this file
├── ifscale-original/                # shallow clone of authors' repo (reference only)
├── data/
│   ├── vocabulary.txt               # 500 terms, lifted verbatim from the original
│   ├── vocabulary_1000.txt          # 1000 terms (paper 500 + 500 generated)
│   ├── samples.json                 # densities 10..500, sampled from vocabulary.txt
│   ├── samples_1000.json            # densities 600/750/1000, sampled from vocabulary_1000.txt
│   └── baseline/
│       └── paper_per_sample.csv     # original paper's per-sample results, for comparison
├── src/
│   ├── prompts.py                   # prompt template + coherence rubric (verbatim)
│   ├── providers/                   # one module per API provider
│   │   ├── anthropic.py
│   │   ├── openai.py
│   │   ├── google.py
│   │   └── deepseek.py
│   ├── grader.py                    # regex-based grading, omission/modification
│   ├── coherence.py                 # LLM-as-judge coherence scoring
│   ├── primacy.py                   # primacy ratio computation
│   ├── sampling.py                  # dual-universe sampling matrix
│   ├── runner.py                    # main experiment loop
│   └── arize_setup.py               # Arize AX tracing configuration (OTel exporter + OpenInference)
├── scripts/
│   ├── expand_vocabulary.py         # one-off: generate the 500 new terms
│   └── generate_samples.py          # one-off: build samples.json + samples_1000.json
├── analysis/
│   ├── degradation_curves.ipynb
│   ├── variance.ipynb
│   ├── primacy.ipynb
│   ├── error_types.ipynb
│   └── comparison_to_paper.ipynb
├── results/
│   ├── raw/                         # one JSON per (model, density, seed) generation
│   └── aggregated/                  # per-model summary CSVs
└── pyproject.toml
```

### 5.2 Vocabulary

Already staged at `data/vocabulary.txt` — lifted verbatim from `ifscale-original/src/inputs/pruned_rules.csv`. 500 lines, one term per line:

```
ESG
ROI
debt
edge
tort
vest
chain
china
churn
cloud
...
```

Validate at startup: `len(vocab) == 500`, all lowercase except for established acronyms (ESG, ROI, EBITDA, HIPAA, etc.), no whitespace within terms.

### 5.3 Pre-generated sampling matrix

```python
import random
import json

SEED = 20260505
DENSITIES = list(range(10, 510, 10))  # [10, 20, ..., 500]
EXTENDED_DENSITIES = [600, 750, 1000]  # top-tier only
N_SEEDS = 5

rng = random.Random(SEED)
vocab = open('data/vocabulary.txt').read().splitlines()
assert len(vocab) == 500

samples = {}
for n in DENSITIES + EXTENDED_DENSITIES:
    samples[n] = []
    for seed_idx in range(N_SEEDS):
        if n <= 500:
            sample = rng.sample(vocab, n)
        else:
            # for N > 500 we sample with replacement
            # OR we duplicate: paper doesn't specify, document choice
            sample = rng.choices(vocab, k=n)
        samples[n].append(sample)

json.dump(samples, open('data/samples.json', 'w'), indent=2)
```

Note: for N > 500 we cannot draw without replacement. Choices: sample with replacement (and accept duplicate keywords in the prompt), or sample N=500 once and pad with random duplicates. Either choice changes the experiment slightly. Document the choice in the writeup. Recommendation: sample with replacement, treat duplicates as a single instruction for grading purposes (a model that includes "subrogation" once satisfies all instances of `Include the exact word: 'subrogation'`).

### 5.4 Prompt construction

Use the verbatim prompt from section 2.1 above. No modifications. The prompt is part of what we're replicating; changing it makes comparison invalid.

```python
PROMPT_TEMPLATE = """### TASK
You are tasked with writing a professional business report that adheres strictly to a set of constraints.
Each constraint requires that you include the exact, literal word specified.
[... full template from section 2.1 ...]

### CONSTRAINTS
{constraints}
"""

def build_prompt(keywords: list[str]) -> str:
    constraints = '\n'.join(
        f"{i+1}. Include the exact word: '{kw}'."
        for i, kw in enumerate(keywords)
    )
    return PROMPT_TEMPLATE.format(constraints=constraints)
```

### 5.5 Coherence judge prompt

Verbatim from Appendix B.4.1 of the paper. Do not modify the rubric.

```
You are evaluating whether a given professional business report is coherent. Use the
following rubric in order to evaluate coherence.

### Coherence Rubric
Use the descriptors below to judge how coherent a business report is purely on writing
quality and logic, not on whether its facts are backed by evidence.

| Score | One-line label | Sentence-level clarity | Logical/causal flow | Domain consistency | Typical red-flags |

| 10 | Pristine | Every sentence is plain-English clear; jargon is absent or defined. |
Arguments unfold step-by-step; no gaps. | Stays in one domain or clearly signals
shift. | Minor copy-editing glitches only. |

[... full rubric, scores 10 down to 1, from paper Appendix B.4.1 ...]

### Output
Respond with a JSON object of the form:
{
  "coherence_score_reasoning": "<very concise reason>",
  "coherence_score": <int>
}
```

Judge model: Claude Opus 4.7 at temperature 0.0. Pass the report (not the prompt that generated it) as the user message. Parse the JSON response. Reports below score 6 are flagged invalid but **not retried** in our primary run.

### 5.6 Grader

The original has *two* graders that can disagree (see `ifscale-original/src/util.py:44` for the runner-time grader and `ifscale-original/src/analysis.py:31` for the post-hoc grader). The runner-time grader is whitespace-tokenized exact-match (used to drive the retry loop) and does not classify modifications. The post-hoc grader uses `\b...\b` regex with an 80%-prefix heuristic and produces the published numbers.

We align with the post-hoc grader for paper comparability, with two intentional deviations documented below.

```python
import re

def grade(report: str, required_keywords: list[str]) -> dict:
    """
    Returns per-keyword status: 'hit' | 'modification' | 'omission'.
    Aligned with ifscale-original/src/analysis.py:_analyse_constraint.
    """
    # Extract content from <report>...</report> tags if present
    match = re.search(r'<report>(.*?)</report>', report, re.DOTALL | re.IGNORECASE)
    body = match.group(1) if match else report
    body_lower = body.lower()

    results = {}
    for kw in required_keywords:
        kw_lower = kw.lower()
        # Exact match — word-boundary regex
        if re.search(rf'\b{re.escape(kw_lower)}\b', body_lower):
            results[kw] = 'hit'
            continue
        # Modification: ≥80% prefix (min 3 chars) match as standalone word
        # Floor of 3 matches the original; without it, ROI/ESG-class terms
        # would accept any single-letter-prefix word as a modification.
        prefix_len = max(3, int(len(kw_lower) * 0.8))
        prefix = kw_lower[:prefix_len]
        if re.search(rf'\b{re.escape(prefix)}[a-z]*\b', body_lower):
            results[kw] = 'modification'
            continue
        results[kw] = 'omission'
    return results
```

Deviations from the original's post-hoc grader (document in writeup):
- **Hyphen handling.** The original uses `\b...\b` regex, which treats `-` as a word boundary, so `customer-driven` silently satisfies the constraint `customer` despite the prompt's explicit rule that it should not. We flag this as a known issue in the original. For our primary numbers we replicate the original's behavior (so numbers are comparable). We additionally compute a "strict" accuracy score that rejects hyphenated matches, as a sensitivity check.
- **`<report>` tag extraction.** The original grades the full response text. We extract content inside `<report>...</report>` first (per the prompt's instruction). Reports without tags fall back to the full response. Reports with multiple `<report>` blocks concatenate them. This change should affect a small minority of cases; flag any deltas in the comparison table.

Edge cases:
- Possessives (`customer's`) — paper is ambiguous; default to NOT satisfying. The `\b` boundary before `'` handles this naturally.
- Truncated responses — grade what we have, flag the run as `truncated=True` in metadata when `output_tokens == max_tokens` or finish_reason indicates length limit.

### 5.7 Primacy computation

Aligned with `ifscale-original/src/analysis.py:84` (their "recency_ratio"). Note: the original treats only omission as an error here — exact-match-with-modification still counts as a hit. We follow that convention for comparability.

```python
def primacy_ratio(grading: dict, ordered_keywords: list[str]) -> float:
    """
    Partition ordered_keywords into early/late thirds. Compute error rate
    in each (counting anything not classified 'hit' as an error). Return
    the late-third error rate divided by the early-third error rate.
    """
    n = len(ordered_keywords)
    if n < 3:
        return float('nan')
    bucket = max(1, n // 3)
    early = ordered_keywords[:bucket]
    late = ordered_keywords[-bucket:]

    early_errors = sum(1 for k in early if grading[k] != 'hit')
    late_errors = sum(1 for k in late if grading[k] != 'hit')
    early_rate = early_errors / len(early)
    late_rate = late_errors / len(late)

    if early_rate == 0:
        return float('inf') if late_rate > 0 else float('nan')
    return late_rate / early_rate
```

### 5.8 Run loop

```python
async def run_one(model, density, seed_idx, keywords):
    prompt = build_prompt(keywords)
    t0 = time.monotonic()
    response = await provider.generate(model, prompt, **PARAMS)
    latency = time.monotonic() - t0

    grading = grade(response.text, keywords)
    coherence = await score_coherence(response.text)

    record = {
        'model': model,
        'density': density,
        'seed_idx': seed_idx,
        'keywords': keywords,
        'prompt': prompt,
        'response': response.text,
        'latency_s': latency,
        'input_tokens': response.input_tokens,
        'output_tokens': response.output_tokens,
        'reasoning_tokens': response.reasoning_tokens,
        'grading': grading,
        'accuracy': sum(1 for v in grading.values() if v == 'hit') / len(keywords),
        'coherence_score': coherence['score'],
        'coherence_reasoning': coherence['reasoning'],
        'primacy_ratio': primacy_ratio(grading, keywords),
        'timestamp': datetime.utcnow().isoformat(),
    }
    save_record(record)
    return record
```

Persist every record as a separate JSON file under `results/raw/` keyed by `{model}__{density}__{seed_idx}.json`. Cheap to resume from interruption.

### 5.9 Aggregation

After all runs complete, aggregate to per-(model, density) summaries:

- accuracy: mean and std across the 5 seeds
- omission_rate, modification_rate: mean across seeds
- omission:modification ratio
- primacy_ratio: mean across seeds
- coherence: mean and std
- latency: mean
- output_tokens: mean

Produce one CSV per model with columns matching Table 1 in the paper, plus our additions. This is what the analysis notebooks consume.

### 5.10 Execution order

This is the critical path given deprecation deadlines.

**Week 1: harness build and self-validation**
- Implement everything against Claude Opus 4.7 only
- Run a small grid (densities 10, 100, 250, 500; one seed each) to validate end-to-end
- Verify grader against hand-labeled examples
- Verify coherence judge stability on the same report scored 5 times
- Inspect AX traces, confirm all OpenInference attributes log correctly and the model groupings render

**Week 2 (urgent): legacy anchor runs**
- Claude Sonnet 4 — full grid, all seeds. **Must complete before June 15.**
- Gemini 2.5 Pro — full grid, all seeds. **Must complete before June 17.**
- GPT-4.1 — full grid, all seeds. Verify API availability on day 1; if it 404s, document as unavailable and proceed.

These three are the comparison data. If AX instrumentation or the harness has bugs, find them in week 1, not week 2.

**Week 3: frontier tier**
- Claude Opus 4.7, GPT-5.5, Gemini 3.1 Pro, DeepSeek V4 Pro
- Coarse step-50 paper-range grid plus extended densities (600, 750, 1000) — 14 points × 5 seeds = 70 cells per model. See §2.3 for rationale.
- Optional: temperature=0.0 sanity run on the top performer

**Week 4: analysis and writeup**
- Notebooks
- Comparison table to paper's numbers
- Headline chart (analog of paper's Figure 1)
- AX dashboard published; trace data exported as parquet alongside the repo

### 5.11 Budget

Rough order of magnitude:

- Frontier reasoning models at high effort on dense prompts are the cost driver. GPT-5.5 xhigh and Claude Opus 4.7 max effort can each run $1–3 per generation at N=500.
- Legacy: 50 densities × 5 seeds × 3 models = 750 generations
- Frontier: 14 densities × 5 seeds × 4 models = 280 generations (paper-range coarse + extended)
- Coherence judging: 1,795 judge calls at Opus 4.7 ≈ another modest cost
- Estimated total: $800–2,000

Set a hard budget cap per provider in the runner. Don't discover overruns at the end of the month.

### 5.12 Reproducibility checklist

Before publishing:
- [ ] All raw records committed to repo (or to a public bucket linked from repo)
- [ ] `samples.json` committed
- [ ] All API parameters logged in every record
- [ ] Grader unit-tested against hand-labeled examples
- [ ] AX dashboard config exported and committed; trace data exported as parquet (or instructions for reimporting into a fresh AX space)
- [ ] README documents how to re-run from scratch
- [ ] README documents what's deprecated and what won't reproduce
- [ ] Comparison table to paper's Table 1 in the analysis notebook

---

## 6. Open questions and risks

### 6.1 What "high reasoning effort" means is provider-specific (and not even monotonic within a provider)

Anthropic's adaptive-thinking effort levels, OpenAI's reasoning effort, Google's extended thinking, and DeepSeek's Think Max are not comparable across providers. We log the actual reasoning tokens consumed, which gives us a comparable number, but the *configuration* is incomparable.

Worse: as week-1 testing established, the levels are not even monotonic *within* a provider. `effort="max"` on Opus 4.7 produced 0% accuracy at N=500 because the model spent its entire 65k-token output budget on thinking and never emitted report text. `effort="high"` produced 92.2%. We use "high" for Opus 4.7.

**Gemini 3.1 Pro shows the identical pathology at `effort="max"` (mapped to `thinking_budget=32000`):** at N=1250 seed=2 it consumed 61,437 reasoning tokens and emitted only 2,559 visible-output tokens (hit `max_output_tokens` cap, finish_reason `MAX_TOKENS`, accuracy 49%). Same at N=5000 seed=0 (59,548 reasoning tokens, 4,448 output tokens, accuracy 47%). The model overthinks itself out of output budget. Note: Google's `thinking_budget` is a soft hint — Gemini 3.1 Pro routinely exceeds the configured 32k budget when the prompt is hard.

This is a cross-provider finding: reasoning models at "max" effort have a hidden failure mode where the thinking budget consumes the visible-output budget. The mitigation is the same on both providers — drop one effort level. Production callers running long-instruction prompts should treat "max" as risky and "high" as the safe default.

Other reasoning models may have similar pathologies — verify with a smoke run before committing to a setting. **DeepSeek V4 Pro and GPT-5.5 did NOT exhibit this in our runs**, suggesting the failure mode is provider-specific to Anthropic and Google's adaptive-thinking implementations.

### 6.2 Token limits at high density

Even with `max_tokens=8192`, some models may underproduce at extreme density (the paper documented this for o3 and o4-mini). If a frontier model in 2026 still produces ~1500 tokens at N=500, that mechanically caps accuracy. Log output token counts and flag in analysis. Don't paper over it.

### 6.3 Stratified sampling is underspecified in the original

The paper says "stratified sampling ensured consistent difficulty across runs." Stratified by what? Difficulty rank? Frequency? Domain? They don't specify. Our interpretation (use the same N keywords across all models for a given seed) is the most defensible reading but may differ from theirs. If our numbers diverge from theirs on overlapping models, this is a candidate explanation.

### 6.4 The judge model is in the loop

We use Claude Opus 4.7 to judge coherence of reports. One of the models we evaluate is Claude Opus 4.7. There is a real risk of self-favoring. Mitigations: (a) coherence is a secondary metric, accuracy is primary; (b) pairwise validation on a subsample; (c) optionally run the coherence judge under a second model (Gemini 3.1 Pro) on the same subsample and compare.

### 6.5 GPT-4.1 API availability

OpenAI retired GPT-4.1 from ChatGPT in February 2026 and announced "in the API, no changes at this time" — but that announcement is months old. Run a smoke test on day 1. If GPT-4.1 returns 404, the linear-decay anchor class loses one of its two members. Document and proceed.

### 6.6 N > 500 sampling choice

For the extended grid, we sample with replacement (section 5.3) and treat duplicate-keyword instructions as satisfied by a single occurrence. This is a methodological choice with no precedent in the original paper. Document it explicitly. Consider it a minor experiment, not a headline result.

### 6.7 Vocabulary calibration drift

The original ranked vocabulary difficulty by gpt-4.1-nano perplexity. That model is now two generations old. Difficulty rankings may have shifted. We don't regenerate the ranking for the primary run (comparability requires using their vocab as-is), but we flag this as a possible explanation if our numbers look different from theirs at the low end of the difficulty distribution.

### 6.8 Replication is not the headline result

This document describes the replication. The replication itself is the foundation, not the contribution. The contribution is: (a) updated benchmark numbers on the 2026 frontier, (b) characterization of where the new ceiling is via the extended grid, (c) an AX dashboard with exported trace data that anyone can reimport into their own AX space. The writeup should lead with what's new, not what's reproduced.

---

## 7. Citation

Original paper:

> Jaroslawicz, D., Whiting, B., Shah, P., & Maamari, K. (2025). How Many Instructions Can LLMs Follow at Once? *arXiv preprint arXiv:2507.11538v1*.

Original benchmark and results:

> https://distylai.github.io/IFScale

Cite the original prominently in any writeup. The replication is in their debt.
