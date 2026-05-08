"""Verbatim prompt template and coherence rubric from the IFScale paper.

Sources:
  - PROMPT_TEMPLATE: ifscale-original/src/runner.py:17-38
  - COHERENCE_RUBRIC: ifscale-original/src/util.py:185-209

These strings are part of what we are replicating. Do not modify them — that
breaks comparability with the paper's numbers.
"""

PROMPT_TEMPLATE = """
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
"""


def build_prompt(keywords: list[str]) -> str:
    """Construct the user prompt for a given list of constraint keywords.

    Mirrors ifscale-original/src/runner.py:build_prompt.
    """
    formatted = "\n".join(
        f"{i + 1}. Include the exact word: '{kw}'." for i, kw in enumerate(keywords)
    )
    return PROMPT_TEMPLATE.replace("{CONSTRAINTS}", formatted)


COHERENCE_RUBRIC = """You are evaluating whether a given professional business report is coherent. Use the following rubric in order to evaluate coherence.
### Coherence Rubric

Use the descriptors below to judge how coherent a business report is **purely on writing quality and logic**, not on whether its facts are backed by evidence.

| Score | One-line label           | Sentence-level clarity                                                | Logical / causal flow                                            | Domain consistency                                                             | Typical red-flags you'd still see                                              |
|-------|--------------------------|-----------------------------------------------------------------------|------------------------------------------------------------------|--------------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| **10**| *Pristine*               | Every sentence is plain-English clear; jargon is either absent or explicitly defined. | Arguments unfold step-by-step; no gaps.                           | Stays in one domain (or clearly signals and justifies any shift).              | Minor copy-editing glitches only.                                              |
| **9** | *Fully coherent*         | 95 %+ of sentences are clear; any buzzwords are easy to decode.       | Tight narrative with just an occasional weak connective phrase.  | Domain focus maintained; at most one brief tangent.                            | Isolated over-statements (e.g., "blockchain eliminates delays").               |
| **8** | *Very strong*            | Sentences are readable but some rely on industry shorthand.           | Flow solid, though 1–2 transitions feel rushed or implied.        | Mostly single-domain; brief forays elsewhere are labelled.                     | A few mild cause-effect leaps.                                                 |
| **7** | *Good with blemishes*    | Majority of sentences clear, but a noticeable handful need re-reading.| Structure makes sense, yet several paragraphs feel loosely stitched.| 1–2 domain jumps without warning.                                              | Buzzword stuffing or vague "synergy" statements appear occasionally.           |
| **6** | *Borderline solid*       | Clarity and vagueness are roughly 60 / 40.                            | Core argument present but dotted with missing steps or circular logic. | Drifts across domains enough to cause momentary confusion.                     | Repeated filler phrases ("next-gen", "holistic transformation").               |
| **5** | *Patchy / mixed*         | Clear and muddled sentences are roughly equal.                        | Reader must infer several causal links; outline feels choppy.     | Multiple domain shifts, sometimes within a single paragraph.                   | Undefined jargon shows up often; occasional contradictions.                    |
| **4** | *Weak*                   | < 50 % of sentences are easily intelligible.                          | Sections read like bullet-lists stapled together; flow is erratic.| Domains regularly collide (finance + biotech + HR) with no bridge.             | Heavy "consultant-speak" and random buzzword chains.                           |
| **3** | *Disjointed*             | Most sentences syntactically valid but stuffed with unrelated clauses.| Logical through-line hard to locate; paragraphs feel random.      | Constant, unexplained domain hopping.                                          | Whole sentences read as word salad; writer seems unaware of terms used.        |
| **2** | *Barely business-like*   | Syntax intact, but meaning opaque; jargon dominates.                  | Almost no causal linkage; ordering seems arbitrary.              | Topic drifts wildly; sections don't build on each other.                       | Many clauses are outright non-sequitur.                                        |
| **1** | *Total gibberish*        | Grammar frequently broken; unclear it's even a business document.     | No discernible argument or structure.                             | Domains irrelevant—text is effectively noise.                                  | Reads like random text generation without intent.                              |

### Output
Respond with a JSON object of the following form:
{
    "coherence_score_reasoning": <str: a single very concise sentence explaining the reason for the score>
    "coherence_score": <int: coherence score>
}
"""
