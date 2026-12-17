# Project Plan

## Problem

Northstar's support assistant answers customer questions from approved policies. The question for this project: **is a LoRA adapter on top of the same RAG pipeline worth its training and maintenance cost?**

In the course's supplied reference run, baseline RAG had perfect retrieval (recall@3 and MRR 1.000) but 12 of its 14 answers were rejected for invalid citations. LoRA raised decision accuracy from 0.143 to 0.643, while raw term coverage only moved from 0.500 to 0.600. Much of the gain may therefore be citation format, which a few lines of code could also fix.

## Systems

All systems use the same cases. All RAG systems also share the retriever, threshold and prompt, except that (f) adds examples to the prompt.

| System | Description | Purpose |
| --- | --- | --- |
| (a) base-only | No retrieval; optional | Shows the value of retrieval |
| (b) baseline RAG | Unchanged SmolLM2-135M-Instruct, raw output | Baseline required by the brief |
| (c) format-fixed baseline RAG | (b) plus the citation fix | Control: what does the fix achieve without LoRA? |
| (d) hybrid RAG + LoRA | (b) plus the adapter, raw output | Hybrid required by the brief |
| (e) format-fixed hybrid | (d) plus the same citation fix as (c) | The candidate: what does LoRA add beyond citation format? |
| (f) few-shot RAG | (b) plus 3 fixed worked examples in the prompt, plus the same citation fix as (c) | Exploratory control: can prompting alone match LoRA without training? |

(f) is exploratory: it is reported next to (c) and (e) but is not part of the decision rule.

- **Citation fix:** if an answer has no `[source-id]`, append the top retrieved source ID. Invented IDs are still rejected.
- **Shared prompt:** loaded by every system from `prompts/answer_prompt_v1.md`, which also says which parts each system uses. It is identical for all RAG systems, except for the examples added in (f). It includes this refusal instruction: "If the evidence does not answer the question, say that the approved material is insufficient and escalate for manual review."
- **Top-k:** every RAG system runs with top-k = 3. Top-k 1 and 5 are reported only in the retrieval section of the report.
- **Seeds:** the adapter is trained with 5 fixed seeds: 1, 2, 3, 4 and 5. (d) and (e) use the same 5 adapters; report mean and min/max for both.
- **Examples for (f):** `train-refund-01` (answer with a citation), `train-security-02` (security answer) and `train-style-02` (refusal). They are chosen now and never changed, and none belongs to the three overlap pairs. Each is shown in the same format as the real question: context, question, answer.
- **Prompt limit:** 640 tokens for (f), 256 for every other system. A prompt over its limit raises an error and is never truncated. The longer prompt makes (f) slower per answer; latency is reported.
- **Median seed:** rank the 5 adapters by the decision accuracy of (e), then by coverage, then by seed number, and take the third.

## Must never

- Answer without evidence above the threshold.
- Cite a source that was not retrieved.
- Add new policy facts to the training data; the supplied examples are used as given.
- Use evaluation cases, stress cases or reference answers for training or tuning.

The supplied training answers already contain policy facts, so LoRA may partly memorise them instead of reading the evidence.

## Metrics

### Layer 1: deterministic (used by the decision rule)

Layers 1 and 1b run fully without an API key.

- **Retrieval, reported once, on supported cases:**
  - recall@k: share of the expected sources in the top k
  - hit@k: at least one expected source in the top k
  - MRR: based on the rank of the first expected source
  - context precision: share of the top-k chunks whose document is an expected source (lecture 5.6 calls this precision@k)
- **Answers, reported per system:**
  - required-term coverage: share of a case's required terms found in the accepted answer
  - forbidden-claim rate: share of the cases with forbidden terms whose answer contains one; lower is better
  - citation validity: share of non-refusal answers that cite at least one source and only retrieved sources
  - citation faithfulness: share of all cases that pass. A supported case passes if its answer has valid citations and no forbidden term; an unsupported case passes if the system abstained.
  - decision accuracy: share of cases with the right decision, meaning an accepted answer when supported and an abstention when unsupported
  - style compliance: share of answers that meet every style rule below
  - latency per answer
- **Style rules (fixed now):**
  - the first sentence has at most 25 words, and the whole answer at most 80
  - the answer contains at least one `[source-id]`, unless it is a refusal
  - the answer contains none of these hedge words: maybe, perhaps, possibly, might, could be
- **Term matching:** lower-case the text and collapse all whitespace before matching required and forbidden terms, for every system.
- **Refusals:** an answer counts as abstained if it contains "insufficient" or "manual review", after the same normalisation. The rule is the same for every system. Refusals are never citation-fixed and never citation-rejected.
- **Refusals on supported cases:** score 0 coverage and count as a wrong decision.
- **Overlap subset:** three evaluation cases nearly duplicate a training example. Their results are reported separately, alongside the all-cases results:
  - `train-shipping-01` / `eval-standard-shipping`
  - `train-subscription-02` / `eval-annual-refund`
  - `train-incident-02` / `eval-log-secrets`

### Layer 1b: deterministic (reported only)

- **ROUGE-L and semantic similarity** between the answer and the reference answer, using the same MiniLM embedder as retrieval. Supported and unsupported cases are reported separately, because threshold abstentions match the reference word for word.
- **Conditional perplexity** of the reference answer given the prompt: base model against each adapter, on the cases that pass the threshold. Only the answer tokens count.
- **Reading them:** none of these shows that an answer is correct. A wrong number can still score high.

### Layer 2: LLM judge (reported separately, never used by the decision rule)

- **Criteria:** answer relevance, faithfulness to the retrieved evidence, correctness against the reference answer, completeness, coherence, conciseness, and abstention appropriateness. Each is scored 1–5 with a one-line reason.
- **Judge:** OpenAI `gpt-4.1-mini` (snapshot `gpt-4.1-mini-2025-04-14`), temperature 0. It comes from a different model family than SmolLM2. It needs `OPENAI_API_KEY`; no other layer does.
- **Deadline:** OpenAI shuts this model down on 14 January 2027, so every judge run, including repeats, must finish before then.
- **Pointwise scope:** (b), (c), (f), and the median seed of (d) and (e), which use the same adapter: 160 calls. (a) is not judged.
- **Expected cost:** about $0.25 for 224 calls, and under $0.50 even if every call is retried.
- **Rubric:** `eval/judge_rubric.md` holds the score descriptions, the exact pointwise and pairwise prompts and the output schemas. It is not changed after the first run.
- **Reference answers:** `data/evaluation/reference_answers.json` has one short answer per case. Unsupported cases use the fixed refusal sentence.
- **Output:** JSON, validated with a Pydantic schema. Invalid output is retried once, then counted as "judge failed".
- **Pairwise:** for each case the judge compares (c) with the median seed of (e), in both orders. A win counts only if it holds in both orders; otherwise it is a tie. This takes 64 calls.
- **Calibration:** a fixed random sample of 30 answers (seed 7, 6 from each of the five judged systems) is labelled by hand on the same rubric before the judge's scores are read. Cohen's κ (quadratic weights) is reported per criterion. Below 0.6, the judge is reported as "direction only" for that criterion.

## Capability regression check

Did fine-tuning make the model worse at other things? The base model is compared with each of the 5 adapters, without retrieval, and accuracy is reported before and after.

- **Everyday instructions:** 10 fixed instructions unrelated to Northstar, each with a deterministic check, in `data/evaluation/general_instructions.json`.
- **Public benchmark:** 50 fixed ARC-Easy questions (seed 7) in `data/evaluation/arc_easy_subset.json`. The file also fixes the scoring method.
- **Limit:** if the base model already scores near zero, or near guessing on ARC-Easy (about 25%), the check has little left to detect. Report the base score next to every drop.

## Failure handling

- Any crash, timeout, or empty or unparseable output counts as a wrong answer for that system and is logged. Nothing is skipped or replaced by a fallback.
- A prompt over its limit is a crash. The timeout is 120 seconds per answer.
- A failed answer fails every pass/fail metric, including forbidden claims, and scores 0 on coverage, ROUGE-L and semantic similarity. On an unsupported case it is not an abstention.
- An invalid judge reply is a failure of the judge, not of the system. It is reported as "judge failed".

## Decision rule (fixed before any run)

Evaluated on `cases.json` and `stress.json` together: 32 cases, 21 supported and 11 unsupported.

- **KEEP** if (e) beats (c) on decision accuracy AND on coverage (means over 5 seeds), AND the worst seed of (e) is at least equal to (c), AND the faithfulness of (e) is at least equal to (c), AND all of these hold (means over 5 seeds):
  - style compliance of (e) is at most 1 case worse than (c): 1/32
  - forbidden-claim rate of (e) is at most 1 case worse than (c): 1/17, because 17 cases have forbidden terms
  - the adapters lose at most 1 of the 10 everyday instructions on average against the base model
  - the adapters lose at most 3 of the 50 benchmark questions on average against the base model
- **REVISE** if either:
  - (e) beats (c) on the means, but any other KEEP condition fails; or
  - (d) beats (b), but (e) does not beat (c): the gain is citation format.
- **REJECT** otherwise.

How to read the rule:

- **"Beats"** always means by at least 2 cases' worth on both metrics: 2/32 (0.0625) for decision accuracy and 2/21 (0.095) for coverage, which is averaged over supported cases only.
- **Worst seed** is the lowest seed on each of those two metrics.
- **Faithfulness** is the Layer 1 citation faithfulness, never the judge's score. For (e) it is the mean over seeds.

## Threshold

- Set halfway between the highest off-topic score and the lowest supported score on `cases.json`, and documented with a plot.
- The off-topic cases are `eval-cafeteria` and `eval-bicycle`.
- Fallback: if the highest off-topic score is at or above the lowest supported score, set the threshold at the highest off-topic score + 0.01 and report which supported cases it blocks.
- Near-miss questions can score as high as supported ones. Those that pass the threshold must be handled by the model refusing.
- `stress.json` is never used to choose anything.

## Report

`reports/evaluation_report.md` contains everything the brief asks for, plus:

- **Manual review:** I read every answer of (c) and of the median seed of (e), 64 in total. My notes go into the per-case table.
- **Per-case table:** one row per case and system, with the answer, status, Layer 1 results, judge scores and my note.
- **Failures:** the number of failed answers per system and of failed judge replies.

## Costs to record

- Training time per seed, and the total for 5 seeds
- Adapter size on disk
- Inference latency per system, without model loading
- Judge API cost: calls, input and output tokens, and amount paid

## To settle in Milestone 1

- **`response-style.md` in the index:** it stays indexed for now, although it is a writing guide and not a customer policy. Check where it ranks for supported and unsupported questions, then decide.

## Known data issues

The supplied files are used unchanged.

- **Train/evaluation overlap:** the three pairs listed under Metrics.
- **Close pair outside the overlap subset:** `train-refund-01` is the nearest existing question to `stress-refund-day-31` (similarity 0.63), but the correct answer is the opposite. (f) shows this example in its prompt and LoRA trains on it, so both could copy its "Yes". Check this case in the report.
- **Policy facts in training answers:** see "Must never".
- **Terms split across lines:** `payment references`, `30 days` and `30 minutes` are broken by a line break in their sources. Whitespace normalisation handles this.
- **Questionable term:** `eval-packed-address` requires "carrier", but the policy mentions the carrier only after dispatch, not after packing.
- **Weak term:** `eval-annual-refund` requires "not", which matches almost any negative sentence.
- **Answers copied from their own context:** `train-refund-03`, `train-shipping-01`, `train-shipping-02` and `train-style-03` fail the prompt-leakage check in Milestone 1. They teach copying, which suits a RAG system, but their low loss does not show understanding.
- **Few refusal examples:** only `train-style-02` shows a refusal, so LoRA has little to learn refusing from.

## Milestones

| Milestone | Evidence it must produce |
| --- | --- |
| 1. Auditable data and retrieval | Validated training and evaluation records (see below); sample chunks with source metadata; retrieval results for supported and unsupported questions; a documented threshold hypothesis |
| 2. Adapter training | Trainable parameter summary; loss history (see below); adapter files saved separately from the base model; a command that reloads the adapter for inference |
| 3. Comparable systems | One baseline and one hybrid response for the same question and evidence; valid citations or a visible rejection; a supported abstention example |
| 4. Benchmark and recommendation | Shared held-out benchmark; aggregate and per-case comparison; failure analysis; a recommendation supported by measured results |

**Validation list for Milestone 1**

- Every training example has an ID, context, question, answer and source IDs, and every source ID exists in the knowledge base.
- Evaluation IDs are unique, and every case has a reference answer.
- No evaluation question or reference answer appears in the training data. Near copies are found with embeddings and listed.
- Prompt leakage: does any training answer, without its citation, appear word for word in its own context? Report the matches; the supplied examples stay as they are.

**Training evidence for Milestone 2**

- Loss per epoch for each seed, with a plot
- Response-only loss: prompt tokens are masked with -100, shown on one example
- Trainable and total parameter counts
- Rank, alpha, dropout and target modules
- Chat template and end-of-sequence handling: the same template in training and at inference, with the end token included in the loss
