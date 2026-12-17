# Project Plan

## Problem

Northstar's support assistant answers customer questions from approved policies. The question for this project: **is a LoRA adapter on top of the same RAG pipeline worth its training and maintenance cost?**

In the supplied reference run, baseline RAG had perfect retrieval (recall@3 and MRR 1.000) but 12 of its 14 answers were rejected for invalid citations. LoRA raised decision accuracy from 0.143 to 0.643, while raw term coverage only moved from 0.500 to 0.600. Much of the gain may therefore be citation format, which a few lines of code could also fix.

## Systems

All systems use the same cases. All RAG systems also share the retriever, threshold and prompt.

| System | Description | Purpose |
| --- | --- | --- |
| (a) base-only | No retrieval; optional | Shows the value of retrieval |
| (b) baseline RAG | Unchanged SmolLM2-135M-Instruct, raw output | Baseline required by the brief |
| (c) format-fixed baseline RAG | (b) plus the citation fix | Control: what does the fix achieve without LoRA? |
| (d) hybrid RAG + LoRA | (b) plus the adapter, raw output | Hybrid required by the brief |
| (e) format-fixed hybrid | (d) plus the same citation fix as (c) | The candidate: what does LoRA add beyond citation format? |

- **Citation fix:** if an answer has no `[source-id]`, append the top retrieved source ID. Invented IDs are still rejected.
- **Shared prompt:** identical for all RAG systems. It includes this refusal instruction: "If the evidence does not answer the question, say that the approved material is insufficient and escalate for manual review."
- **Seeds:** the adapter is trained with 5 random seeds. (d) and (e) use the same 5 adapters; report mean and min/max for both.

## Must never

- Answer without evidence above the threshold.
- Cite a source that was not retrieved.
- Add new policy facts to the training data; the supplied examples are used as given.
- Use evaluation or stress cases for training or tuning.

The supplied training answers already contain policy facts, so LoRA may partly memorise them instead of reading the evidence.

## Metrics

- **Retrieval, reported once, on supported cases:**
  - recall@k: share of the expected sources in the top k
  - hit@k: at least one expected source in the top k
  - MRR: based on the rank of the first expected source
- **Answers, reported per system:** required-term coverage, citation faithfulness, style compliance, decision accuracy, and latency per answer.
- **Term matching:** lower-case the text and collapse all whitespace before matching required and forbidden terms, for every system.
- **Refusals:** an answer counts as abstained if it contains "insufficient" or "manual review", after the same normalisation. The rule is the same for every system. Refusals are never citation-fixed and never citation-rejected.
- **Refusals on supported cases:** score 0 coverage and count as a wrong decision.
- **Overlap subset:** three evaluation cases nearly duplicate a training example. Their results are reported separately, alongside the all-cases results:
  - `train-shipping-01` / `eval-standard-shipping`
  - `train-subscription-02` / `eval-annual-refund`
  - `train-incident-02` / `eval-log-secrets`

## Decision rule (fixed before any run)

Evaluated on `cases.json` and `stress.json` together: 32 cases, 21 supported and 11 unsupported.

- **KEEP** if (e) beats (c) on decision accuracy AND on coverage (means over 5 seeds), AND the worst seed of (e) is at least equal to (c), AND the faithfulness of (e) is at least equal to (c).
- **REVISE** if either:
  - (e) beats (c) on the means, but the worst-seed or faithfulness condition fails; or
  - (d) beats (b), but (e) does not beat (c): the gain is citation format.
- **REJECT** otherwise.

How to read the rule:

- **"Beats"** always means by at least 2 cases' worth on both metrics: 2/32 (0.0625) for decision accuracy and 2/21 (0.095) for coverage, which is averaged over supported cases only.
- **Worst seed** is the lowest seed on each of those two metrics.
- **Faithfulness** of (e) is the mean over seeds.

## Threshold

- Set halfway between the highest off-topic score and the lowest supported score on `cases.json`, and documented with a plot.
- The off-topic cases are `eval-cafeteria` and `eval-bicycle`.
- Fallback: if the highest off-topic score is at or above the lowest supported score, set the threshold at the highest off-topic score + 0.01 and report which supported cases it blocks.
- Near-miss questions can score as high as supported ones. Those that pass the threshold must be handled by the model refusing.
- `stress.json` is never used to choose anything.

## To settle in Milestone 1

- **`response-style.md` in the index:** it stays indexed for now, although it is a writing guide and not a customer policy. Check where it ranks for supported and unsupported questions, then decide.

## Known data issues

The supplied files are used unchanged.

- **Train/evaluation overlap:** the three pairs listed under Metrics.
- **Policy facts in training answers:** see "Must never".
- **Terms split across lines:** `payment references`, `30 days` and `30 minutes` are broken by a line break in their sources. Whitespace normalisation handles this.
- **Questionable term:** `eval-packed-address` requires "carrier", but the policy mentions the carrier only after dispatch, not after packing.
- **Weak term:** `eval-annual-refund` requires "not", which matches almost any negative sentence.
- **Few refusal examples:** only `train-style-02` shows a refusal, so LoRA has little to learn refusing from.

## Milestones

| Milestone | Evidence it must produce |
| --- | --- |
| 1. Auditable data and retrieval | Validated training and evaluation records; sample chunks with source metadata; retrieval results for supported and unsupported questions; a documented threshold hypothesis |
| 2. Adapter training | Trainable parameter summary; loss history; adapter files saved separately from the base model; a command that reloads the adapter for inference |
| 3. Comparable systems | One baseline and one hybrid response for the same question and evidence; valid citations or a visible rejection; a supported abstention example |
| 4. Benchmark and recommendation | Shared held-out benchmark; aggregate and per-case comparison; failure analysis; a recommendation supported by measured results |
