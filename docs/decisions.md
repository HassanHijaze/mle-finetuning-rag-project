# Decisions Log

Add new entries at the bottom. Do not rewrite old ones: if a decision changes, add an entry that names the one it replaces.

## Entry format

```text
## N. Title (YYYY-MM-DD)

- **Decision:** what we chose
- **Why:** the reason
- **Not picked:** the alternatives, and why not
- **Evidence:** file, number or run that supports it; say so if there is none yet
```

## 1. Shared retriever for all systems (2026-12-17)

- **Decision:** All RAG systems use the same index, top-k, threshold, prompt and cases. Only the generation side differs: (c) adds the citation fix, (d) adds the adapter.
- **Why:** Any difference in answers can then be traced to the model or the citation fix, not to better evidence.
- **Not picked:** Tuning retrieval separately for each system, because it would mix retrieval gains with adapter gains.
- **Evidence:** The brief requires it ("Comparable Answer Paths"). In the reference run retrieval was already perfect on `cases.json` (recall@3 and MRR 1.000), so the failures there came after retrieval.

## 2. Stress set frozen before any run (2026-12-17)

- **Decision:** `data/evaluation/stress.json` (18 cases) is fixed before any pipeline code exists. It is used only for the final evaluation, never for training, tuning or choosing the threshold.
- **Why:** Cases written after seeing results can be bent, even by accident, to favour one system. `cases.json` is also small (14 cases) and partly overlaps with the training examples.
- **Not picked:** Using only `cases.json`, which is too small and too close to training. Adding cases after the first run, which is open to bias.
- **Evidence:** SHA-256 of the file with LF line endings: `cf47ce39d71a13eaf9030b8b1441477549398cfb408ed6573b0fdbf1bec9fca6`. While drafting, the questions were compared with existing questions only; none was run through retrieval or a model.

## 3. Format-fixed baseline as a control (2026-12-17)

- **Decision:** Add system (c): baseline RAG that appends the top retrieved source ID when an answer has no citation. Invented IDs are still rejected. The hybrid must beat (c), not only (b).
- **Why:** If a few lines of code give the same gain as LoRA, the adapter is not worth its upkeep.
- **Not picked:** Comparing only (b) and (d), which cannot separate better answers from better formatting. Replacing invented IDs, which would hide a real failure.
- **Evidence:** In the reference run, citation rejections fell from 12/14 to 3/14 with LoRA, but raw coverage rose only from 0.500 to 0.600. Not yet known: how many of the 12 had no citation, which (c) can fix, and how many had an invented one, which it cannot.

## 4. Five seeds for LoRA (2026-12-17)

- **Decision:** Train the adapter with 5 random seeds. Report mean and min/max, and use the worst seed in the decision rule.
- **Why:** With 16 training examples and 32 test cases, one lucky or unlucky seed could change the conclusion.
- **Not picked:** One seed, which cannot show variation. Reporting the best seed, which overstates the result. Many more seeds, which cost more time for little extra certainty at this scale.
- **Evidence:** The reference run used one seed (42), so its variation is unknown. It trained in 14.4 seconds on Apple MPS, so 5 runs should be affordable; timing on this machine is not measured yet.

## 5. Threshold between off-topic and supported scores (2026-12-17)

- **Decision:** Set the threshold halfway between the highest off-topic score and the lowest supported score on `cases.json`, and document it with a plot. Near-miss questions that pass it must be handled by the model refusing.
- **Why:** Similarity shows that a question is on topic, not that the policy answers it. The threshold can filter off-topic questions; near-misses need the model to read the evidence.
- **Not picked:** A threshold that separates all supported from all unsupported cases, because the reference scores overlap. A higher threshold that blocks near-misses, because it would also block supported questions. Using `stress.json` to choose, because it is frozen for the final evaluation.
- **Evidence:** In the reference run the lowest supported score (0.525) is below the highest unsupported score (0.662). Our own scores and the plot come in Milestone 1; the gap between off-topic and supported scores is not confirmed yet.
- **Fallback (added 2026-12-17, before any run):** If the highest off-topic score is at or above the lowest supported score, set the threshold at the highest off-topic score + 0.01 and report which supported cases it blocks.

## 6. One refusal rule for all systems (2026-12-17)

- **Decision:** An answer counts as abstained if it contains "insufficient" or "manual review", ignoring case and with whitespace collapsed. The rule is the same for every system. Refusals are never citation-fixed and never citation-rejected.
- **Why:** Near-misses can pass the threshold, so a correct refusal by the model must be able to score. A fixed text rule is repeatable and treats every system alike.
- **Not picked:** Counting only threshold abstentions, because no system could then get a near-miss right once it passes. An LLM judge, because it is harder to reproduce.
- **Evidence:** Both phrases come from `response-style.md`, and `train-style-02` uses them. No run yet. Known limits: refusals in other words are missed, and an answer that only mentions a phrase counts as a refusal.

## 7. Retrieval metrics for two-source cases (2026-12-17)

- **Decision:** recall@k is the share of expected sources in the top k. hit@k means at least one expected source is in the top k. MRR uses the rank of the first expected source.
- **Why:** A two-source question needs both policies. Recall shows a missing one; hit@k shows whether retrieval found anything useful.
- **Not picked:** Counting one found source as full recall, because it hides a missing policy. Requiring all sources or scoring 0, because it hides partial success.
- **Evidence:** Three stress cases expect two sources; every supported case in `cases.json` expects one. For one-source cases recall@k and hit@k are equal, so results on `cases.json` stay comparable with the reference report.

## 8. Format-fixed hybrid and like-for-like rule (2026-12-17, replaces decision 3)

- **Decision:** Add system (e): (d) plus the same citation fix as (c). Keep (b) and (d) raw. The decision rule now compares (e) with (c), and (d) with (b). The full rule is in `docs/plan.md`.
- **Why:** Decision 3 compared a fixed baseline with an unfixed hybrid, so (d) could lose only because of a missing citation. With the fix on both sides, the remaining difference comes from the adapter.
- **Not picked:** Keeping (d) against (c), which is not like for like. Applying the fix to every system, which would hide how much of the LoRA gain is citation format.
- **Evidence:** In the reference run, the LoRA system still had 3 of 14 answers rejected for citations. Not yet known: how many of those had no citation, which the fix can repair. System (c) and the reasons for a control stay as in decision 3.

## 9. Refusal instruction in the shared prompt (2026-12-17)

- **Decision:** The shared prompt, identical for all RAG systems, includes: "If the evidence does not answer the question, say that the approved material is insufficient and escalate for manual review."
- **Why:** The refusal rule (decision 6) looks for exact phrases. Every RAG system must be told them, or LoRA has an advantage because it saw them in training.
- **Not picked:** Relying on retrieval of `response-style.md` to supply the wording, because it would reach the model only for some questions. A different prompt per system, because it would break the like-for-like comparison.
- **Evidence:** `train-style-02` teaches LoRA this wording. No run yet; whether the base model follows the instruction is unknown.
