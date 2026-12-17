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

## 10. Few-shot control (exploratory) (2026-12-17)

- **Decision:** Add system (f): (b) plus 3 fixed worked examples in the prompt, plus the same citation fix as (c). The examples are `train-refund-01`, `train-security-02` and `train-style-02`. (f) has a prompt limit of 640 tokens; every other system keeps 256. It is reported next to (c) and (e) but is not part of the decision rule. Its added examples are the only exception to the identical prompt in decisions 1 and 9.
- **Why:** It tests whether training is needed at all. The brief says few-shot prompting alone does not satisfy the LoRA requirement, so (f) is a control, not a replacement.
- **Not picked:** Choosing examples after seeing results, which is open to bias. Using examples that resemble evaluation cases, which would leak answers. Adding (f) to the decision rule after the rule was committed, which would change the test after it was fixed.
- **Evidence:** None yet. The examples were fixed before any run. Worst-case estimate with the project tokenizer: 524 tokens with paragraph chunks; 512 would fail, so 640 was set before any run.

## 11. Two metric layers, judge reported separately (2026-12-17)

- **Decision:** Layer 1 is deterministic, needs no API key and is the only layer the decision rule uses. Layer 2 is an LLM judge (`openai/gpt-oss-120b` on the Groq free tier, temperature 0) that scores seven criteria from 1 to 5 and is reported separately. 20 hand-labelled answers check the judge; below κ 0.6 a criterion is "direction only".
- **Why:** Fixed rules are repeatable but miss synonyms and cannot judge meaning. A judge can, but it can be wrong or change between runs, so it must not decide the outcome. The brief also asks for a separate judge metric and an evaluation path without a key.
- **Not picked:** Using judge scores in the decision rule, because they are less repeatable and depend on an outside service. Using SmolLM2 as the judge, because it would grade its own model family. Reporting judge scores without calibration, because nobody could tell how far to trust them.
- **Evidence:** None yet; no answer has been generated or judged. SHA-256 of `eval/judge_rubric.md` with LF line endings: `656edc5c0090c417ac5d6f93564bffdb004192a3d306d25121d8da22ec6ce866`.

## 12. Reference answers for every case (2026-12-17)

- **Decision:** `data/evaluation/reference_answers.json` holds one short answer for each of the 32 cases, written only from the expected source files, with citations. Unsupported cases get one fixed refusal sentence. The file is never used for training or tuning.
- **Why:** ROUGE-L, semantic similarity, perplexity and the judge all need a good answer to compare with. Fixing it now means it cannot be fitted to a system's output.
- **Not picked:** Giving the judge only labels and policy text, because it would have to work out the right answer itself. Reusing the refusal from `train-style-02`, because LoRA has seen that exact sentence in training.
- **Evidence:** All 32 answers pass our own Layer 1 rules for terms, citations, style and refusals. They were drafted by an AI assistant and still need a human check before the first run. SHA-256 (LF): `7b8f5880bacba21a19e91b5fccff86563a793139d0ace7de31f9b0e405ce4450`.

## 13. Metric layers and judge setup (2026-12-17, replaces decision 11)

- **Decision:** Layer 1 is deterministic and the only metric layer in the decision rule. Layer 1b (ROUGE-L, semantic similarity, perplexity) is deterministic and reported only. Layer 2 is the judge from decision 11, now with reference answers and Pydantic-validated JSON; invalid output is retried once, then counted as "judge failed". Calibration stays at 20 hand-labelled answers, with "direction only" below κ 0.6.
- **Why:** Each layer sees different failures: rules catch what we can write down, overlap shows drift from a good answer, and the judge reads meaning. Only the first is transparent enough to decide the outcome.
- **Not picked:** Putting ROUGE or similarity in the decision rule, because a wrong number barely changes the score. BLEU, because it adds little to ROUGE-L on answers this short. Filling in failed judge scores, because it would hide the failures.
- **Evidence:** Lectures 5.5 and 5.6 show fluent but wrong answers that overlap metrics miss. Lecture 5.5 suggests 30 to 50 labelled answers for checking a judge, so 20 gives only a rough κ. SHA-256 of `eval/judge_rubric.md` (LF), which replaces the one in decision 11: `9c6c1af98917fc44acdfc16b55e126705a4f20b570762300841313c3b2535608`.

## 14. Pairwise judging of (c) against (e) (2026-12-17)

- **Decision:** For each case the judge compares (c) with the median seed of (e), in both orders. A win counts only if it holds in both orders; otherwise it is a tie. Reported only.
- **Why:** The project asks which of two systems is better, and a direct comparison answers that. Judges can favour a position, so a win must survive the swap.
- **Not picked:** One order only, because position bias would go unseen. All 5 seeds, because it needs 320 calls instead of 64. The best seed, because it overstates the result.
- **Evidence:** Lectures 5.5 and 5.6 recommend judging both orders. No run yet.

## 15. Capability regression check (2026-12-17)

- **Decision:** Compare the base model with each adapter on 10 fixed everyday instructions and 50 fixed ARC-Easy questions, and report accuracy before and after.
- **Why:** Training on one task can make a model worse at others, and our own cases would not show it.
- **Not picked:** Skipping the check because RAG answers are the only use, since a damaged model can also fail on unusual questions. A full benchmark, because it takes longer and we only need a before/after comparison. A harder benchmark, because a 135M model may already be close to guessing.
- **Evidence:** Lecture 5.6 recommends these two checks before shipping a fine-tune. No run yet, so the base scores are unknown. SHA-256 (LF): `general_instructions.json` `5b407f37dd53aa9c54005daed69805959a14f5cd5a5d6300cf7c164790a1da6f`, `arc_easy_subset.json` `81774e92a92c8bff01659879fd5d52da56e4e38b7c69bfa32494a08fb65bef12`.

## 16. Extra KEEP condition: nothing important gets worse (2026-12-17, extends decision 8)

- **Decision:** KEEP also requires, as means over 5 seeds, that (e) is at most 1 case worse than (c) on style compliance and on forbidden-claim rate, and that the adapters lose at most 1 everyday instruction and at most 1 benchmark question. If only this condition fails, KEEP becomes REVISE.
- **Why:** A gain in accuracy is not worth keeping if the adapter breaks style, makes forbidden claims or forgets general skills. A margin of 1 allows for small noise.
- **Not picked:** No margin, because one changed answer could decide the project. REJECT on failure, because a real gain with a side effect is worth another attempt.
- **Evidence:** None yet; set before any run. 1 of 50 benchmark questions is a strict limit, because small changes to a model can move more answers than that.

## 17. Failures count as wrong answers (2026-12-17)

- **Decision:** Any crash, timeout (120 seconds), or empty or unparseable output is a wrong answer for that system and is logged. Nothing is skipped or replaced by a fallback. An invalid judge reply counts as "judge failed", not against the system.
- **Why:** Skipping failures would raise the score of the less reliable system.
- **Not picked:** Retrying the system until it works, because users would see the first failure. Counting an empty answer as an abstention, because a system could then score by saying nothing.
- **Evidence:** None yet. The reference run took about 0.7 seconds per answer, so 120 seconds only catches real hangs.

## 18. One versioned prompt file (2026-12-17)

- **Decision:** All systems and LoRA training load the prompt from `prompts/answer_prompt_v1.md`, which has 6 labelled parts. After the first run, any change means a new version and a new decision entry.
- **Why:** One file keeps the comparison fair and uses the same format in training and at inference. A version shows which prompt produced which result.
- **Not picked:** Prompt text inside the code, because it is easy to change without notice. Editing v1 in place, because old results would no longer match their prompt.
- **Evidence:** Lecture 5.2 recommends versioned prompts; lecture 5.5 recommends one template for training and use. Worst-case estimates with the project tokenizer and paragraph chunks: 249 of 256 tokens, and 545 of 640 for (f). The longest training example has 198 tokens. SHA-256 (LF): `f2161ef8a09b54045fa1032382d5fdc7d7d943dead09726ed0a941a8ba8086a2`.

## 19. OpenAI judge with a smaller scope (2026-12-17, replaces the Groq judge in decisions 11 and 13)

- **Decision:** The judge is OpenAI `gpt-4.1-mini`, pinned to `gpt-4.1-mini-2025-04-14`, temperature 0. It scores (b), (c), (f) and the median seed of (d) and (e) pointwise (160 calls), and compares (c) with the median seed of (e) in both orders (64 calls). Everything else in decision 13 stays. Layers 1 and 1b still need no key.
- **Why:** The Groq free tier limits tokens per day, so judging all 448 answers would take several days. The new scope runs in one session for a small cost and still covers every comparison we report.
- **Not picked:** Judging all 5 seeds, because Layer 1 already shows the spread between seeds. Judging (a), because it has no evidence to be faithful to. `gpt-6-luna`, OpenAI's suggested replacement, which has no shutdown date that we know of but was not checked for this task.
- **Evidence:** OpenAI lists $0.40 per million input tokens and $1.60 per million output tokens. With about 330,000 input and 60,000 output tokens (our estimate), the cost is about $0.25. OpenAI's deprecations page gives a shutdown date of 14 January 2027, so the judge scores cannot be reproduced after that. SHA-256 of `eval/judge_rubric.md` (LF), which replaces the one in decision 13: `501552cf7caee0a903b19fd4f5201685c7a37ba48e9059a2330778687c344c91`.

## 20. Wider benchmark margin in the KEEP condition (2026-12-17, replaces the regression limits in decision 16)

- **Decision:** The regression condition fails only if the mean drop across seeds is more than 3 of 50 benchmark questions, or more than 1 of 10 everyday instructions. The style and forbidden-claim limits in decision 16 stay.
- **Why:** On 50 questions, one standard error is about 3.5 questions when accuracy is near 50%. A drop of 1 or 2 questions cannot be told apart from noise.
- **Not picked:** Keeping the limit at 1 of 50, because noise alone could turn KEEP into REVISE. A wider limit, because it could hide a real loss.
- **Evidence:** Standard error = sqrt(0.5 × 0.5 / 50) = 0.071, or 3.5 questions. No run yet, so the base accuracy is unknown.

## 21. 30 hand-labelled answers (2026-12-17, replaces the sample size in decisions 11 and 13)

- **Decision:** 30 answers are labelled by hand instead of 20, with the same seed (7): 6 from each of the five judged systems.
- **Why:** More labels make κ more reliable, and equal numbers per system keep one system from dominating.
- **Not picked:** 20 labels, because κ would be very rough. 50 labels, because of the extra manual work.
- **Evidence:** Lecture 5.5 suggests starting with 30 to 50 expert-scored answers.

## 22. Report template fixed before any run (2026-12-17)

- **Decision:** `reports/evaluation_report.template.md` fixes the sections, tables and verdict checklist of the final report. The report is a filled-in copy. Every section and row stays, and missing values are marked "not run" with the reason.
- **Why:** With the layout fixed first, a bad result cannot be left out quietly, and the verdict follows the committed rule line by line.
- **Not picked:** Writing the report after seeing the results, because it invites showing only what looks good. Generating the whole report from code, because the failure analysis and manual notes need a person.
- **Evidence:** The template contains no results. Its checklist covers every condition of the decision rule in `docs/plan.md`, including the limits from decisions 16 and 20. SHA-256 (LF): `5c8f7fa7edefd7f242ba7960bb043c3734f0a174948f8dd2064a8b82ef8973cc`.

## 23. Fixed seeds and top-k (2026-12-17, completes decisions 1 and 4)

- **Decision:** The adapter is trained with seeds 1, 2, 3, 4 and 5. Every RAG system runs with top-k = 3. Top-k 1 and 5 are reported only in section 1 of the report.
- **Why:** Naming both now means a bad seed cannot be swapped out and top-k cannot be picked to suit the results.
- **Not picked:** Choosing seeds at run time, because nobody could check whether some were dropped. Choosing the best top-k after the retrieval results, because that would tune on the test cases. Top-k 5 for the systems, because the longer evidence would not fit the 256-token prompt limit in the worst case.
- **Evidence:** Top-k 3 is the default in `.env.example` and was used in the reference run. With three paragraph chunks, the worst-case prompt is already 249 of 256 tokens (decision 18). No run yet.

## 24. One chunk per paragraph, embedded with its title (2026-12-17)

- **Decision:** Each policy paragraph is one chunk with document ID, title, position and text. The embedded text is `title: paragraph`. The model sees only `[source-id] paragraph`, as the prompt file defines. A paragraph over 150 words raises an error.
- **Why:** The policies are short, and each paragraph covers one rule. The title gives a paragraph its topic when the text alone does not name it.
- **Not picked:** One chunk per file, because three files would not fit the 256-token prompt limit. Fixed-size chunks with overlap, because they can cut a rule in half. Splitting long paragraphs silently, because no current file needs it.
- **Evidence:** 6 files give 16 chunks. The choice was made before any scores were seen and was not compared with other options, so it was not tuned on the test cases.

## 25. `response-style.md` stays in the index (2026-12-17)

- **Decision:** Keep `response-style.md` indexed. This settles the open point for Milestone 1 in the plan.
- **Why:** It does no harm on `cases.json`: its chunks never take a place in the top 3.
- **Not picked:** Excluding it, because that would change nothing in the results and would move away from the supplied knowledge base without a reason.
- **Evidence:** `reports/milestone1/response_style.json`: in the top 3 for 0 of 10 supported and 0 of 4 unsupported questions, with a best rank of 4. No expected source is pushed out. Checked on `cases.json` only.

## 26. Threshold value (2026-12-17, applies decision 5)

- **Decision:** The threshold is 0.363, halfway between the highest off-topic score (0.209, `eval-bicycle`) and the lowest supported score (0.516, `eval-duplicate-payment`). The fallback was not needed. The exact value is read from `reports/milestone1/threshold.json`; `MIN_SCORE` in `.env` is not used.
- **Why:** It follows the rule fixed in decision 5.
- **Not picked:** Lowering it after seeing `stress.json`, because that would tune on the frozen test set. The default of 0.30 in `.env.example`, because it does not come from our scores.
- **Evidence:** On `cases.json` no supported case is blocked, both off-topic cases stop and both near-misses pass. On `stress.json`, which was not used to choose, it blocks 4 of 11 supported cases, stops both off-topic cases and lets 3 of 5 near-misses through. The 4 blocked cases count as wrong for every RAG system, so no RAG system can score above 28/32 on decision accuracy or 17/21 on coverage.

## 27. Pinned embedding revision (2026-12-17)

- **Decision:** Embeddings come from `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, on CPU, with normalised vectors. Another model needs its own `EMBEDDING_REVISION`.
- **Why:** A new model version would change the scores and make the threshold wrong.
- **Not picked:** The latest version, because results could change without notice. A GPU, because 16 chunks do not need one and small numeric differences could move scores.
- **Evidence:** It is the revision used in the reference run. `threshold.json` stores a fingerprint of the model and the indexed text, and retrieval stops if they no longer match.

## 28. Training configuration, fixed before the first run (2026-12-17)

- **Decision:** One configuration for all seeds, kept in code:
  - Base model `HuggingFaceTB/SmolLM2-135M-Instruct` at revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, in 32-bit precision
  - LoRA on `q_proj` and `v_proj`, rank 8, alpha 16, dropout 0.05
  - 8 epochs, learning rate 2e-4 (constant), AdamW with weight decay 0.01, batch size 1, limit of 256 tokens per example
  - Seeds 1 to 5 (decision 23). The seed sets the LoRA starting weights, the dropout and the order of examples in each epoch.
- **Why:** It matches the reference configuration, so differences in results come from our design, not from tuning.
- **Not picked:** Tuning epochs or learning rate, because the only labelled data outside training is the frozen evaluation data. Early stopping on a validation split, because 16 examples are too few to split. Reading these values from `.env`, because a local change would go unnoticed; `RANDOM_SEED` there is not used and asking for it is an error.
- **Evidence:** None yet; written before the first run. On this date the pinned revision is also the newest one on Hugging Face. Lecture 5.5 gives 1 to 3 epochs as typical, so 8 epochs may overfit.

## 29. Chat template and end token (2026-12-17)

- **Decision:** One function builds the prompt for training and inference from `prompts/answer_prompt_v1.md` and the model's own chat template. In training, the answer and the end token `<|im_end|>` follow that prompt. The line break that the template adds after the end token is left out.
- **Why:** A different format in training would be a different input. The end token teaches the model to stop, and nothing after it is ever generated.
- **Not picked:** A separate training template, because the two could drift apart. Leaving out the end token, because answers would run on to the token limit.
- **Evidence:** `tests/test_prompts.py` checks that a training example starts with exactly the inference prompt, and that prompt, answer and end token match the full chat template.

## 30. Loss on the answer only (2026-12-17)

- **Decision:** Prompt tokens get the label -100. Only the answer and the end token count towards the loss.
- **Why:** The model should learn to write answers, not to repeat policies and questions.
- **Not picked:** Loss on the whole text, because most tokens are prompt and the model would spend its training on them.
- **Evidence:** `tests/test_training.py` checks that exactly the prompt tokens are masked. Lecture 5.5 recommends this.

## 31. Training on the CPU (2026-12-17)

- **Decision:** All five adapters are trained on the CPU. The code uses CUDA or Apple MPS when available, and every summary records the device.
- **Why:** This machine has no supported GPU, and the model and data are small.
- **Not picked:** A cloud GPU, because it adds setup and cost for a short run.
- **Evidence:** PyTorch 2.15.0 reports no CUDA and no MPS here. Results on another device can differ slightly.

## 32. Order of the answer path (2026-12-17)

- **Decision:** Every RAG system runs the same steps in the same order:
  1. Retrieve once per question and share the result between all systems.
  2. Gate: below the threshold, return the fixed refusal text without calling the model.
  3. Generate.
  4. Refusal check (decision 6). A refusal is neither fixed nor rejected.
  5. Read the citations.
  6. Citation fix, only for (c), (e) and (f).
  7. Validate: an invented citation or no citation means "rejected".
- **Why:** With one order, two systems can differ only by the model, the examples or the fix. The refusal check comes before the citation steps because a refusal has nothing to cite.
- **Not picked:** Retrieving separately for each system, because the evidence could then differ. Validating before the fix, because the fix would have no effect.
- **Evidence:** `tests/test_systems.py` checks every step. (a) has no evidence, so it has no gate and no citation check; only refusals and failures are detected.

## 33. How citations are read (2026-12-17)

- **Decision:** A citation is an ID in square brackets made of letters, digits, `-`, `_` or `#`, such as `[refunds]`. Several IDs may share one pair of brackets, separated by commas or semicolons. Upper and lower case are treated alike. If any cited ID is not among the retrieved documents, the answer is rejected, even when another citation is valid.
- **Why:** The rule must be strict enough to catch invented sources, but must not reject an answer for `[Refunds]` instead of `[refunds]`.
- **Not picked:** Treating every bracket as a citation, because text such as `[your name here]` is not a source. Removing only the invented IDs, because that would hide a failure.
- **Evidence:** Written before any system was run. Known limit: a source written as a title with spaces, such as `[Shipping Policy]`, does not count as a citation, so the fix adds one in (c), (e) and (f), while (b) and (d) are rejected for having none.

## 34. Failure details and latency (2026-12-17, adds to decision 17)

- **Decision:** An answer is "failed" for one of three reasons: `exception` (including a prompt over its limit), `empty_output` (nothing or only whitespace) or `timeout` (generation reaches 120 seconds). Raw output is kept whenever there is any. Latency is retrieval plus generation; model loading and one short warm-up run are excluded.
- **Why:** The report needs to say why an answer failed. Without a warm-up, the first question would look slower than the rest.
- **Not picked:** Stopping the whole run at the first failure, because the other answers are still valid. Counting an answer cut at the token limit as a failure, because the plan does not define it as one.
- **Evidence:** `tests/test_systems.py` checks each reason.

## 35. Demo questions (2026-12-17)

- **Decision:** `data/demo/demo_questions.json` has four new questions: one supported, one supported in casual wording, one off-topic and one near-miss. They are for demonstration only and are never scored.
- **Why:** Milestone 3 has to show the systems working without touching the evaluation data.
- **Not picked:** Using evaluation cases as examples, because we would see results before the final run. Choosing questions after seeing the answers, because that would show only good ones.
- **Evidence:** Written before any system was run. `python -m northstar_hybrid demo-check` shows that each question is below 0.8 similarity to every training, evaluation and stress question.

## 36. Benchmark details fixed before the run (2026-12-17)

- **Decision:** These points were open or could be read in two ways. None of them changes the plan.
  - **Median seed:** rank the 5 seeds by the decision accuracy of (e), best first. Ties go to the higher coverage of (e), then to the lower seed number. The third seed is the median seed, also for (d).
  - **(c) and (e):** they reuse the raw outputs of (b) and (d) and apply only the citation fix. The raw text is therefore identical, and so is the latency.
  - **Coverage** counts required terms only in answers with the status "answered".
  - **Forbidden claims** are counted in the final text whatever its status, so a rejected answer can still contain one.
  - **Citation faithfulness:** a supported case needs the status "answered". A refusal does not pass, even if it cites a source.
  - **Style:** citation markers do not count as words. A sentence ends at `.`, `!` or `?` before a space, or at a line break. Hedge words match as whole words. The rate is over all 32 cases.
  - **ROUGE-L and similarity:** ROUGE-L is the F-measure without stemming. Both compare the final text with the reference answer, including citations.
  - **Perplexity:** the exponential of the mean loss per token over all reference answers whose case passes the threshold. The prompt is the one of (b). The end token is not counted.
  - **Hand labels:** one generator, `random.Random(7)`, draws 6 case IDs for each of (b), (c), (d), (e) and (f), in that order and in the order of the case files, and then shuffles the 30 rows.
- **Why:** Each point could move a number. Fixing them after seeing results would let us choose the number we like.
- **Not picked:** Generating (c) and (e) again, because greedy decoding gives the same text and only costs time. Checking refusals for citations, because a refusal of an answerable question is a wrong decision.
- **Evidence:** No evaluation case had been answered by any system when this was written. Three inputs had no SHA-256 in this log, so they are recorded here (LF). Git shows no change to them since their first commit, and all five adapters recorded the same training data hash: `cases.json` `96a9338946b68411d54131e1568e91a844a2d4652cad9a77cb4b1e44a67169f0`, `instruction_examples.jsonl` `a842ca7e98e2f0e37877f0c6d8d60b62479b217e1e0338ef0187b9fd6e65de07`, `reports/milestone1/threshold.json` `b6f5bb4c1edd363354fc21df43313721630aeb090a3bb60aff1d2dfb86744166`.

## 37. Reference answers checked by a person (2026-12-17, completes decision 12)

- **Decision:** Reference answers checked by Hassan before the first run, 2026-12-17; no edits.
- **Why:** An AI assistant drafted them, and decision 12 asks for a human check before the first run.
- **Not picked:** Relying on the automatic Layer 1 checks alone, because they cannot tell whether an answer is correct.
- **Evidence:** Hassan's statement. This entry was written after the run, because the check had not been logged. The file still has the SHA-256 from decision 12.

## 38. Judge details fixed before the first call (2026-12-17)

- **Decision:** The judge follows `eval/judge_rubric.md`. These technical points were open:
  - **Strict JSON:** a reply must be one JSON object and nothing else. Text or code fences around it make the reply invalid. OpenAI's own JSON mode is not used, because the rubric does not mention it.
  - **Saved replies:** every reply is stored in `reports/milestone4/judge.jsonl`. A later run reuses them, so each score is asked for only once.
  - **Cost:** calculated from the token counts at the prices in decision 19, without the discount for cached input. It is therefore an upper limit.
  - **Judge average in the scoreboard:** the mean of the seven criterion means of one system.
- **Why:** Each point could change a score, a failure count or the reported cost.
- **Not picked:** Removing code fences before parsing, because it would hide invalid output. Asking again and keeping the better reply, because it would be choosing results.
- **Evidence:** The 30 hand labels were complete before this entry and before any judge call. The notes in `reading_sheet.csv` were still empty.

## 39. Reading notes were complete before the judge ran (2026-12-17, corrects decision 38)

- **Decision:** The notes in `reading_sheet.csv` count as written without knowledge of the judge scores.
- **Why:** Decision 38 says that the notes were still empty. That was true when the sheets were checked, but they were filled in shortly after.
- **Not picked:** Changing decision 38, because old entries are not rewritten.
- **Evidence:** The sheet was saved at 11:24 on 17 December 2026. The file with the judge replies was completed at 11:28, and the scores were shown only after that.

## 40. Who wrote the hand labels and the reading notes (2026-12-17, adds to decisions 21 and 39)

- **Decision:** The final labels in `hand_labels.csv` are used as they are, and the help from Claude is stated in the report:
  - **Hand labels:** the 30 answers were scored by Hassan. After the scoring was finished, Claude pointed out a rubric slip and changed 5 faithfulness scores at Hassan's request: L05 from 2 to 1; L06, L07 and L15 from 2 to 5; L29 from 1 to 5. No other label was changed.
  - **Reading notes:** the notes in `reading_sheet.csv` were drafted with Claude and reviewed by Hassan.
- **Why:** The rubric gives a refusal that makes no policy claim a 5 on faithfulness. This covers L06, L07, L15 and L29. L05 is not a refusal: it contradicts the evidence, which the rubric scores as 1.
- **Not picked:** Going back to the first scores because they agree better with the judge, because that would be choosing labels by their result.
- **Evidence:** Hassan's statement. The label file was saved at 11:20, before the first judge call. The change lowers κ for faithfulness from 0.78 to 0.53, so the judge is "direction only" on that criterion instead of "ok". The verdict does not use labels, notes or the judge.

## 41. Reference solution removed (2026-12-17)

- **Decision:** Reference solution removed from the repository after the project was complete.
- **Why:** This repository should contain only the project's own work. No code, test or command here used that folder.
- **Not picked:** Rewriting older entries. Where they say "the reference run" or "the reference configuration", they mean the course's supplied reference run. Its numbers stay as background.
- **Evidence:** A search of the repository finds no file that points to the deleted folder, apart from this entry. The folder is still in the Git history.
