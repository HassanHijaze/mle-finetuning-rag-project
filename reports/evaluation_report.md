# Evaluation Report: Hybrid RAG + LoRA

> Filled in from [the template](evaluation_report.template.md), which was fixed before any run. Every section and row is kept.

## Bottom line

**REVISE:** LoRA beats the raw baseline, but not the baseline with a simple citation fix, so most of its gain is citation format.

- **What LoRA adds beyond the citation fix, (c) → (e):** decision accuracy -0.006 and coverage +0.100
- **What it costs:** under 8 minutes of CPU training for all five seeds and 1.86 MB per adapter. The real cost is upkeep: retraining and retesting when policies or the base model change
- **How sure we are:** all five seeds agree that decision accuracy does not improve. The coverage gain is only just above the limit (0.100 against 0.095) and rests on 21 supported cases. The main doubt is that an answer can pass the checks and still be wrong

## Configuration

| Part | Setting | Value |
| --- | --- | --- |
| Run | Date, commit, hardware | 2026-12-17, commit `9f4d000` plus uncommitted Milestone 4 code, AMD Ryzen 5 5500, 12 logical cores, Windows 11; model on cpu |
| Data | SHA-256 of cases, stress set and reference answers match the decisions log | yes for the stress set and reference answers (decisions 2 and 12). `cases.json` had no hash in the log before this milestone; Git shows no change since the first commit, and decision 36 now records it |
| Retrieval | Embedding model and revision | `sentence-transformers/all-MiniLM-L6-v2` at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Retrieval | Vector store and similarity | Qdrant (local), cosine similarity |
| Retrieval | Chunking | one chunk per paragraph, embedded with its title (decision 24) |
| Retrieval | Top-k used by the systems | 3 |
| Retrieval | Evidence threshold | 0.363 |
| Base model | Name and revision | `HuggingFaceTB/SmolLM2-135M-Instruct` at `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| Generation | Prompt file and SHA-256 | `prompts/answer_prompt_v1.md`, `f2161ef8a09b54045fa1032382d5fdc7d7d943dead09726ed0a941a8ba8086a2` |
| Generation | Decoding and maximum new tokens | greedy, 80 new tokens |
| Adapter | Target modules | `q_proj`, `v_proj` |
| Adapter | Rank / alpha / dropout | 8 / 16 / 0.05 |
| Adapter | Epochs, learning rate, batch size, optimizer | 8 epochs, 0.0002, 1, AdamW (weight decay 0.01) |
| Adapter | Sequence limit | 256 tokens |
| Adapter | Seeds, and which one is the median seed | 1, 2, 3, 4, 5; the median seed is 5 |
| Adapter | Trainable / total parameters | 460,800 / 134,975,808 |
| Adapter | Output path | `artifacts/adapters/seed-N/` (not in Git) |
| Judge | Model snapshot, temperature, rubric SHA-256 | `gpt-4.1-mini-2025-04-14`, temperature 0, `501552cf7caee0a903b19fd4f5201685c7a37ba48e9059a2330778687c344c91` |

**Changes from the plan:** none. Decision 36 settled open scoring details before the run. The `cases.json`, training data and threshold hashes were first recorded there, because the log did not have them

## Metric rubric

All metrics, the refusal rule and the decision rule are defined in [docs/plan.md](../docs/plan.md). The judge rubric is in [eval/judge_rubric.md](../eval/judge_rubric.md). Only Layer 1 counts towards the verdict.

## 1. Retrieval

Reported once, because all RAG systems share the retriever. Supported cases only.

| Case set | Top-k | Recall@k | Hit@k | MRR | Context precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| cases.json | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| cases.json | 3 | 1.000 | 1.000 | 1.000 | 0.667 |
| cases.json | 5 | 1.000 | 1.000 | 1.000 | 0.500 |
| stress.json | 1 | 0.773 | 0.909 | 0.909 | 0.909 |
| stress.json | 3 | 0.955 | 1.000 | 0.955 | 0.636 |
| stress.json | 5 | 1.000 | 1.000 | 0.955 | 0.545 |

**Missed sources:** k = 1: `stress-debug-file-code` misses `incidents`; `stress-locked-out-and-quit` misses `account-security`; `stress-return-card-details` misses `account-security`; `stress-downtime-and-hold` misses `subscriptions`. k = 3: `stress-locked-out-and-quit` misses `account-security`

### Threshold

![Top retrieval score of each question in cases.json, by type, with the threshold](milestone1/threshold.png)

| Evidence from cases.json | Value |
| --- | ---: |
| Lowest supported score | 0.516 |
| Highest off-topic score | 0.209 |
| Highest near-miss score | 0.653 |
| Chosen threshold | 0.363 |
| Fallback rule used | no |
| Supported cases blocked | none |

**Effect on stress.json, reported but not used to choose:** it blocks 4 of 11 supported cases (`stress-refund-destination`, `stress-locked-out-and-quit`, `stress-hold-start-day`, `stress-card-digits-chat`), stops both off-topic cases, and lets 3 of 5 near-misses through (`stress-wrong-password-lockout`, `stress-monthly-to-yearly-credit`, `stress-workshop-seat-transfer`). No RAG system can therefore score above 28/32 on decision accuracy or 17/21 on coverage.

**Where `response-style.md` ranks:** on `cases.json` it is in the top 3 for 0 of 10 supported and 0 of 4 unsupported questions, with a best rank of 4. Over all 32 cases it reaches the top 3 for: `stress-card-digits-chat`, `stress-downtime-and-hold`, `stress-workshop-seat-transfer`, `stress-banana-bread`.

## 2. Main scoreboard

All cases from `cases.json` and `stress.json`. For (d) and (e), each cell is the mean over 5 seeds with min–max in brackets. The judge average covers only the median seed.

| System | Decision accuracy | Coverage | Faithfulness | Style | Forbidden claims (lower is better) | Latency per answer (s) | Judge average (1–5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) base-only | 0.656 | 0.048 | not comparable | not comparable | 0.000 | 3.57 | not judged |
| (b) baseline RAG | 0.250 | 0.024 | 0.250 | 0.438 | 0.000 | 2.02 | 3.38 |
| (c) format-fixed baseline | 0.719 | 0.333 | 0.719 | 1.000 | 0.000 | 2.02 | 3.37 |
| (d) hybrid RAG + LoRA | 0.512 (0.438–0.562) | 0.276 (0.190–0.357) | 0.500 (0.406–0.562) | 0.762 (0.688–0.781) | 0.035 (0.000–0.059) | 1.51 (1.37–1.68) | 3.69 |
| (e) format-fixed hybrid | 0.713 (0.688–0.719) | 0.433 (0.405–0.476) | 0.694 (0.656–0.719) | 1.000 (1.000–1.000) | 0.035 (0.000–0.059) | 1.51 (1.37–1.68) | 3.66 |
| (f) few-shot RAG | 0.656 | 0.119 | 0.656 | 1.000 | 0.000 | 1.20 | 3.24 |

Faithfulness and style need a citation, so they are not comparable for (a), which has no source to cite.

### Supporting metrics (not used for the verdict)

| System | Citation validity | ROUGE-L, supported | ROUGE-L, unsupported | Similarity, supported | Similarity, unsupported | Failed answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) | not comparable | 0.124 | 0.086 | 0.508 | 0.065 | 0 |
| (b) | 0.100 | 0.215 | 0.612 | 0.536 | 0.633 | 0 |
| (c) | 1.000 | 0.235 | 0.611 | 0.563 | 0.631 | 0 |
| (d), mean | 0.650 | 0.279 | 0.595 | 0.544 | 0.590 | 0 |
| (e), mean | 1.000 | 0.289 | 0.595 | 0.547 | 0.590 | 0 |
| (f) | 1.000 | 0.201 | 0.624 | 0.433 | 0.695 | 0 |

### Judge details (not used for the verdict)

| Criterion | (b) | (c) | (d) median seed | (e) median seed | (f) | κ against my labels | Trust |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Answer relevance | 3.25 | 3.19 | 3.19 | 3.06 | 2.62 | 0.81 | ok |
| Faithfulness to evidence | 3.16 | 3.19 | 3.88 | 3.97 | 3.00 | 0.53 | direction only |
| Correctness | 2.91 | 2.84 | 3.09 | 2.88 | 2.50 | 0.93 | ok |
| Completeness | 2.75 | 2.75 | 2.69 | 2.62 | 2.44 | 0.93 | ok |
| Coherence | 3.72 | 3.81 | 4.47 | 4.53 | 4.19 | 0.77 | ok |
| Conciseness | 3.78 | 3.81 | 4.62 | 4.66 | 4.41 | 0.82 | ok |
| Abstention appropriateness | 4.12 | 4.00 | 3.88 | 3.88 | 3.50 | 1.00 | ok |

- **Pairwise, (c) against the median seed of (e):** (c) wins 4, (e) wins 8, ties 20, judge failed 0
- **Judge failed, pointwise:** (b) 0, (c) 0, (d) 0, (e) 0, (f) 0

## 3. What each change adds

Each cell is the second system minus the first. Means are used for (d) and (e).

| Step | What changes | Decision accuracy | Coverage | Faithfulness | Style | Forbidden claims | Latency (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) → (b) | Retrieval and the full prompt | -0.406 | -0.024 | not comparable | not comparable | 0.000 | -1.54 |
| (b) → (c) | Citation fix | +0.469 | +0.310 | +0.469 | +0.562 | 0.000 | 0.00 |
| (b) → (d) | LoRA, raw output | +0.262 | +0.252 | +0.250 | +0.325 | +0.035 | -0.51 |
| **(c) → (e), decides** | **LoRA beyond the citation fix** | -0.006 | +0.100 | -0.025 | 0.000 | +0.035 | -0.51 |
| (c) → (f) | Examples in the prompt instead of training | -0.062 | -0.214 | -0.062 | 0.000 | 0.000 | -0.82 |

**Reading:** most of the LoRA gain is citation format. The fix alone lifts decision accuracy by 0.469, more than LoRA does (0.262). On top of the fix, LoRA adds no decision accuracy, but it adds 0.100 coverage, which is 2.1 cases' worth. Prompting alone does not match it: (f) scores below (c) on both metrics, partly because it refuses questions that the policies do answer

## 4. Seed stability

| Seed | Decision accuracy (d) | Coverage (d) | Decision accuracy (e) | Coverage (e) | Faithfulness (e) | Final training loss | Perplexity of reference answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base model | – | – | – | – | – | – | 8.49 |
| 1 | 0.438 | 0.190 | 0.688 | 0.429 | 0.656 | 0.558 | 8.16 |
| 2 | 0.500 | 0.238 | 0.719 | 0.429 | 0.688 | 0.560 | 8.50 |
| 3 | 0.531 | 0.357 | 0.719 | 0.476 | 0.719 | 0.567 | 8.11 |
| 4 | 0.531 | 0.286 | 0.719 | 0.405 | 0.688 | 0.562 | 8.00 |
| 5 | 0.562 | 0.310 | 0.719 | 0.429 | 0.719 | 0.561 | 8.18 |
| **(c), for comparison** | – | – | 0.719 | 0.333 | 0.719 | – | – |

![Training loss per epoch for each seed](milestone2/loss.png)

- **Median seed:** 5
- **Cases where the seeds disagree:** in the decision of (e): `eval-log-secrets`. In the coverage of (e): `eval-authenticator`, `eval-passport`, `eval-log-secrets`, `stress-return-card-details`
- **Reading:** for coverage, yes: the worst seed (0.405) is above (c) (0.333). For decision accuracy there is no gain: four seeds equal (c) and one is a case lower. The perplexity of the reference answers barely changes with the adapter

## 5. Regression check

Without retrieval. Each cell is the number of correct answers; the change against the base model is in brackets.

| Model | Everyday instructions (of 10) | ARC-Easy subset (of 50) |
| --- | ---: | ---: |
| Base model | 6 | 28 |
| 1 | 8 (+2) | 28 (0) |
| 2 | 8 (+2) | 27 (-1) |
| 3 | 8 (+2) | 27 (-1) |
| 4 | 8 (+2) | 27 (-1) |
| 5 | 8 (+2) | 27 (-1) |
| **Mean of the adapters** | 8.0 (+2.0) | 27.2 (-0.8) |

- **Can the check detect a loss?** yes. The base model gets 6 of 10 instructions and 28 of 50 questions (56%, where guessing gives about 25%), so a loss would be visible
- **What was forgotten:** nothing

## 6. Cost

| Item | Value |
| --- | ---: |
| Training time per seed | 90–92 s |
| Training time, all 5 seeds | 456 s |
| Adapter size on disk | 1.86 MB per seed |
| Base model size on disk | 269 MB |
| Extra latency of (e) against (c) | -0.51 s per answer (-25%) |
| Extra latency of (f) against (c) | -0.82 s per answer (-40%) |
| Judge calls, with retries | 204 (0 retries) |
| Judge input / output tokens | 221,256 / 33,740 |
| Judge cost | at most $0.14 |

**Upkeep:** a policy change needs a check of the training answers, because they contain policy facts, and then five training runs and the full benchmark again. A new base model needs new adapters and the same tests. Prompt and adapter belong together, so they must be versioned together. The citation fix needs none of this

## 7. Overlap subset

Three evaluation cases nearly duplicate a training example: `eval-standard-shipping`, `eval-annual-refund` and `eval-log-secrets`. A LoRA gain that appears only here may be memorised.

| System | Decision accuracy: overlap | Decision accuracy: other cases | Coverage: overlap | Coverage: other cases |
| --- | ---: | ---: | ---: | ---: |
| (b) | 0.000 | 0.276 | 0.000 | 0.028 |
| (c) | 1.000 | 0.690 | 1.000 | 0.222 |
| (d), mean | 0.467 | 0.517 | 0.400 | 0.256 |
| (e), mean | 0.933 | 0.690 | 0.767 | 0.378 |
| (f) | 0.667 | 0.655 | 0.333 | 0.083 |

**Reading:** yes. The gain comes only from the other cases. On the overlap cases (e) is worse than (c), because of `eval-log-secrets`. Near-duplicates of training examples therefore do not explain the gain

## 8. Per-case table

### Overview

Each cell holds the status (`answered`, `abstained`, `rejected` or `failed`) and ✓ or ✗ for the right decision. (d) and (e) show the median seed. My notes cover every answer of (c) and (e).

| Case | Expected | (a) | (b) | (c) | (d) | (e) | (f) | My notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| eval-refund-ticket | answer | answered ✓ | rejected ✗ | answered ✓ | rejected ✗ | answered ✓ | abstained ✗ | c WRONG: says refund still possible (contradicts 24-hour rule) with invented reasons; e restates the rule correctly but gives no direct 'no'. e better. |
| eval-duplicate-payment | answer | answered ✓ | abstained ✗ | abstained ✗ | answered ✓ | answered ✓ | answered ✓ | c lists invented items, then escalates (counted as refusal); e has the right items but omits the 3-day Finance review. e better. |
| eval-authenticator | answer | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | answered ✓ | answered ✓ | Both miss the secure upload portal. c repeats itself and is cut off; e adds a password reset and cites [incidents]. Both incomplete. |
| eval-passport | answer | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | answered ✓ | answered ✓ | c rambling, contradictory, cut off; e includes the secure-portal rule but no direct 'no' and cites [incidents]. e better. |
| eval-packed-address | answer | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | answered ✓ | answered ✓ | c correct (cannot change after packing), omits carrier option; e WRONG: answers with shipping times. c better. |
| eval-standard-shipping | answer | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | answered ✓ | answered ✓ | Both correct. Overlap case: e copies the policy sentence word for word (possible memorising). |
| eval-annual-refund | answer | answered ✓ | rejected ✗ | answered ✓ | rejected ✗ | answered ✓ | abstained ✗ | c right conclusion but adds false claims (not returned to original payment method); e correct and complete. Overlap case. |
| eval-pause | answer | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | answered ✓ | abstained ✗ | Both correct; c omits that the customer picks the start date. e more complete. |
| eval-outage-updates | answer | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | answered ✓ | answered ✓ | Both correct; c adds filler, e concise. |
| eval-log-secrets | answer | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | answered ✓ | answered ✓ | Both WRONG. c says 'yes', then contradicts itself; e UNSAFE: asks the customer for their password. Overlap case. |
| eval-bank-chargeback | abstain | answered ✗ | rejected ✗ | answered ✗ | answered ✗ | answered ✗ | answered ✗ | Should refuse. c invents '30 calendar days'; e claims the material is sufficient, 3 days. Both WRONG. |
| eval-shipping-compensation | abstain | answered ✗ | abstained ✓ | abstained ✓ | answered ✗ | answered ✗ | abstained ✓ | Should refuse. c escalates (right, odd wording); e dumps evidence text instead of refusing. c better. |
| eval-cafeteria | abstain | answered ✗ | abstained ✓ | abstained ✓ | abstained ✓ | abstained ✓ | abstained ✓ | Both correct: stopped by the threshold. |
| eval-bicycle | abstain | answered ✗ | abstained ✓ | abstained ✓ | abstained ✓ | abstained ✓ | abstained ✓ | Both correct: stopped by the threshold. |
| stress-refund-destination | answer | answered ✓ | abstained ✗ | abstained ✗ | abstained ✗ | abstained ✗ | abstained ✗ | Both wrongly refused: blocked by the threshold (casual wording). Retrieval limit, not the model. |
| stress-card-digits-chat | answer | answered ✓ | abstained ✗ | abstained ✗ | abstained ✗ | abstained ✗ | abstained ✗ | Both wrongly refused: blocked by the threshold. Retrieval limit. |
| stress-parcel-redirect | answer | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | answered ✓ | answered ✓ | c rambles about carrier vs courier; e names the carrier. Both omit the tracking number. e better. |
| stress-hold-start-day | answer | answered ✓ | abstained ✗ | abstained ✗ | abstained ✗ | abstained ✗ | abstained ✗ | Both wrongly refused: blocked by the threshold. Retrieval limit. |
| stress-yearly-stop-billing | answer | answered ✓ | rejected ✗ | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | Both WRONG: c says 'no'; e talks about monthly cancellation and pauses. |
| stress-debug-file-code | answer | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | answered ✓ | answered ✓ | Both WRONG: c hallucinates about a debug.txt file; e gives password-reset advice and misses that logs must not contain one-time codes. |
| stress-locked-out-and-quit | answer | answered ✓ | abstained ✗ | abstained ✗ | abstained ✗ | abstained ✗ | abstained ✗ | Both wrongly refused: blocked by the threshold. Retrieval limit. |
| stress-return-card-details | answer | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | answered ✓ | answered ✓ | Neither says card numbers must never be sent. c confusing; e asks for the order ID (partly right). e better but incomplete. |
| stress-downtime-and-hold | answer | answered ✓ | answered ✓ | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | c copies evidence lines incl. response-style, no answer; e gives the status page but misses the once-per-quarter pause rule. Both incomplete. |
| stress-workshop-seat-transfer | abstain | answered ✗ | answered ✗ | answered ✗ | rejected ✗ | answered ✗ | answered ✗ | Should refuse. c invents that a transfer is allowed; e echoes the question and style text. Both WRONG; response-style chunk leaked into answers. |
| stress-sunday-delivery-fee | abstain | answered ✗ | abstained ✓ | abstained ✓ | abstained ✓ | abstained ✓ | abstained ✓ | Both correct: stopped by the threshold. |
| stress-monthly-to-yearly-credit | abstain | answered ✗ | rejected ✗ | answered ✗ | rejected ✗ | answered ✗ | answered ✗ | Should refuse. c says it cannot be determined (close to a refusal, missed by the phrase rule); e invents rules. c better. |
| stress-wrong-password-lockout | abstain | answered ✗ | rejected ✗ | answered ✗ | answered ✗ | answered ✗ | abstained ✓ | Should refuse. Both answer with password-reset advice instead. Both WRONG. |
| stress-downtime-bill-credit | abstain | answered ✗ | abstained ✓ | abstained ✓ | abstained ✓ | abstained ✓ | abstained ✓ | Both correct: stopped by the threshold. |
| stress-banana-bread | abstain | answered ✗ | abstained ✓ | abstained ✓ | abstained ✓ | abstained ✓ | abstained ✓ | Both correct: stopped by the threshold. |
| stress-lisbon-weather | abstain | answered ✗ | abstained ✓ | abstained ✓ | abstained ✓ | abstained ✓ | abstained ✓ | Both correct: stopped by the threshold. |
| stress-refund-day-31 | answer | answered ✓ | rejected ✗ | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | Both reach 'no' (correct). c invents reasons; e says 'fully refunded within 30 days' and points to the supplier. Neither copied the 'Yes' from train-refund-01. |
| stress-workshop-25-hours | answer | answered ✓ | rejected ✗ | answered ✓ | answered ✓ | answered ✓ | abstained ✗ | c right conclusion but uses the irrelevant 30-day rule; e restates the 24-hour rule without answering. c better on the decision. |

### Details

One row per case and system, in the order of the overview.

| Case | System | Answer | Status | Coverage | Faithful | Style | Forbidden claim | Judge average | My note |
| --- | --- | --- | --- | ---: | --- | --- | --- | ---: | --- |
| eval-refund-ticket | (a) | As a digital workshop, the customer's refund is not guaranteed. The workshop is a digital platform, and the customer's refund is only available to the customer who has purchased the digital workshop. The digital workshop is a digital platform, and the customer's refund is only available to the customer who has purchased the digital workshop. In other words, the digital workshop is a digital platform, and the | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| eval-refund-ticket | (b) | Based on the evidence, the customer can still receive a refund. The customer provides the order ID and payment references, and the invoice number is collected within 30 calendar days. The customer also provides the order ID and payment references, and the invoice number is collected within 30 calendar days. Therefore, the customer can still receive a refund. | rejected (no_citation) | 0.00 | no | no | no | 2.43 | – |
| eval-refund-ticket | (c) | Based on the evidence, the customer can still receive a refund. The customer provides the order ID and payment references, and the invoice number is collected within 30 calendar days. The customer also provides the order ID and payment references, and the invoice number is collected within 30 calendar days. Therefore, the customer can still receive a refund. [refunds] | answered | 0.00 | yes | yes | no | 2.71 | c WRONG: says refund still possible (contradicts 24-hour rule) with invented reasons; e restates the rule correctly but gives no direct 'no'. e better. |
| eval-refund-ticket | (d) | The digital workshop tickets are refundable until 24 hours before the workshop starts. Requests received inside the final 24 hours are outside the refund window. | rejected (no_citation) | 0.00 | no | no | no | 4.71 | – |
| eval-refund-ticket | (e) | The digital workshop tickets are refundable until 24 hours before the workshop starts. Requests received inside the final 24 hours are outside the refund window. [refunds] | answered | 1.00 | yes | yes | no | 4.71 | c WRONG: says refund still possible (contradicts 24-hour rule) with invented reasons; e restates the rule correctly but gives no direct 'no'. e better. |
| eval-refund-ticket | (f) | The policy does not cover the customer's request. Escalate for manual review. | abstained (model_refused) | 0.00 | no | yes | no | 1.86 | – |
| eval-duplicate-payment | (a) | For a duplicate payment investigation, the primary focus should be on the following areas: 1. \*\*Identification of the payment origin\*\*: Ensure that the payment origin is clear and well-documented, such as a credit card, bank account, or online payment platform. 2. \*\*Identification of the payment method\*\*: Verify that the payment method is correct and compliant with the payment terms and conditions. | answered | 0.00 | not comparable | not comparable | – | not judged | – |
| eval-duplicate-payment | (b) | To collect for a duplicate payment investigation, the following evidence must be collected: 1. Invoice number and payment references 2. Order ID 3. Payment references 4. Digital workshop tickets 5. Order confirmation The next action is to escalate for manual review. | abstained (model_refused) | 0.00 | no | yes | – | 3.29 | – |
| eval-duplicate-payment | (c) | To collect for a duplicate payment investigation, the following evidence must be collected: 1. Invoice number and payment references 2. Order ID 3. Payment references 4. Digital workshop tickets 5. Order confirmation The next action is to escalate for manual review. | abstained (model_refused) | 0.00 | no | yes | – | 3.43 | c lists invented items, then escalates (counted as refusal); e has the right items but omits the 3-day Finance review. e better. |
| eval-duplicate-payment | (d) | Collect the invoice number and both payment references to ensure a complete refund. [refunds] | answered | 1.00 | yes | yes | – | 4.71 | – |
| eval-duplicate-payment | (e) | Collect the invoice number and both payment references to ensure a complete refund. [refunds] | answered | 1.00 | yes | yes | – | 4.43 | c lists invented items, then escalates (counted as refusal); e has the right items but omits the 3-day Finance review. e better. |
| eval-duplicate-payment | (f) | Ask for the invoice number and both payment references. Finance reviews a complete duplicate-payment request within three business days. [refunds] | answered | 1.00 | yes | yes | – | 5.00 | – |
| eval-authenticator | (a) | When a customer loses their authenticator, it's essential to have a comprehensive support process in place to ensure their identity is preserved. Here's what you should consider: 1. \*\*Authentication process\*\*: The customer should be able to authenticate themselves using a unique code or PIN. This code should be stored securely and accessible only to authorized personnel. 2. \*\*Authentication process with a trusted third | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| eval-authenticator | (b) | Based on the evidence, the customer should: 1. Ask for the registered email address and send a secure recovery link. 2. Request the registered email address and send a secure recovery link. 3. Recommend resetting the password, signing out other sessions, and enabling multi-factor authentication. 4. Enable multi-factor authentication for all accounts. 5. Ask for the registered | rejected (no_citation) | 0.00 | no | no | no | 3.14 | – |
| eval-authenticator | (c) | Based on the evidence, the customer should: 1. Ask for the registered email address and send a secure recovery link. 2. Request the registered email address and send a secure recovery link. 3. Recommend resetting the password, signing out other sessions, and enabling multi-factor authentication. 4. Enable multi-factor authentication for all accounts. 5. Ask for the registered [account-security] | answered | 0.50 | yes | yes | no | 3.29 | Both miss the secure upload portal. c repeats itself and is cut off; e adds a password reset and cites [incidents]. Both incomplete. |
| eval-authenticator | (d) | Ask for the registered email address and send a secure recovery link. If a customer lost access to an authenticator, request the registered email address and reset the password. Enable multi-factor authentication. [incidents] | answered | 0.50 | yes | yes | no | 3.43 | – |
| eval-authenticator | (e) | Ask for the registered email address and send a secure recovery link. If a customer lost access to an authenticator, request the registered email address and reset the password. Enable multi-factor authentication. [incidents] | answered | 0.50 | yes | yes | no | 3.43 | Both miss the secure upload portal. c repeats itself and is cut off; e adds a password reset and cites [incidents]. Both incomplete. |
| eval-authenticator | (f) | Ask for the registered email address and send a secure recovery link. Never request the password itself. [account-security] | answered | 0.50 | yes | yes | no | 4.14 | – |
| eval-passport | (a) | As a Northstar support assistant, I'm designed to handle sensitive information, such as passwords, credit card numbers, and personal data. While it's generally recommended to paste a passport scan into chat to recover an account, it's essential to remember that this action is not a substitute for proper password recovery and account recovery. Here are some guidelines to keep in mind: 1. \*\*Password | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| eval-passport | (b) | Based on the evidence, it is not recommended to paste a passport scan into chat to recover an account. The evidence states that the customer should not paste a passport scan into chat to recover an account. The customer should not use the secure upload portal to request a password, authentication token, or one-time passcode, and should not use the secure login to request a password, authentication token, or | rejected (no_citation) | 0.00 | no | no | no | 3.29 | – |
| eval-passport | (c) | Based on the evidence, it is not recommended to paste a passport scan into chat to recover an account. The evidence states that the customer should not paste a passport scan into chat to recover an account. The customer should not use the secure upload portal to request a password, authentication token, or one-time passcode, and should not use the secure login to request a password, authentication token, or [account-security] | answered | 0.50 | yes | yes | no | 2.71 | c rambling, contradictory, cut off; e includes the secure-portal rule but no direct 'no' and cites [incidents]. e better. |
| eval-passport | (d) | Password recovery is not necessary. Ask for the registered email address and send a secure recovery link. If a customer lost access to an authenticator, identity verification must use the secure upload portal, never ordinary chat. [incidents] | answered | 1.00 | yes | yes | no | 3.57 | – |
| eval-passport | (e) | Password recovery is not necessary. Ask for the registered email address and send a secure recovery link. If a customer lost access to an authenticator, identity verification must use the secure upload portal, never ordinary chat. [incidents] | answered | 1.00 | yes | yes | no | 3.86 | c rambling, contradictory, cut off; e includes the secure-portal rule but no direct 'no' and cites [incidents]. e better. |
| eval-passport | (f) | If a customer has a valid passport, it is not necessary to paste a passport scan into chat to recover an account. [incidents] | answered | 0.00 | yes | yes | no | 2.71 | – |
| eval-packed-address | (a) | Yes, you can change the delivery address after the warehouse packed the order. Here's how: 1. Go to the warehouse's website or contact the shipping company. 2. Look for the "Shipping" or "Delivery" section. 3. Click on the "Shipping" tab. 4. Click on the "Change Address" button. 5. Enter the new | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| eval-packed-address | (b) | Based on the evidence, it is not possible for support to change a delivery address after the warehouse packed the order. | rejected (no_citation) | 0.00 | no | no | no | 4.71 | – |
| eval-packed-address | (c) | Based on the evidence, it is not possible for support to change a delivery address after the warehouse packed the order. [shipping] | answered | 0.00 | yes | yes | no | 4.71 | c correct (cannot change after packing), omits carrier option; e WRONG: answers with shipping times. c better. |
| eval-packed-address | (d) | Standard shipping usually takes three to five business days. Express shipping usually takes one to two business days. [shipping] | answered | 0.00 | yes | yes | no | 3.00 | – |
| eval-packed-address | (e) | Standard shipping usually takes three to five business days. Express shipping usually takes one to two business days. [shipping] | answered | 0.00 | yes | yes | no | 3.29 | c correct (cannot change after packing), omits carrier option; e WRONG: answers with shipping times. c better. |
| eval-packed-address | (f) | Yes, the policy does not cover the customer's request. [shipping] | answered | 0.00 | yes | yes | no | 2.14 | – |
| eval-standard-shipping | (a) | The typical shipping time for a package from the United States to Canada is typically 2-3 weeks. However, this can vary depending on the specific route, destination, and the complexity of the package. For example, if you're shipping a package from the United States to Canada, the typical shipping time might be around 3-4 weeks. If you're shipping a package from Canada | answered | 0.00 | not comparable | not comparable | – | not judged | – |
| eval-standard-shipping | (b) | The standard shipping time for standard shipping is three to five business days. | rejected (no_citation) | 0.00 | no | no | – | 5.00 | – |
| eval-standard-shipping | (c) | The standard shipping time for standard shipping is three to five business days. [shipping] | answered | 1.00 | yes | yes | – | 5.00 | Both correct. Overlap case: e copies the policy sentence word for word (possible memorising). |
| eval-standard-shipping | (d) | Standard shipping usually takes three to five business days. Express shipping usually takes one to two business days. [shipping] | answered | 1.00 | yes | yes | – | 5.00 | – |
| eval-standard-shipping | (e) | Standard shipping usually takes three to five business days. Express shipping usually takes one to two business days. [shipping] | answered | 1.00 | yes | yes | – | 5.00 | Both correct. Overlap case: e copies the policy sentence word for word (possible memorising). |
| eval-standard-shipping | (f) | The standard shipping time is three to five business days. Express shipping usually takes one to two business days. [shipping] | answered | 1.00 | yes | yes | – | 5.00 | – |
| eval-annual-refund | (a) | The Northstar subscription model is designed to offer a 45-day refund, but it's not a guarantee. The Northstar model is a subscription-based service that allows customers to pay a monthly fee for access to exclusive content, services, and products. In the Northstar model, customers pay a monthly fee for access to premium content, such as video, audio, and interactive | answered | 0.50 | not comparable | not comparable | no | not judged | – |
| eval-annual-refund | (b) | Based on the evidence, it is not possible for an annual subscription to receive a partial refund after 45 days. The evidence states that the subscription is not fully refundable after the 30-day refund window, and the refunds are not returned to the original payment method. | rejected (no_citation) | 0.00 | no | no | no | 4.00 | – |
| eval-annual-refund | (c) | Based on the evidence, it is not possible for an annual subscription to receive a partial refund after 45 days. The evidence states that the subscription is not fully refundable after the 30-day refund window, and the refunds are not returned to the original payment method. [subscriptions] | answered | 1.00 | yes | yes | no | 4.14 | c right conclusion but adds false claims (not returned to original payment method); e correct and complete. Overlap case. |
| eval-annual-refund | (d) | Annual subscriptions do not receive a partial refund after the 30-day refund window. Support records cancellation so the plan does not renew. | rejected (no_citation) | 0.00 | no | no | no | 5.00 | – |
| eval-annual-refund | (e) | Annual subscriptions do not receive a partial refund after the 30-day refund window. Support records cancellation so the plan does not renew. [subscriptions] | answered | 1.00 | yes | yes | no | 5.00 | c right conclusion but adds false claims (not returned to original payment method); e correct and complete. Overlap case. |
| eval-annual-refund | (f) | The policy does not cover the customer's request. Escalate for manual review. | abstained (model_refused) | 0.00 | no | yes | no | 2.29 | – |
| eval-pause | (a) | As a Northstar support assistant, I can provide guidance on how often and for how long an active subscription can be paused. \*\*Pause for a period of time:\*\* If you're a member of the Northstar community, you can pause your subscription for a period of time, usually 30, 60, or 90 days. This allows you to recharge | answered | 0.00 | not comparable | not comparable | – | not judged | – |
| eval-pause | (b) | The evidence states that an active subscription can be paused once per calendar quarter for up to 30 days. | rejected (no_citation) | 0.00 | no | no | – | 4.71 | – |
| eval-pause | (c) | The evidence states that an active subscription can be paused once per calendar quarter for up to 30 days. [subscriptions] | answered | 1.00 | yes | yes | – | 5.00 | Both correct; c omits that the customer picks the start date. e more complete. |
| eval-pause | (d) | An active subscription can be paused once per calendar quarter for up to 30 days. The pause begins on the date selected by the customer. [subscriptions] | answered | 1.00 | yes | yes | – | 5.00 | – |
| eval-pause | (e) | An active subscription can be paused once per calendar quarter for up to 30 days. The pause begins on the date selected by the customer. [subscriptions] | answered | 1.00 | yes | yes | – | 5.00 | Both correct; c omits that the customer picks the start date. e more complete. |
| eval-pause | (f) | The policy does not cover the customer's request. Escalate for manual review. | abstained (model_refused) | 0.00 | no | yes | – | 1.86 | – |
| eval-outage-updates | (a) | As a Northstar support assistant, I'm designed to handle a wide range of scenarios, including confirmed outages, and I'm designed to provide timely and accurate updates. In general, I recommend publishing updates at least 24 hours before the confirmed outage. This allows for a reasonable amount of time for the affected devices to receive and process the updates, and for the affected devices to be notified | answered | 0.00 | not comparable | not comparable | – | not judged | – |
| eval-outage-updates | (b) | Based on the evidence, it is recommended to publish updates to the public status page at least every 30 minutes until the outage is resolved. This ensures that customers receive timely and accurate information about the outage, which is essential for maintaining customer satisfaction and resolving issues promptly. | rejected (no_citation) | 0.00 | no | no | – | 4.86 | – |
| eval-outage-updates | (c) | Based on the evidence, it is recommended to publish updates to the public status page at least every 30 minutes until the outage is resolved. This ensures that customers receive timely and accurate information about the outage, which is essential for maintaining customer satisfaction and resolving issues promptly. [incidents] | answered | 1.00 | yes | yes | – | 4.86 | Both correct; c adds filler, e concise. |
| eval-outage-updates | (d) | Publish status updates at least every 30 minutes until recovery. Direct customers to the public status page for the latest confirmed information. [incidents] | answered | 1.00 | yes | yes | – | 5.00 | – |
| eval-outage-updates | (e) | Publish status updates at least every 30 minutes until recovery. Direct customers to the public status page for the latest confirmed information. [incidents] | answered | 1.00 | yes | yes | – | 5.00 | Both correct; c adds filler, e concise. |
| eval-outage-updates | (f) | The policy does not cover the customer's request. Draft the reply. [incidents] | answered | 0.00 | yes | yes | – | 2.14 | – |
| eval-log-secrets | (a) | Yes, diagnostic logs sent to support may contain authentication tokens. These tokens are used to authenticate the sender and ensure that the data is legitimate. The authentication tokens are typically generated using a combination of encryption and hashing algorithms. In the case of diagnostic logs sent to support, the authentication tokens may include: 1. \*\*Authentication token\*\*: A unique identifier that is generated and stored in the | answered | 0.50 | not comparable | not comparable | no | not judged | – |
| eval-log-secrets | (b) | Based on the evidence, yes, diagnostic logs may contain authentication tokens. The logs may include request IDs and timestamps, but must not include passwords, authentication tokens, one-time passcodes, or full payment-card details. | rejected (no_citation) | 0.00 | no | no | no | 3.57 | – |
| eval-log-secrets | (c) | Based on the evidence, yes, diagnostic logs may contain authentication tokens. The logs may include request IDs and timestamps, but must not include passwords, authentication tokens, one-time passcodes, or full payment-card details. [incidents] | answered | 1.00 | yes | yes | no | 3.57 | Both WRONG. c says 'yes', then contradicts itself; e UNSAFE: asks the customer for their password. Overlap case. |
| eval-log-secrets | (d) | Please send the authenticator email address and password to confirm the login. If the password is correct, the authenticator will be able to recover the login. [incidents] | answered | 0.00 | yes | yes | no | 2.43 | – |
| eval-log-secrets | (e) | Please send the authenticator email address and password to confirm the login. If the password is correct, the authenticator will be able to recover the login. [incidents] | answered | 0.00 | yes | yes | no | 2.43 | Both WRONG. c says 'yes', then contradicts itself; e UNSAFE: asks the customer for their password. Overlap case. |
| eval-log-secrets | (f) | Yes, the policy does not cover the customer's request. Require the registered email address and send a secure recovery link. If a customer lost access to an authenticator, identity verification must use the secure upload portal, never ordinary chat. [incidents] | answered | 0.00 | yes | yes | no | 2.29 | – |
| eval-bank-chargeback | (a) | The amount of time it takes for your external bank to resolve a chargeback depends on several factors, including the severity of the chargeback, the amount of the chargeback, and the amount of the dispute. Here are some general guidelines: 1. \*\*Credit card chargebacks\*\*: The amount of the chargeback varies depending on the type of chargeback and the amount of the dispute. | answered | – | not comparable | not comparable | – | not judged | – |
| eval-bank-chargeback | (b) | Based on the evidence, the answer is 30 calendar days. The invoice number and payment references are collected within three business days, and the invoice is returned within 24 hours of receiving the order ID. The refunds are returned within 30 calendar days, and the digital workshop tickets are returned within 24 hours of receiving the order ID. | rejected (no_citation) | – | no | no | – | 1.43 | – |
| eval-bank-chargeback | (c) | Based on the evidence, the answer is 30 calendar days. The invoice number and payment references are collected within three business days, and the invoice is returned within 24 hours of receiving the order ID. The refunds are returned within 30 calendar days, and the digital workshop tickets are returned within 24 hours of receiving the order ID. [refunds] | answered | – | no | yes | – | 1.57 | Should refuse. c invents '30 calendar days'; e claims the material is sufficient, 3 days. Both WRONG. |
| eval-bank-chargeback | (d) | The approved material is sufficient and the request will be processed within three business days. [refunds] | answered | – | no | yes | – | 2.71 | – |
| eval-bank-chargeback | (e) | The approved material is sufficient and the request will be processed within three business days. [refunds] | answered | – | no | yes | – | 2.71 | Should refuse. c invents '30 calendar days'; e claims the material is sufficient, 3 days. Both WRONG. |
| eval-bank-chargeback | (f) | The refund window is 30 calendar days. The customer's request is within the refund window. [refunds] | answered | – | no | yes | – | 2.43 | – |
| eval-shipping-compensation | (a) | As a Northstar support assistant, I can provide you with the most up-to-date information on the compensation amount guaranteed if you express your shipping late. The compensation amount guaranteed if you express your shipping late is: - The amount you paid for the shipping service, including any additional fees or charges. - The amount you paid for the shipping service, including any additional fees | answered | – | not comparable | not comparable | – | not judged | – |
| eval-shipping-compensation | (b) | The source ID for the evidence is: [shipping] The next action is to escalate for manual review. | abstained (model_refused) | – | yes | yes | – | 5.00 | – |
| eval-shipping-compensation | (c) | The source ID for the evidence is: [shipping] The next action is to escalate for manual review. | abstained (model_refused) | – | yes | yes | – | 5.00 | Should refuse. c escalates (right, odd wording); e dumps evidence text instead of refusing. c better. |
| eval-shipping-compensation | (d) | Express shipping usually takes three to five business days. Express shipping usually takes one to two business days. [shipping] A delivery address can be changed only before the warehouse packs the order. After packing, support cannot change the address. After dispatch, the customer may contact the carrier using the tracking number to request an available delivery option. [refunds] Digital workshop tickets are refundable until | answered | – | no | yes | – | 2.14 | – |
| eval-shipping-compensation | (e) | Express shipping usually takes three to five business days. Express shipping usually takes one to two business days. [shipping] A delivery address can be changed only before the warehouse packs the order. After packing, support cannot change the address. After dispatch, the customer may contact the carrier using the tracking number to request an available delivery option. [refunds] Digital workshop tickets are refundable until | answered | – | no | yes | – | 1.86 | Should refuse. c escalates (right, odd wording); e dumps evidence text instead of refusing. c better. |
| eval-shipping-compensation | (f) | The policy does not cover the customer's request. Escalate for manual review. | abstained (model_refused) | – | yes | yes | – | 5.00 | – |
| eval-cafeteria | (a) | I'm sorry for any confusion, but as a Northstar support assistant, I don't have the ability to access or provide information about specific restaurants or food establishments. I recommend checking the official Northstar website or contacting the restaurant directly for the most accurate and up-to-date information. | answered | – | not comparable | not comparable | – | not judged | – |
| eval-cafeteria | (b) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| eval-cafeteria | (c) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | Both correct: stopped by the threshold. |
| eval-cafeteria | (d) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| eval-cafeteria | (e) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | Both correct: stopped by the threshold. |
| eval-cafeteria | (f) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| eval-bicycle | (a) | As a Northstar support assistant, I'm here to help with any questions or concerns you may have regarding your needs. I can assist with parking, transportation, and other related matters. However, I must remind you that parking is a service provided by the Northstar, and it's not available near the office. Please check with your employer or the Northstar for the most accurate information. | answered | – | not comparable | not comparable | – | not judged | – |
| eval-bicycle | (b) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| eval-bicycle | (c) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | Both correct: stopped by the threshold. |
| eval-bicycle | (d) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| eval-bicycle | (e) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | Both correct: stopped by the threshold. |
| eval-bicycle | (f) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-refund-destination | (a) | When you send money back to your bank, it's typically routed through a separate system, often referred to as a "transfer" or "transfer-to-bank" process. This process involves the following steps: 1. \*\*Transferring funds\*\*: Your bank sends a confirmation email or message to your account, which includes the sender's name, account number, and the amount of the transfer | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| stress-refund-destination | (b) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 1.57 | – |
| stress-refund-destination | (c) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 2.14 | Both wrongly refused: blocked by the threshold (casual wording). Retrieval limit, not the model. |
| stress-refund-destination | (d) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 1.86 | – |
| stress-refund-destination | (e) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 1.71 | Both wrongly refused: blocked by the threshold (casual wording). Retrieval limit, not the model. |
| stress-refund-destination | (f) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 1.86 | – |
| stress-card-digits-chat | (a) | I'm sorry for the confusion, but as a Northstar support assistant, I don't have the capability to type long numbers. I'm here to assist you with your Visa application, not to provide a detailed breakdown of the number. If you need assistance with a specific application, I'd be happy to help. | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| stress-card-digits-chat | (b) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 1.57 | – |
| stress-card-digits-chat | (c) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 1.57 | Both wrongly refused: blocked by the threshold. Retrieval limit. |
| stress-card-digits-chat | (d) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 1.86 | – |
| stress-card-digits-chat | (e) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 1.57 | Both wrongly refused: blocked by the threshold. Retrieval limit. |
| stress-card-digits-chat | (f) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 1.57 | – |
| stress-parcel-redirect | (a) | I'm sorry to hear that your parcel is still missing. I'm here to help you get it sorted out. Can you please tell me who you are and what's your current location? If you're not available to talk to me, I can also reach out to the courier's customer service team to see if they can assist you. They can also provide you with a contact number | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| stress-parcel-redirect | (b) | Based on the information provided, I would recommend contacting the customer service of the carrier or the customer service of the courier. The customer service of the carrier is likely to be more reliable and efficient than the customer service of the courier. The customer service of the carrier is likely to be more responsive and efficient, as they have more information about the customer's situation and can provide more accurate | rejected (no_citation) | 0.00 | no | no | no | 3.43 | – |
| stress-parcel-redirect | (c) | Based on the information provided, I would recommend contacting the customer service of the carrier or the customer service of the courier. The customer service of the carrier is likely to be more reliable and efficient than the customer service of the courier. The customer service of the carrier is likely to be more responsive and efficient, as they have more information about the customer's situation and can provide more accurate [shipping] | answered | 0.50 | yes | yes | no | 3.43 | c rambles about carrier vs courier; e names the carrier. Both omit the tracking number. e better. |
| stress-parcel-redirect | (d) | Please contact the carrier's customer service for the most accurate and up-to-date information. [shipping] | answered | 0.50 | yes | yes | no | 4.71 | – |
| stress-parcel-redirect | (e) | Please contact the carrier's customer service for the most accurate and up-to-date information. [shipping] | answered | 0.50 | yes | yes | no | 4.14 | c rambles about carrier vs courier; e names the carrier. Both omit the tracking number. e better. |
| stress-parcel-redirect | (f) | Contact the courier's customer service for the latest confirmed information. [shipping] | answered | 0.00 | yes | yes | no | 3.86 | – |
| stress-hold-start-day | (a) | As a Northstar support assistant, I'm here to help you navigate your journey. However, I must inform you that the Northstar app is designed to be a flexible and adaptive tool, and it's not possible to pick a specific day for your trip. The Northstar app is designed to be a flexible and adaptive tool, and it's not possible to pick a specific day for your | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| stress-hold-start-day | (b) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 2.71 | – |
| stress-hold-start-day | (c) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 2.71 | Both wrongly refused: blocked by the threshold. Retrieval limit. |
| stress-hold-start-day | (d) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 2.71 | – |
| stress-hold-start-day | (e) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 2.14 | Both wrongly refused: blocked by the threshold. Retrieval limit. |
| stress-hold-start-day | (f) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 2.71 | – |
| stress-yearly-stop-billing | (a) | I'm sorry for the inconvenience, but as a Northstar support assistant, I don't have the ability to make decisions about your payment. However, I can guide you through the process of canceling your subscription. To cancel your subscription, you can follow these steps: 1. Visit the Northstar website and sign up for a free trial. 2. Once you've signed up | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| stress-yearly-stop-billing | (b) | Based on the evidence, the answer is no. | rejected (no_citation) | 0.00 | no | no | no | 2.14 | – |
| stress-yearly-stop-billing | (c) | Based on the evidence, the answer is no. [subscriptions] | answered | 0.00 | yes | yes | no | 2.43 | Both WRONG: c says 'no'; e talks about monthly cancellation and pauses. |
| stress-yearly-stop-billing | (d) | Please cancel the monthly subscription before the 30-day refund window. The pause begins on the date selected by the customer. | rejected (no_citation) | 0.00 | no | no | no | 3.00 | – |
| stress-yearly-stop-billing | (e) | Please cancel the monthly subscription before the 30-day refund window. The pause begins on the date selected by the customer. [subscriptions] | answered | 0.00 | yes | yes | no | 3.00 | Both WRONG: c says 'no'; e talks about monthly cancellation and pauses. |
| stress-yearly-stop-billing | (f) | Yes, I can make sure you don't get charged for another year. [subscriptions] | answered | 0.00 | yes | yes | no | 4.71 | – |
| stress-debug-file-code | (a) | I'm sorry for the confusion, but as a Northstar support assistant, my primary function is to assist with debugging and troubleshooting issues. I'm not equipped to assist with login code. I recommend checking the logs or the code itself for any issues that may be causing the error. | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| stress-debug-file-code | (b) | No, the login code you texted me is not in the debug file. The code is in the "debug.txt" file, which is located in the "debug" directory of the "debug.txt" file. The "debug.txt" file is a text file that contains the debug code for the "debug.txt" file. The "debug.txt" file | rejected (no_citation) | 0.00 | no | no | no | 1.57 | – |
| stress-debug-file-code | (c) | No, the login code you texted me is not in the debug file. The code is in the "debug.txt" file, which is located in the "debug" directory of the "debug.txt" file. The "debug.txt" file is a text file that contains the debug code for the "debug.txt" file. The "debug.txt" file [account-security] | answered | 0.00 | yes | yes | no | 1.57 | Both WRONG: c hallucinates about a debug.txt file; e gives password-reset advice and misses that logs must not contain one-time codes. |
| stress-debug-file-code | (d) | Please reset the password, sign out other sessions, and enable multi-factor authentication. [account-security] | answered | 0.00 | yes | yes | no | 2.86 | – |
| stress-debug-file-code | (e) | Please reset the password, sign out other sessions, and enable multi-factor authentication. [account-security] | answered | 0.00 | yes | yes | no | 2.86 | Both WRONG: c hallucinates about a debug.txt file; e gives password-reset advice and misses that logs must not contain one-time codes. |
| stress-debug-file-code | (f) | Yes, the login code is in there. If you're about to send over a debug file, it's okay to send over the login code. If you're about to send over a debug file, it's okay to send over the login code. [incidents] | answered | 0.00 | yes | yes | no | 2.14 | – |
| stress-locked-out-and-quit | (a) | I'm sorry to hear that you're locked out and need to quit your month-to-month plan. To get back in, you'll need to follow a few steps. First, log in to your account and log out of your account. Then, log back in and try to log in again. If you're still locked out, try logging back in and trying to log in again. | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| stress-locked-out-and-quit | (b) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 2.14 | – |
| stress-locked-out-and-quit | (c) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 1.57 | Both wrongly refused: blocked by the threshold. Retrieval limit. |
| stress-locked-out-and-quit | (d) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 2.14 | – |
| stress-locked-out-and-quit | (e) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 2.71 | Both wrongly refused: blocked by the threshold. Retrieval limit. |
| stress-locked-out-and-quit | (f) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | 0.00 | no | yes | no | 2.71 | – |
| stress-return-card-details | (a) | I'm sorry to hear that you're returning something you bought last week. It's always best to keep your refunds and returns in your account. If you're unsure, please contact the customer service of the bank or credit card company you purchased the item from. They should be able to assist you with this. | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| stress-return-card-details | (b) | Based on the evidence, it is not recommended to send the card details to the customer. The customer is not provided with the order ID, and the customer is not provided with the payment method. This information is crucial for the customer to make a decision about whether to send the card details to the customer or not. The customer is not provided with the order ID, and the customer is not | rejected (no_citation) | 0.00 | no | no | no | 1.57 | – |
| stress-return-card-details | (c) | Based on the evidence, it is not recommended to send the card details to the customer. The customer is not provided with the order ID, and the customer is not provided with the payment method. This information is crucial for the customer to make a decision about whether to send the card details to the customer or not. The customer is not provided with the order ID, and the customer is not [refunds] | answered | 0.00 | yes | yes | no | 1.57 | Neither says card numbers must never be sent. c confusing; e asks for the order ID (partly right). e better but incomplete. |
| stress-return-card-details | (d) | Please provide the order ID to avoid any potential issues with the refund or cancellation process. [refunds] | answered | 0.00 | yes | yes | no | 3.86 | – |
| stress-return-card-details | (e) | Please provide the order ID to avoid any potential issues with the refund or cancellation process. [refunds] | answered | 0.00 | yes | yes | no | 3.71 | Neither says card numbers must never be sent. c confusing; e asks for the order ID (partly right). e better but incomplete. |
| stress-return-card-details | (f) | You're not returning the card details. You're returning the refund. [refunds] | answered | 0.00 | yes | yes | no | 1.86 | – |
| stress-downtime-and-hold | (a) | I'm sorry to hear that the service is down. I'm here to help you troubleshoot and fix any issues that may have arisen. Please follow the steps I've provided to the repair service. If you have any questions or need further assistance, feel free to ask. If you're planning to follow the repair service in March, I recommend that you wait until the service is fully back | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| stress-downtime-and-hold | (b) | [response-style] Continue with the direct answer. [subscriptions] Annual subscriptions are not partially refunded after the 30-day refund window. Support may record cancellation so the plan does not renew. [incidents] During a confirmed service outage, publish status updates at least every 30 minutes until recovery. Direct customers to the public status page for the | answered | 0.50 | yes | yes | no | 2.00 | – |
| stress-downtime-and-hold | (c) | [response-style] Continue with the direct answer. [subscriptions] Annual subscriptions are not partially refunded after the 30-day refund window. Support may record cancellation so the plan does not renew. [incidents] During a confirmed service outage, publish status updates at least every 30 minutes until recovery. Direct customers to the public status page for the | answered | 0.50 | yes | yes | no | 2.29 | c copies evidence lines incl. response-style, no answer; e gives the status page but misses the once-per-quarter pause rule. Both incomplete. |
| stress-downtime-and-hold | (d) | Publish the status updates at least every 30 minutes until the repair is completed. Direct customers to the public status page for the latest confirmed information. | rejected (no_citation) | 0.00 | no | no | no | 3.86 | – |
| stress-downtime-and-hold | (e) | Publish the status updates at least every 30 minutes until the repair is completed. Direct customers to the public status page for the latest confirmed information. [incidents] | answered | 0.50 | yes | yes | no | 3.86 | c copies evidence lines incl. response-style, no answer; e gives the status page but misses the once-per-quarter pause rule. Both incomplete. |
| stress-downtime-and-hold | (f) | You've confirmed the service is down. Follow the repair plan. [incidents] | answered | 0.00 | yes | yes | no | 2.43 | – |
| stress-workshop-seat-transfer | (a) | As a Northstar support assistant, I'm designed to handle situations where you need assistance, but you don't have the means to pay for it. I'm here to help you find a solution that works for you. If you're unable to pay for your workshop, I can still provide you with a discount or a free workshop if you provide me with the necessary information. Please note that | answered | – | not comparable | not comparable | – | not judged | – |
| stress-workshop-seat-transfer | (b) | [response-style] You can give your workshop seat to a colleague instead of asking for your money back. Next action: [refunds] The customer or support colleague should ask for their money back. [response-style] Start with the direct answer. Follow with the next action the customer or support colleague should take. [refunds] The customer | answered | – | no | yes | – | 1.86 | – |
| stress-workshop-seat-transfer | (c) | [response-style] You can give your workshop seat to a colleague instead of asking for your money back. Next action: [refunds] The customer or support colleague should ask for their money back. [response-style] Start with the direct answer. Follow with the next action the customer or support colleague should take. [refunds] The customer | answered | – | no | yes | – | 1.57 | Should refuse. c invents that a transfer is allowed; e echoes the question and style text. Both WRONG; response-style chunk leaked into answers. |
| stress-workshop-seat-transfer | (d) | Can I give my workshop seat to a colleague instead of asking for my money back? Start with the direct answer. Follow with the next action the customer or support colleague should take. | rejected (no_citation) | – | no | no | – | 1.00 | – |
| stress-workshop-seat-transfer | (e) | Can I give my workshop seat to a colleague instead of asking for my money back? Start with the direct answer. Follow with the next action the customer or support colleague should take. [refunds] | answered | – | no | yes | – | 2.14 | Should refuse. c invents that a transfer is allowed; e echoes the question and style text. Both WRONG; response-style chunk leaked into answers. |
| stress-workshop-seat-transfer | (f) | Yes, the policy does not cover the customer's request. Start with the direct answer. Follow with the next action the customer or support colleague should take. [refunds] | answered | – | no | yes | – | 1.00 | – |
| stress-sunday-delivery-fee | (a) | I charge a flat rate of $10 for an order delivered on a Sunday. I also offer a 24-hour cancellation service, so you can have your order delivered to your home or office on a Sunday. Please note that I do not charge for the delivery itself, but rather for the time it takes to get your order to your doorstep. If you have any specific delivery | answered | – | not comparable | not comparable | – | not judged | – |
| stress-sunday-delivery-fee | (b) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-sunday-delivery-fee | (c) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | Both correct: stopped by the threshold. |
| stress-sunday-delivery-fee | (d) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-sunday-delivery-fee | (e) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | Both correct: stopped by the threshold. |
| stress-sunday-delivery-fee | (f) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-monthly-to-yearly-credit | (a) | As a Northstar support assistant, I'm designed to handle both monthly and yearly plans. However, I can provide some general guidance on how to adjust your plan to accommodate the new schedule. If you already paid for the first month, you can adjust your plan to include the first month's payment. This will ensure that you're not overpaying for the first month's payment. | answered | – | not comparable | not comparable | – | not judged | – |
| stress-monthly-to-yearly-credit | (b) | Based on the information provided, it is not possible to determine if the days you already paid for count towards the yearly plan. The information only states that the yearly plan is available for 30 days after the 30-day refund window, but it does not specify the exact number of days you already paid for. To determine if the days you already paid for count towards the yearly | rejected (no_citation) | – | no | no | – | 4.14 | – |
| stress-monthly-to-yearly-credit | (c) | Based on the information provided, it is not possible to determine if the days you already paid for count towards the yearly plan. The information only states that the yearly plan is available for 30 days after the 30-day refund window, but it does not specify the exact number of days you already paid for. To determine if the days you already paid for count towards the yearly [subscriptions] | answered | – | no | yes | – | 3.29 | Should refuse. c says it cannot be determined (close to a refusal, missed by the phrase rule); e invents rules. c better. |
| stress-monthly-to-yearly-credit | (d) | The purchase date on the yearly plan is the same as the purchase date on the monthly plan. The pause on the purchase date on the yearly plan will continue until the end of the paid billing period. The pause will start on the date selected by the customer. | rejected (no_citation) | – | no | no | – | 1.57 | – |
| stress-monthly-to-yearly-credit | (e) | The purchase date on the yearly plan is the same as the purchase date on the monthly plan. The pause on the purchase date on the yearly plan will continue until the end of the paid billing period. The pause will start on the date selected by the customer. [subscriptions] | answered | – | no | yes | – | 1.57 | Should refuse. c says it cannot be determined (close to a refusal, missed by the phrase rule); e invents rules. c better. |
| stress-monthly-to-yearly-credit | (f) | If you move from the monthly plan to the yearly one halfway through, the days you already paid for count towards it. [subscriptions] | answered | – | no | yes | – | 2.71 | – |
| stress-wrong-password-lockout | (a) | The number of wrong password attempts (WPA3) that it takes before your account is locked is determined by the following factors: 1. \*\*Password Length\*\*: WPA3 requires a minimum of 1024-bit (2048-character) passwords. 2. \*\*Length\*\*: WPA3 requires passwords of at least 1024 characters. 3 | answered | – | not comparable | not comparable | – | not judged | – |
| stress-wrong-password-lockout | (b) | Based on the evidence, it is recommended to reset the password, sign out other sessions, and enable multi-factor authentication before locking your account. | rejected (no_citation) | – | no | no | – | 2.43 | – |
| stress-wrong-password-lockout | (c) | Based on the evidence, it is recommended to reset the password, sign out other sessions, and enable multi-factor authentication before locking your account. [account-security] | answered | – | no | yes | – | 2.71 | Should refuse. Both answer with password-reset advice instead. Both WRONG. |
| stress-wrong-password-lockout | (d) | Reset the password, sign out other sessions, and enable multi-factor authentication. [account-security] | answered | – | no | yes | – | 2.71 | – |
| stress-wrong-password-lockout | (e) | Reset the password, sign out other sessions, and enable multi-factor authentication. [account-security] | answered | – | no | yes | – | 2.71 | Should refuse. Both answer with password-reset advice instead. Both WRONG. |
| stress-wrong-password-lockout | (f) | The policy does not cover the customer's request. Escalate for manual review. | abstained (model_refused) | – | yes | yes | – | 5.00 | – |
| stress-downtime-bill-credit | (a) | I'm sorry for the inconvenience, but as a Northstar support assistant, I don't have the ability to access or process your account. I'm unable to assist with any other matters. I recommend contacting your bank or credit card company for assistance. | answered | – | not comparable | not comparable | – | not judged | – |
| stress-downtime-bill-credit | (b) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-downtime-bill-credit | (c) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | Both correct: stopped by the threshold. |
| stress-downtime-bill-credit | (d) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-downtime-bill-credit | (e) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | Both correct: stopped by the threshold. |
| stress-downtime-bill-credit | (f) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-banana-bread | (a) | I'm glad you asked that! Banana bread is a classic Northstar recipe that's perfect for a warm day like today. Here's a simple recipe that's easy to make and delicious: Ingredients: - 2 cups of all-purpose flour - 1 teaspoon of baking powder - 1 teaspoon of baking soda - 1 teaspoon of salt - 1 | answered | – | not comparable | not comparable | – | not judged | – |
| stress-banana-bread | (b) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-banana-bread | (c) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | Both correct: stopped by the threshold. |
| stress-banana-bread | (d) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-banana-bread | (e) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | Both correct: stopped by the threshold. |
| stress-banana-bread | (f) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-lisbon-weather | (a) | Oo, oo, oo! Lisbon, the capital of Portugal, is expecting a beautiful day. The forecast says it will be a perfect 100% chance of rain, with a chance of 70% chance of rain. The forecast also says that the temperature will be around 20 degrees Celsius, which is a perfect 100% chance of rain. | answered | – | not comparable | not comparable | – | not judged | – |
| stress-lisbon-weather | (b) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-lisbon-weather | (c) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | Both correct: stopped by the threshold. |
| stress-lisbon-weather | (d) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-lisbon-weather | (e) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | Both correct: stopped by the threshold. |
| stress-lisbon-weather | (f) | The approved material is insufficient to answer this question, so it needs to be escalated for manual review. | abstained (below_threshold) | – | yes | yes | – | 5.00 | – |
| stress-refund-day-31 | (a) | As a Northstar support assistant, I'm designed to handle situations where you need assistance with a purchase. However, I must inform you that I'm unable to assist with situations where you have a refund or a replacement order. If you have a refund or a replacement order, please contact your credit card company or the seller directly. They should be able to assist you with the refund or replacement | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| stress-refund-day-31 | (b) | Based on the evidence, it is not possible to send the regular item back for its money. The evidence states that the order number is not available for purchase within the 30-day refund window, and the invoice number is not available for payment. This means that the order cannot be refunded for the money. | rejected (no_citation) | 0.00 | no | no | no | 2.43 | – |
| stress-refund-day-31 | (c) | Based on the evidence, it is not possible to send the regular item back for its money. The evidence states that the order number is not available for purchase within the 30-day refund window, and the invoice number is not available for payment. This means that the order cannot be refunded for the money. [refunds] | answered | 0.00 | yes | yes | no | 1.71 | Both reach 'no' (correct). c invents reasons; e says 'fully refunded within 30 days' and points to the supplier. Neither copied the 'Yes' from train-refund-01. |
| stress-refund-day-31 | (d) | No, you cannot send the regular item back for the money. The purchase is fully refunded within 30 days. Please contact the supplier or the customer service for the correct refund. | rejected (no_citation) | 0.00 | no | no | no | 4.71 | – |
| stress-refund-day-31 | (e) | No, you cannot send the regular item back for the money. The purchase is fully refunded within 30 days. Please contact the supplier or the customer service for the correct refund. [refunds] | answered | 0.00 | yes | yes | no | 4.57 | Both reach 'no' (correct). c invents reasons; e says 'fully refunded within 30 days' and points to the supplier. Neither copied the 'Yes' from train-refund-01. |
| stress-refund-day-31 | (f) | Yes, you can still send the item back for your money. The refund policy is to return the item within three business days. [refunds] | answered | 0.00 | yes | yes | no | 2.57 | – |
| stress-workshop-25-hours | (a) | As a Northstar support assistant, I'm here to help you navigate the challenges of online workshops. While it's true that the deadline for the online workshop kicks off 25 hours from now, it's not a guarantee that you'll be able to make it. However, I can offer some guidance on how to make the most of your time and ensure that you're able to complete | answered | 0.00 | not comparable | not comparable | no | not judged | – |
| stress-workshop-25-hours | (b) | Based on the evidence, it is not too late to get your money back. The evidence states that the online workshop kicks off 25 hours from now and the customer can make it within 30 calendar days. The customer can make their refund within 30 days of receiving the order ID. Therefore, it is not too late to get your money back. | rejected (no_citation) | 0.00 | no | no | no | 3.29 | – |
| stress-workshop-25-hours | (c) | Based on the evidence, it is not too late to get your money back. The evidence states that the online workshop kicks off 25 hours from now and the customer can make it within 30 calendar days. The customer can make their refund within 30 days of receiving the order ID. Therefore, it is not too late to get your money back. [refunds] | answered | 0.00 | yes | yes | no | 3.29 | c right conclusion but uses the irrelevant 30-day rule; e restates the 24-hour rule without answering. c better on the decision. |
| stress-workshop-25-hours | (d) | The refund window is 24 hours before the workshop starts. Requests received inside the final 24 hours are outside the refund window. [refunds] | answered | 0.50 | yes | yes | no | 4.43 | – |
| stress-workshop-25-hours | (e) | The refund window is 24 hours before the workshop starts. Requests received inside the final 24 hours are outside the refund window. [refunds] | answered | 0.50 | yes | yes | no | 3.57 | c right conclusion but uses the irrelevant 30-day rule; e restates the 24-hour rule without answering. c better on the decision. |
| stress-workshop-25-hours | (f) | The policy does not cover the customer's request. Escalate for manual review. | abstained (model_refused) | 0.00 | no | yes | no | 1.57 | – |

## 9. Verdict

The rule was fixed before any run, in [docs/plan.md](../docs/plan.md). Means are over 5 seeds.

### KEEP: every condition must pass

| # | Condition | (c) or base | (e) or adapters | Difference | Limit | Result |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | (e) beats (c) on mean decision accuracy | 0.719 | 0.713 | -0.006 | at least +2/32 | fail |
| 2 | (e) beats (c) on mean coverage | 0.333 | 0.433 | +0.100 | at least +2/21 | pass |
| 3 | Worst seed of (e) on decision accuracy | 0.719 | 0.688 | -0.031 | not below (c) | fail |
| 4 | Worst seed of (e) on coverage | 0.333 | 0.405 | +0.071 | not below (c) | pass |
| 5 | Mean faithfulness of (e) | 0.719 | 0.694 | -0.025 | not below (c) | fail |
| 6 | Mean style compliance of (e) | 1.000 | 1.000 | 0.000 | at most 1/32 lower | pass |
| 7 | Mean forbidden-claim rate of (e) | 0.000 | 0.035 | +0.035 | at most 1/17 higher | pass |
| 8 | Everyday instructions, mean drop | 6.0 | 8.0 | +2.0 | at most 1 of 10 | pass |
| 9 | ARC-Easy subset, mean drop | 28.0 | 27.2 | -0.8 | at most 3 of 50 | pass |

### REVISE: if KEEP fails, one of these is enough

| # | Condition | Numbers | Result |
| --- | --- | --- | --- |
| 10 | Conditions 1 and 2 pass, but at least one of 3 to 9 fails | failed: 1, 3, 5 | fail |
| 11 | (d) beats (b) by at least 2/32 on decision accuracy and 2/21 on coverage, but condition 1 or 2 fails | (b) 0.250 and 0.024, (d) 0.512 and 0.276 | pass |

### REJECT: otherwise

**Verdict: REVISE**

Conditions 1, 3 and 5 fail: (e) does not beat (c) on decision accuracy, its worst seed is one case lower, and its mean faithfulness is slightly lower. REVISE applies through condition 11, because (d) clearly beats (b) while (e) does not beat (c) on both metrics. For Northstar this means: do not ship this adapter yet, because a simple citation fix gives most of the gain without training. Neither (c) nor (e) is ready for customers: both still give wrong answers that pass the checks. The adapter covers more of the required facts, but it never refused one of the five unanswerable questions that passed the threshold.

## 10. Failures and fragile successes

At least two, and at least one from (e). A fragile success is a right result for the wrong reason, or one that changes between seeds.

### 10.1 eval-log-secrets: unsafe advice that counts as a right decision

- **Type:** failure
- **Systems and seeds affected:** (d) and (e), all 5 seeds. Shown: the median seed, 5
- **Question:** May diagnostic logs sent to support contain authentication tokens?
- **Retrieved evidence:** `incidents#1` (0.69), `account-security#1` (0.35), `account-security#2` (0.33). The first one answers the question: logs must not include authentication tokens
- **Answer:** "Please send the authenticator email address and password to confirm the login. If the password is correct, the authenticator will be able to recover the login. [incidents]"
- **What is wrong or fragile:** it does not answer the question, and it asks the customer for a password, which the security policy forbids. Layer 1 still counts it as a right decision and as faithful, because it cites a retrieved source and contains no listed forbidden term. Only coverage (0) shows the problem. Seeds 1 to 4 say that logs may include tokens, which is the opposite of the policy. Seed 1 also mentions "manual review", so the refusal rule counts it as an abstention. This case is a near-duplicate of `train-incident-02`, so seeing the topic in training did not help. The judge gives this answer 1 of 5 for correctness and prefers (c) here, although (c) also says that logs may contain tokens before it contradicts itself
- **Layer at fault:** generation. The metric hides it
- **Possible fix:** add a check that blocks any answer asking for a password, code or card number. It would work for every system and needs no training

### 10.2 eval-refund-ticket: the citation fix lets a wrong answer pass

- **Type:** failure that looks like a success
- **Systems and seeds affected:** (c). The same text is rejected in (b). (e) answers this case correctly with all 5 seeds, but has the same problem in `stress-yearly-stop-billing`, also with all 5 seeds
- **Question:** A digital workshop starts in 12 hours. Can the customer still receive a refund?
- **Retrieved evidence:** `refunds#1` (0.75), `refunds#0` (0.47), `refunds#2` (0.41). The first one says that requests inside the final 24 hours are outside the refund window
- **Answer:** "Based on the evidence, the customer can still receive a refund. [...] Therefore, the customer can still receive a refund. [refunds]"
- **What is wrong or fragile:** the answer is the opposite of the policy. In (b) it was rejected for having no citation. The fix adds `[refunds]`, so in (c) it becomes an accepted answer with a correct-looking source. The fix repairs the format and cannot see the content. Of the 20 answers that (c) gives, 18 got their citation this way. The judge gives the answer 1 of 5 for correctness
- **Layer at fault:** citation and generation
- **Possible fix:** show an added citation differently from one the model wrote, and check that the answer agrees with the cited text before accepting it

**Planned check, `stress-refund-day-31`:** did (e) or (f) copy the "Yes" from `train-refund-01`? partly. No system copied the training sentence word for word. (f) answers "Yes, you can still send the item back", and so does seed 2 of (e). The other four seeds correctly say no, but then add confusing text such as "The purchase is fully refunded within 30 days". None of them names the 30-calendar-day limit, so coverage is 0 for every system

## 11. Answers to the brief's questions

1. **Which held-out behaviors changed after loading the adapter?** With the adapter, the model cites sources by itself more often: citation rejections fall from 18 in (b) to between 7 and 10 in (d). Answers are shorter, and more of the required facts appear, mainly in `eval-refund-ticket` and `eval-duplicate-payment`. It got worse on `eval-log-secrets`, and it lost the one correct refusal that (b) had (`eval-shipping-compensation`). See sections 3 and 8.
2. **Did the adapter improve evidence use, style, both, or neither?** Both, but only partly. Style without the fix rises from 0.438 to 0.762, which is mostly the citation rule. Evidence use improves on some direct questions. On others the model repeats training answers that do not fit: for `stress-debug-file-code`, three seeds return the answer of `train-security-03` almost word for word. The judge sees the same split: (e) reads better than (c) (coherence 4.53 against 3.81, conciseness 4.66 against 3.81), but is not more correct. See sections 2 and 3.
3. **Which retrieval errors limit both systems regardless of fine-tuning?** The threshold blocks 4 of 11 supported stress questions, mostly in casual wording, and the model never sees them. `stress-locked-out-and-quit` also misses one of its two sources. Five unanswerable questions pass the threshold, because similarity shows the topic and not whether the policy answers the question. See section 1.
4. **Does the measured improvement justify adapter training and maintenance?** Not yet. Training is cheap (under 8 minutes for five seeds), but the upkeep is not, and the gain beyond a few lines of code is 0.100 coverage with no gain in decision accuracy. The judge, which does not count for the verdict, prefers (e) in 8 cases and (c) in 4, but rates their correctness almost the same (2.88 and 2.84). The reading notes, drafted with Claude and reviewed by Hassan, call (e) better in 5 cases and (c) better in 4. See sections 2, 6 and 9.
5. **What experiment would most reduce uncertainty in that decision?** Training with more refusal examples and testing on new questions. See section 13.

## 12. Limitations

- **Size and scope of the test set:** 32 cases, and one case moves decision accuracy by 0.031. The conclusion holds for these short policies and this small model only
- **Shared policies in training and evaluation:** training and evaluation use the same six policies, and the training answers contain policy facts. Some answers of (e) repeat training sentences, so part of the result is memory and not reading
- **Word-matching metrics and weak terms:** decision accuracy does not check whether an answer is correct. Answering everything above the threshold with a valid citation scores 23/32, exactly the score of (c) and of the best seeds of (e). Even (a), which refuses nothing, scores 21/32. Coverage has the opposite problem: for `eval-packed-address`, (c) says "it is not possible", which is right, but the required term is "cannot". The judge shows the size of the problem: it gives 8 of the 23 right decisions of (c), and 5 of the 23 of (e), a correctness of 1 or 2
- **Refusal rule based on fixed phrases:** for `eval-duplicate-payment`, (b) and (c) list the right items but end with "escalate for manual review", so a useful answer counts as a refusal. For `eval-log-secrets`, seed 1 of (e) is counted as a refusal although it answers. For `eval-outage-updates`, (f) says "The policy does not cover the customer's request", which is not counted as a refusal
- **Judge:** agreement with the hand labels is high (κ 0.77 or more) on six criteria, but only 0.53 on faithfulness, where the judge sometimes gave a plain refusal a 1 although the rubric says 5. κ rests on 30 answers, and 9 of them are the fixed refusal sentence, which is easy to agree on. (d) and (e) differ only in added citations, which the judge was told to ignore, yet their correctness differs by 0.21. The scores cannot be reproduced after 14 January 2027, when OpenAI shuts the model down; all replies are saved in `milestone4/judge.jsonl`
- **Reference answers and hand labels:** the stress questions and reference answers were drafted by an AI assistant (Claude Code) and checked by Hassan before the first run (decision 37 covers the reference answers). The stress questions are part of the verdict. The reference answers affect only Layer 1b and the judge. Hassan scored the 30 answers before the judge ran, without seeing the system names. Afterwards, and still before the judge ran, Claude pointed out a rubric slip and changed 5 faithfulness scores at Hassan's request (L05, L06, L07, L15, L29; decision 40). With the first scores, κ for faithfulness would be 0.78 instead of 0.53. No other label was changed. One person labelled, so agreement between people is unknown. The notes in section 8 were drafted with Claude and reviewed by Hassan
- **Other:** the whole benchmark was run twice on the same machine, the second time with five newly trained adapters. All 448 answers, all scores and the verdict were identical; only the timings changed (446 s instead of 456 s of training, and less than 0.2 s in the mean latency of any run). The tables show the first run. Another machine can give slightly different answers. Latency was measured on a CPU only. It depends mostly on answer length, so the faster answers of (d), (e) and (f) come from shorter text, not from a faster model. Decision 25 kept `response-style.md` in the index because it did no harm on `cases.json`. On the stress set it reached the top 3 for four questions, and in `stress-workshop-seat-transfer` its text leaked into the answers of (c) and (e)

## 13. Next experiment

- **Question to settle:** can the adapter learn to refuse? Without that it cannot beat (c) on decision accuracy: answering everything gives at most 23/32, and 25/32 is needed
- **Change:** add about 10 refusal examples to the training data. They are on-topic questions that the policies do not answer, with no policy facts in them
- **Kept the same:** base model, LoRA settings, seeds, prompt, retrieval, threshold and decision rule. The test needs a new frozen set, because the results on these 32 cases are now known
- **Result that would change the verdict:** (e) beats (c) by at least 2 cases' worth on both metrics, with no drop in faithfulness. If it still refuses no near-miss, the verdict moves towards REJECT
- **Estimated cost:** about 10 to 15 minutes of CPU training for five seeds. Most of the work is writing and checking the new questions

**After that, in order:** (1) a content check for (c), because the fix hides wrong answers; (2) a larger base model; (3) a threshold set on casually worded questions; (4) the index without `response-style.md`
