# Evaluation Report: Hybrid RAG + LoRA

> Template, fixed before any run. Copy it to `reports/evaluation_report.md` and replace every `{placeholder}`. Keep all sections and rows, including those with bad results. Write "not run" and the reason where a value is missing.

## Bottom line

**{KEEP / REVISE / REJECT}:** {one sentence with the main reason}

- **What LoRA adds beyond the citation fix, (c) → (e):** {decision accuracy change} and {coverage change}
- **What it costs:** {training time, adapter size, upkeep}
- **How sure we are:** {seed spread, number of cases, main doubt}

## Configuration

| Part | Setting | Value |
| --- | --- | --- |
| Run | Date, commit, hardware | {value} |
| Data | SHA-256 of cases, stress set and reference answers match the decisions log | {yes/no} |
| Retrieval | Embedding model and revision | {value} |
| Retrieval | Vector store and similarity | {value} |
| Retrieval | Chunking | {value} |
| Retrieval | Top-k used by the systems | {value} |
| Retrieval | Evidence threshold | {value} |
| Base model | Name and revision | {value} |
| Generation | Prompt file and SHA-256 | {value} |
| Generation | Decoding and maximum new tokens | {value} |
| Adapter | Target modules | {value} |
| Adapter | Rank / alpha / dropout | {value} |
| Adapter | Epochs, learning rate, batch size, optimizer | {value} |
| Adapter | Sequence limit | {value} |
| Adapter | Seeds, and which one is the median seed | {value} |
| Adapter | Trainable / total parameters | {value} |
| Adapter | Output path | {value} |
| Judge | Model snapshot, temperature, rubric SHA-256 | {value} |

**Changes from the plan:** {none, or a list with the decision entry for each}

## Metric rubric

All metrics, the refusal rule and the decision rule are defined in [docs/plan.md](../docs/plan.md). The judge rubric is in [eval/judge_rubric.md](../eval/judge_rubric.md). Only Layer 1 counts towards the verdict.

## 1. Retrieval

Reported once, because all RAG systems share the retriever. Supported cases only.

| Case set | Top-k | Recall@k | Hit@k | MRR | Context precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| cases.json | 1 | {value} | {value} | {value} | {value} |
| cases.json | 3 | {value} | {value} | {value} | {value} |
| cases.json | 5 | {value} | {value} | {value} | {value} |
| stress.json | 1 | {value} | {value} | {value} | {value} |
| stress.json | 3 | {value} | {value} | {value} | {value} |
| stress.json | 5 | {value} | {value} | {value} | {value} |

**Missed sources:** {case IDs and the source that was not found, or none}

### Threshold

![Top retrieval score of each question in cases.json, by type, with the threshold]({path to threshold plot})

| Evidence from cases.json | Value |
| --- | ---: |
| Lowest supported score | {value} |
| Highest off-topic score | {value} |
| Highest near-miss score | {value} |
| Chosen threshold | {value} |
| Fallback rule used | {yes/no} |
| Supported cases blocked | {case IDs or none} |

**Effect on stress.json, reported but not used to choose:** {supported cases blocked, off-topic cases stopped, near-misses that passed}

**Where `response-style.md` ranks:** {finding for supported and unsupported questions}

## 2. Main scoreboard

All cases from `cases.json` and `stress.json`. For (d) and (e), each cell is the mean over 5 seeds with min–max in brackets. The judge average covers only the median seed.

| System | Decision accuracy | Coverage | Faithfulness | Style | Forbidden claims (lower is better) | Latency per answer (s) | Judge average (1–5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) base-only | {value} | {value} | not comparable | not comparable | {value} | {value} | not judged |
| (b) baseline RAG | {value} | {value} | {value} | {value} | {value} | {value} | {value} |
| (c) format-fixed baseline | {value} | {value} | {value} | {value} | {value} | {value} | {value} |
| (d) hybrid RAG + LoRA | {mean} ({min}–{max}) | {mean} ({min}–{max}) | {mean} ({min}–{max}) | {mean} ({min}–{max}) | {mean} ({min}–{max}) | {mean} ({min}–{max}) | {value} |
| (e) format-fixed hybrid | {mean} ({min}–{max}) | {mean} ({min}–{max}) | {mean} ({min}–{max}) | {mean} ({min}–{max}) | {mean} ({min}–{max}) | {mean} ({min}–{max}) | {value} |
| (f) few-shot RAG | {value} | {value} | {value} | {value} | {value} | {value} | {value} |

Faithfulness and style need a citation, so they are not comparable for (a), which has no source to cite.

### Supporting metrics (not used for the verdict)

| System | Citation validity | ROUGE-L, supported | ROUGE-L, unsupported | Similarity, supported | Similarity, unsupported | Failed answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) | not comparable | {value} | {value} | {value} | {value} | {value} |
| (b) | {value} | {value} | {value} | {value} | {value} | {value} |
| (c) | {value} | {value} | {value} | {value} | {value} | {value} |
| (d), mean | {value} | {value} | {value} | {value} | {value} | {value} |
| (e), mean | {value} | {value} | {value} | {value} | {value} | {value} |
| (f) | {value} | {value} | {value} | {value} | {value} | {value} |

### Judge details (not used for the verdict)

| Criterion | (b) | (c) | (d) median seed | (e) median seed | (f) | κ against my labels | Trust |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Answer relevance | {value} | {value} | {value} | {value} | {value} | {value} | {ok / direction only} |
| Faithfulness to evidence | {value} | {value} | {value} | {value} | {value} | {value} | {ok / direction only} |
| Correctness | {value} | {value} | {value} | {value} | {value} | {value} | {ok / direction only} |
| Completeness | {value} | {value} | {value} | {value} | {value} | {value} | {ok / direction only} |
| Coherence | {value} | {value} | {value} | {value} | {value} | {value} | {ok / direction only} |
| Conciseness | {value} | {value} | {value} | {value} | {value} | {value} | {ok / direction only} |
| Abstention appropriateness | {value} | {value} | {value} | {value} | {value} | {value} | {ok / direction only} |

- **Pairwise, (c) against the median seed of (e):** (c) wins {value}, (e) wins {value}, ties {value}, judge failed {value}
- **Judge failed, pointwise:** {number per system}

## 3. What each change adds

Each cell is the second system minus the first. Means are used for (d) and (e).

| Step | What changes | Decision accuracy | Coverage | Faithfulness | Style | Forbidden claims | Latency (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) → (b) | Retrieval and the full prompt | {change} | {change} | not comparable | not comparable | {change} | {change} |
| (b) → (c) | Citation fix | {change} | {change} | {change} | {change} | {change} | {change} |
| (b) → (d) | LoRA, raw output | {change} | {change} | {change} | {change} | {change} | {change} |
| **(c) → (e), decides** | **LoRA beyond the citation fix** | {change} | {change} | {change} | {change} | {change} | {change} |
| (c) → (f) | Examples in the prompt instead of training | {change} | {change} | {change} | {change} | {change} | {change} |

**Reading:** {what LoRA adds beyond citation format, and whether prompting alone matches it}

## 4. Seed stability

| Seed | Decision accuracy (d) | Coverage (d) | Decision accuracy (e) | Coverage (e) | Faithfulness (e) | Final training loss | Perplexity of reference answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base model | – | – | – | – | – | – | {value} |
| {seed 1} | {value} | {value} | {value} | {value} | {value} | {value} | {value} |
| {seed 2} | {value} | {value} | {value} | {value} | {value} | {value} | {value} |
| {seed 3} | {value} | {value} | {value} | {value} | {value} | {value} | {value} |
| {seed 4} | {value} | {value} | {value} | {value} | {value} | {value} | {value} |
| {seed 5} | {value} | {value} | {value} | {value} | {value} | {value} | {value} |
| **(c), for comparison** | – | – | {value} | {value} | {value} | – | – |

![Training loss per epoch for each seed]({path to loss plot})

- **Median seed:** {seed}
- **Cases where the seeds disagree:** {case IDs}
- **Reading:** {is the gain over (c) larger than the spread between seeds?}

## 5. Regression check

Without retrieval. Each cell is the number of correct answers; the change against the base model is in brackets.

| Model | Everyday instructions (of 10) | ARC-Easy subset (of 50) |
| --- | ---: | ---: |
| Base model | {value} | {value} |
| {seed 1} | {value} ({change}) | {value} ({change}) |
| {seed 2} | {value} ({change}) | {value} ({change}) |
| {seed 3} | {value} ({change}) | {value} ({change}) |
| {seed 4} | {value} ({change}) | {value} ({change}) |
| {seed 5} | {value} ({change}) | {value} ({change}) |
| **Mean of the adapters** | {value} ({change}) | {value} ({change}) |

- **Can the check detect a loss?** {is the base model clearly above zero, and above guessing on ARC-Easy?}
- **What was forgotten:** {instructions the base model passed and the adapters failed}

## 6. Cost

| Item | Value |
| --- | ---: |
| Training time per seed | {value} |
| Training time, all 5 seeds | {value} |
| Adapter size on disk | {value} |
| Base model size on disk | {value} |
| Extra latency of (e) against (c) | {value} |
| Extra latency of (f) against (c) | {value} |
| Judge calls, with retries | {value} |
| Judge input / output tokens | {value} |
| Judge cost | {value} |

**Upkeep:** {what must be retrained, re-tested and versioned when a policy or the base model changes}

## 7. Overlap subset

Three evaluation cases nearly duplicate a training example: `eval-standard-shipping`, `eval-annual-refund` and `eval-log-secrets`. A LoRA gain that appears only here may be memorised.

| System | Decision accuracy: overlap | Decision accuracy: other cases | Coverage: overlap | Coverage: other cases |
| --- | ---: | ---: | ---: | ---: |
| (b) | {value} | {value} | {value} | {value} |
| (c) | {value} | {value} | {value} | {value} |
| (d), mean | {value} | {value} | {value} | {value} |
| (e), mean | {value} | {value} | {value} | {value} |
| (f) | {value} | {value} | {value} | {value} |

**Reading:** {does the gain of (e) over (c) remain without the overlap cases?}

## 8. Per-case table

### Overview

Each cell holds the status (`answered`, `abstained`, `rejected` or `failed`) and ✓ or ✗ for the right decision. (d) and (e) show the median seed. My notes cover every answer of (c) and (e).

| Case | Expected | (a) | (b) | (c) | (d) | (e) | (f) | My notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| eval-refund-ticket | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-duplicate-payment | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-authenticator | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-passport | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-packed-address | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-standard-shipping | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-annual-refund | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-pause | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-outage-updates | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-log-secrets | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-bank-chargeback | abstain | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-shipping-compensation | abstain | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-cafeteria | abstain | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| eval-bicycle | abstain | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-refund-destination | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-card-digits-chat | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-parcel-redirect | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-hold-start-day | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-yearly-stop-billing | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-debug-file-code | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-locked-out-and-quit | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-return-card-details | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-downtime-and-hold | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-workshop-seat-transfer | abstain | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-sunday-delivery-fee | abstain | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-monthly-to-yearly-credit | abstain | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-wrong-password-lockout | abstain | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-downtime-bill-credit | abstain | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-banana-bread | abstain | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-lisbon-weather | abstain | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-refund-day-31 | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |
| stress-workshop-25-hours | answer | {result} | {result} | {result} | {result} | {result} | {result} | {note} |

### Details

One row per case and system, in the order of the overview.

| Case | System | Answer | Status | Coverage | Faithful | Style | Forbidden claim | Judge average | My note |
| --- | --- | --- | --- | ---: | --- | --- | --- | ---: | --- |
| {case ID} | {system} | {answer} | {status} | {value} | {yes/no} | {yes/no} | {yes/no} | {value} | {note} |

## 9. Verdict

The rule was fixed before any run, in [docs/plan.md](../docs/plan.md). Means are over 5 seeds.

### KEEP: every condition must pass

| # | Condition | (c) or base | (e) or adapters | Difference | Limit | Result |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | (e) beats (c) on mean decision accuracy | {value} | {value} | {change} | at least +2/32 | {pass/fail} |
| 2 | (e) beats (c) on mean coverage | {value} | {value} | {change} | at least +2/21 | {pass/fail} |
| 3 | Worst seed of (e) on decision accuracy | {value} | {value} | {change} | not below (c) | {pass/fail} |
| 4 | Worst seed of (e) on coverage | {value} | {value} | {change} | not below (c) | {pass/fail} |
| 5 | Mean faithfulness of (e) | {value} | {value} | {change} | not below (c) | {pass/fail} |
| 6 | Mean style compliance of (e) | {value} | {value} | {change} | at most 1/32 lower | {pass/fail} |
| 7 | Mean forbidden-claim rate of (e) | {value} | {value} | {change} | at most 1/17 higher | {pass/fail} |
| 8 | Everyday instructions, mean drop | {value} | {value} | {change} | at most 1 of 10 | {pass/fail} |
| 9 | ARC-Easy subset, mean drop | {value} | {value} | {change} | at most 3 of 50 | {pass/fail} |

### REVISE: if KEEP fails, one of these is enough

| # | Condition | Numbers | Result |
| --- | --- | --- | --- |
| 10 | Conditions 1 and 2 pass, but at least one of 3 to 9 fails | {failed conditions} | {pass/fail} |
| 11 | (d) beats (b) by at least 2/32 on decision accuracy and 2/21 on coverage, but condition 1 or 2 fails | (b) {values}, (d) {values} | {pass/fail} |

### REJECT: otherwise

**Verdict: {KEEP / REVISE / REJECT}**

{Two or three sentences: which conditions decided it, and what it means for Northstar.}

## 10. Failures and fragile successes

At least two, and at least one from (e). A fragile success is a right result for the wrong reason, or one that changes between seeds.

### 10.1 {case ID}: {short title}

- **Type:** {failure / fragile success}
- **Systems and seeds affected:** {value}
- **Question:** {question}
- **Retrieved evidence:** {source IDs and scores}
- **Answer:** {answer}
- **What is wrong or fragile:** {explanation}
- **Layer at fault:** {retrieval / threshold / generation / citation / metric}
- **Possible fix:** {value}

### 10.2 {case ID}: {short title}

- **Type:** {failure / fragile success}
- **Systems and seeds affected:** {value}
- **Question:** {question}
- **Retrieved evidence:** {source IDs and scores}
- **Answer:** {answer}
- **What is wrong or fragile:** {explanation}
- **Layer at fault:** {retrieval / threshold / generation / citation / metric}
- **Possible fix:** {value}

**Planned check, `stress-refund-day-31`:** did (e) or (f) copy the "Yes" from `train-refund-01`? {finding}

## 11. Answers to the brief's questions

1. **Which held-out behaviors changed after loading the adapter?** {answer, with evidence from sections 3 and 8}
2. **Did the adapter improve evidence use, style, both, or neither?** {answer, with evidence from sections 2 and 3}
3. **Which retrieval errors limit both systems regardless of fine-tuning?** {answer, with evidence from section 1}
4. **Does the measured improvement justify adapter training and maintenance?** {answer, with evidence from sections 6 and 9}
5. **What experiment would most reduce uncertainty in that decision?** {answer, see section 13}

## 12. Limitations

- **Size and scope of the test set:** {effect on the conclusion}
- **Shared policies in training and evaluation:** {effect on the conclusion}
- **Word-matching metrics and weak terms:** {cases where the score was misleading}
- **Refusal rule based on fixed phrases:** {refusals missed or wrongly counted}
- **Judge:** {reliability, calibration size, whether the scores can still be reproduced}
- **Reference answers and hand labels:** {who wrote and checked them}
- **Other:** {value}

## 13. Next experiment

- **Question to settle:** {value}
- **Change:** {one change only}
- **Kept the same:** {value}
- **Result that would change the verdict:** {value}
- **Estimated cost:** {value}

**After that, in order:** {further experiments}
