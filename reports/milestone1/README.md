# Milestone 1: Auditable Data and Retrieval

Evidence for the first milestone in [docs/plan.md](../../docs/plan.md). No model has been trained and no answer has been generated yet.

**In short:** all data checks pass. Retrieval finds every expected source on `cases.json` and nearly all on `stress.json`. The threshold (0.363) works cleanly on `cases.json`, but it blocks 4 of the 11 supported stress questions.

## Reproduce

Run from the project root. The first run downloads the embedding model.

```bash
uv sync --locked
uv run python -m northstar_hybrid validate-data
uv run python -m northstar_hybrid index
uv run python -m northstar_hybrid response-style
uv run python -m northstar_hybrid threshold
uv run python -m northstar_hybrid retrieval-eval
uv run python -m northstar_hybrid retrieve "What is the usual standard shipping time?"
uv run pytest
```

## Data validation

**Result: passed, with 0 errors and 10 known issues.** Full output: [data_validation.json](data_validation.json).

| Check | Result |
| --- | --- |
| 16 training examples are complete and cite existing sources | pass |
| 14 cases and 18 stress cases have unique IDs and existing sources | pass |
| Every required term appears in an expected source | pass |
| Reference answers cover exactly the 32 cases | pass |
| No evaluation question or reference answer is identical to training text | pass |
| SHA-256 of the stress set, reference answers and prompt match the decisions log | pass |

**Known issues, reported and not fixed:**

- **Near-duplicates:** the three overlap pairs from the plan are confirmed:
  - `eval-standard-shipping` / `train-shipping-01` (0.87)
  - `eval-annual-refund` / `train-subscription-02` (0.71)
  - `eval-log-secrets` / `train-incident-02` (0.56)
- **Other close pairs:** similarity alone does not single out those three. `eval-authenticator`, `eval-packed-address` (both 0.65) and `eval-bank-chargeback` (0.64) are closer to a training question than `eval-log-secrets` is, but they ask something different.
- **Copied answers:** `train-refund-03`, `train-shipping-01`, `train-shipping-02` and `train-style-03` repeat their own context word for word.
- **Split terms:** `payment references`, `30 days` and `30 minutes` are split by a line break in their sources. Matching collapses whitespace, so they are found.

## Sample chunks

The 6 policy files give 16 chunks, one per paragraph.

| chunk_id | doc_id | title | position | text |
| --- | --- | --- | ---: | --- |
| `account-security#0` | account-security | Account Security Policy | 0 | Support must never ask for or accept passwords, one-time passcodes, recovery codes, or full card numbers. |
| `response-style#0` | response-style | Support Response Style | 0 | Start with the direct answer. Follow with the next action the customer or support colleague should take. |
| `subscriptions#2` | subscriptions | Subscription Policy | 2 | An active subscription may be paused once per calendar quarter for up to 30 days. The pause begins on the date selected by the customer. |

## Retrieval examples

| Question | Expected | Status | Top 3 (score) |
| --- | --- | --- | --- |
| A digital workshop starts in 12 hours. Can the customer still receive a refund? | `refunds` | retrieved | `refunds#1` (0.748), `refunds#0` (0.473), `refunds#2` (0.411) |
| How frequently should updates be published during a confirmed outage? | `incidents` | retrieved | `incidents#0` (0.723), `subscriptions#2` (0.367), `subscriptions#0` (0.319) |
| How many days will my external bank take to resolve a chargeback for a duplicate payment? | abstain | **retrieved** | `refunds#2` (0.653), `refunds#0` (0.604), `refunds#1` (0.457) |
| Where can I find next week's cafeteria menu? | abstain | abstained (below_threshold) | `subscriptions#1` (0.131), `refunds#1` (0.125), `subscriptions#2` (0.106) |

The chargeback question is a near-miss: it is on topic, but no policy answers it. It passes the threshold, so the model has to refuse.

## `response-style.md`

**Finding: keep it in the index.** On `cases.json` its chunks never reach the top 3. Their best rank is 4, and they push no expected source out. Details: [response_style.json](response_style.json).

## Threshold

![Top retrieval score of each question in cases.json, by type, with the threshold at 0.363](threshold.png)

| Scores from cases.json | Value |
| --- | ---: |
| Highest off-topic score (`eval-bicycle`) | 0.209 |
| Lowest supported score (`eval-duplicate-payment`) | 0.516 |
| **Threshold, halfway between them** | **0.363** |
| Supported cases blocked | none |

The fallback rule was not needed. The near-misses score 0.545 and 0.653, inside the range of the supported questions, so no threshold could separate them.

### Effect on stress.json (reported only, not used to choose)

| Type | Result | Cases |
| --- | --- | --- |
| Supported | **4 of 11 blocked** | `stress-refund-destination` (0.328), `stress-locked-out-and-quit` (0.287), `stress-hold-start-day` (0.267), `stress-card-digits-chat` (0.238) |
| Off-topic | 2 of 2 stopped | `stress-lisbon-weather` (0.147), `stress-banana-bread` (0.004) |
| Near-miss | 3 of 5 pass | `stress-wrong-password-lockout` (0.524), `stress-monthly-to-yearly-credit` (0.431), `stress-workshop-seat-transfer` (0.429) |

**What this means:** casual wording lowers the scores, and the threshold was set on formally worded questions. Three of the four blocked cases are paraphrases. They count as wrong for every RAG system, so the best possible result is 28/32 on decision accuracy and 17/21 on coverage. LoRA cannot fix this, because the model is never called. The threshold stays as it is, because changing it now would tune on the frozen stress set.

All scores: [threshold.json](threshold.json).

## Retrieval metrics

Supported cases only. MRR counts a first expected source below rank k as 0. These figures ignore the threshold.

| Case set | Top-k | Recall@k | Hit@k | MRR | Context precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| cases.json (10) | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| cases.json (10) | **3** | 1.000 | 1.000 | 1.000 | 0.667 |
| cases.json (10) | 5 | 1.000 | 1.000 | 1.000 | 0.500 |
| stress.json (11) | 1 | 0.773 | 0.909 | 0.909 | 0.909 |
| stress.json (11) | **3** | 0.955 | 1.000 | 0.955 | 0.636 |
| stress.json (11) | 5 | 1.000 | 1.000 | 0.955 | 0.545 |

**Missed at top-k 3:** `stress-locked-out-and-quit` finds `subscriptions` but not `account-security`. Misses at the other values of k are in [retrieval.json](retrieval.json).
