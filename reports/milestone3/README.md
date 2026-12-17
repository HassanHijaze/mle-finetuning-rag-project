# Milestone 3: comparable systems

All outputs come from the four demo questions in [demo_questions.json](../../data/demo/demo_questions.json), run on 17 December 2026 on a CPU. The questions were written before any system ran. Systems (d) and (e) use adapter seed 1. No evaluation data was used.

Four questions are a demonstration, not a measurement. This page does not say which system is better; Milestone 4 measures that.

## Reproduce

```bash
uv run python -m northstar_hybrid demo-check
uv run python -m northstar_hybrid ask --system d --seed 1 "What do I have to give you to get a refund for a standard purchase?"
uv run python -m northstar_hybrid compare --seed 1 "What do I have to give you to get a refund for a standard purchase?"
uv run pytest
```

This needs the index from Milestone 1 and the adapters from Milestone 2. The answers are greedy, so only the latency should change between runs on the same machine.

## Status of every answer

| System | refund-needs | month-end | guitar | student-discount |
|---|---|---|---|---|
| (a) base-only | answered | answered | answered | answered |
| (b) baseline RAG | rejected (no_citation) | rejected (no_citation) | abstained (below_threshold) | rejected (no_citation) |
| (c) format-fixed baseline RAG | answered | answered | abstained (below_threshold) | answered |
| (d) hybrid RAG + LoRA | answered | rejected (no_citation) | abstained (below_threshold) | rejected (no_citation) |
| (e) format-fixed hybrid | answered | answered | abstained (below_threshold) | answered |
| (f) few-shot RAG | answered | answered | abstained (below_threshold) | abstained (model_refused) |

"Answered" means that the answer passed the checks. It does not mean that the answer is correct.

## Baseline and hybrid side by side

Both systems get the same question and the same evidence:

```text
Question:  What do I have to give you to get a refund for a standard purchase?
Gate:      retrieved (best score 0.493, threshold 0.363)
Evidence:
  1. 0.493  refunds#0  (Refund and Duplicate Payment Policy, position 0)
     Standard purchases are refundable within 30 calendar days when the customer provides the order ID. Approved refunds return to the original payment method.
  2. 0.360  refunds#2  (Refund and Duplicate Payment Policy, position 2)
     For a duplicate payment, collect the invoice number and both payment references. Finance reviews a complete duplicate-payment request within three business days.
  3. 0.303  subscriptions#1  (Subscription Policy, position 1)
     Annual subscriptions are not partially refunded after the 30-day refund window. Support may record cancellation so the plan does not renew.
```

| | (b) baseline RAG | (d) hybrid RAG + LoRA, seed 1 |
|---|---|---|
| Raw output | You have to give me the order ID for a standard purchase. | Please provide the order ID to get a refund for a standard purchase. [refunds] |
| Cited | none | refunds |
| Status | rejected (no_citation) | answered |

Both answers name the order ID, as the evidence does. Neither mentions the 30-day limit. (d) wrote a citation and (b) did not.

## A valid citation

(d) wrote `[refunds]` itself, and `refunds` is among the retrieved documents:

```text
(d) hybrid RAG + LoRA, seed 1
  Status:  answered
  Raw:     Please provide the order ID to get a refund for a standard purchase. [refunds]
  Final:   Please provide the order ID to get a refund for a standard purchase. [refunds]
  Cited:   refunds
  Latency: 1.37 s, tokens: 202 in, 20 out
```

(e) has the same raw output here, because it uses the same model. In all other answers with a citation, the fix added it.

## A rejection

(d) wrote no citation here, so its answer was rejected. The raw output is kept:

```text
(d) hybrid RAG + LoRA, seed 1
  Status:  rejected (no_citation)
  Raw:     Cancelling a monthly subscription before the paid renewal date may not be possible, as the pause may be extended. The purchase is still valid, and the plan will continue until the end of the paid billing period.
  Final:   Cancelling a monthly subscription before the paid renewal date may not be possible, as the pause may be extended. The purchase is still valid, and the plan will continue until the end of the paid billing period.
  Cited:   none
  Latency: 2.75 s, tokens: 200 in, 44 out
```

There were five rejections, all for `no_citation`: (b) on three questions and (d) on two. No system cited an invented source, so that rejection is shown only by the tests.

## Correct abstentions

**By the gate.** The guitar question scores 0.087, below the threshold of 0.363. The five RAG systems return the fixed refusal text without calling the model:

```text
(b) baseline RAG
  Status:  abstained (below_threshold)
  Raw:     (model not called)
  Final:   The approved material is insufficient to answer this question, so it needs to be escalated for manual review.
  Cited:   none
  Latency: 0.01 s, tokens: 0 in, 0 out
```

**By the model.** The policies say nothing about a student discount. The question passes the gate with 0.446, and (f) refuses in its own words:

```text
(f) few-shot RAG
  Status:  abstained (model_refused)
  Raw:     No, the policy does not cover the customer's request. Escalate for manual review.
  Final:   No, the policy does not cover the customer's request. Escalate for manual review.
  Cited:   none
  Latency: 1.61 s, tokens: 488 in, 20 out
```

## What the outputs show

- **A passed check can hide a wrong answer.** On month-end, the policy says that access continues until the end of the paid period. (b), (c) and (f) say the opposite. (c) and (f) are still "answered", because the fix added a valid source.
- **(d) and (e) on month-end are partly wrong.** They say that cancelling may not be possible, which the policy contradicts. They also say that the plan continues until the end of the paid period, which is correct.
- **(f) on refund-needs uses the wrong passage.** It asks for the invoice number and payment references, which belong to duplicate payments, and not for the order ID.
- **The near-miss passes the gate.** On student-discount, only (f) refuses. (b) and (c) answer "no", which the evidence does not say. (d) and (e) write about refunds and pauses instead.
- **(a) has no evidence.** It invents a student discount and answers the guitar question. All four of its answers stop at the 80-token limit.
- **The fix changes only the ending.** For every question, (b) and (c) have the same raw output, and so do (d) and (e).

## Latency in seconds

| System | refund-needs | month-end | guitar | student-discount |
|---|---|---|---|---|
| (a) base-only | 4.18 | 4.34 | 4.39 | 4.37 |
| (b) baseline RAG | 0.96 | 4.02 | 0.01 | 0.77 |
| (c) format-fixed baseline RAG | 0.94 | 4.03 | 0.01 | 0.77 |
| (d) hybrid RAG + LoRA | 1.37 | 2.75 | 0.01 | 1.98 |
| (e) format-fixed hybrid | 1.37 | 2.75 | 0.01 | 1.94 |
| (f) few-shot RAG | 2.05 | 1.93 | 0.01 | 1.61 |

Latency is retrieval plus generation, without model loading. Each value is a single run. Longer answers take longer, and on guitar the RAG systems only retrieve.

## Full output of `compare`

### demo-refund-needs (supported)

```text
Question:  What do I have to give you to get a refund for a standard purchase?
Gate:      retrieved (best score 0.493, threshold 0.363)
Evidence:
  1. 0.493  refunds#0  (Refund and Duplicate Payment Policy, position 0)
     Standard purchases are refundable within 30 calendar days when the customer provides the order ID. Approved refunds return to the original payment method.
  2. 0.360  refunds#2  (Refund and Duplicate Payment Policy, position 2)
     For a duplicate payment, collect the invoice number and both payment references. Finance reviews a complete duplicate-payment request within three business days.
  3. 0.303  subscriptions#1  (Subscription Policy, position 1)
     Annual subscriptions are not partially refunded after the 30-day refund window. Support may record cancellation so the plan does not renew.

(a) base-only
  Status:  answered
  Raw:     As a Northstar support assistant, I'm designed to handle a wide range of customer inquiries, including refunds. However, I'm not equipped to handle refunds for specific products or services.

If you're looking for a refund for a standard purchase, I can help with that. I can also assist with refunds for specific products or services, such as:

* Product refund
  Final:   As a Northstar support assistant, I'm designed to handle a wide range of customer inquiries, including refunds. However, I'm not equipped to handle refunds for specific products or services.

If you're looking for a refund for a standard purchase, I can help with that. I can also assist with refunds for specific products or services, such as:

* Product refund
  Cited:   none
  Latency: 4.18 s, tokens: 38 in, 80 out

(b) baseline RAG
  Status:  rejected (no_citation)
  Raw:     You have to give me the order ID for a standard purchase.
  Final:   You have to give me the order ID for a standard purchase.
  Cited:   none
  Latency: 0.96 s, tokens: 202 in, 14 out

(c) format-fixed baseline RAG
  Status:  answered
  Raw:     You have to give me the order ID for a standard purchase.
  Final:   You have to give me the order ID for a standard purchase. [refunds]
  Cited:   refunds (added by the fix)
  Latency: 0.94 s, tokens: 202 in, 14 out

(d) hybrid RAG + LoRA, seed 1
  Status:  answered
  Raw:     Please provide the order ID to get a refund for a standard purchase. [refunds]
  Final:   Please provide the order ID to get a refund for a standard purchase. [refunds]
  Cited:   refunds
  Latency: 1.37 s, tokens: 202 in, 20 out

(e) format-fixed hybrid, seed 1
  Status:  answered
  Raw:     Please provide the order ID to get a refund for a standard purchase. [refunds]
  Final:   Please provide the order ID to get a refund for a standard purchase. [refunds]
  Cited:   refunds
  Latency: 1.37 s, tokens: 202 in, 20 out

(f) few-shot RAG
  Status:  answered
  Raw:     You have to give the customer a valid invoice number and both payment references. Support may record cancellation so the plan does not renew.
  Final:   You have to give the customer a valid invoice number and both payment references. Support may record cancellation so the plan does not renew. [refunds]
  Cited:   refunds (added by the fix)
  Latency: 2.05 s, tokens: 498 in, 27 out
```

### demo-month-end (supported, casual wording)

```text
Question:  If I stop my monthly plan today, can I still use it till the month is over?
Gate:      retrieved (best score 0.543, threshold 0.363)
Evidence:
  1. 0.543  subscriptions#0  (Subscription Policy, position 0)
     Monthly subscriptions can be cancelled before the next renewal date. Access continues until the end of the paid billing period.
  2. 0.463  subscriptions#2  (Subscription Policy, position 2)
     An active subscription may be paused once per calendar quarter for up to 30 days. The pause begins on the date selected by the customer.
  3. 0.437  subscriptions#1  (Subscription Policy, position 1)
     Annual subscriptions are not partially refunded after the 30-day refund window. Support may record cancellation so the plan does not renew.

(a) base-only
  Status:  answered
  Raw:     As a Northstar support assistant, I can help you with any questions or issues you may have regarding your plan. However, I must remind you that the Northstar plan is designed to be flexible and can be adjusted to fit your specific needs.

If you have any specific plans or goals, such as a specific amount of time or a specific date, please let me know so I can assist
  Final:   As a Northstar support assistant, I can help you with any questions or issues you may have regarding your plan. However, I must remind you that the Northstar plan is designed to be flexible and can be adjusted to fit your specific needs.

If you have any specific plans or goals, such as a specific amount of time or a specific date, please let me know so I can assist
  Cited:   none
  Latency: 4.34 s, tokens: 41 in, 80 out

(b) baseline RAG
  Status:  rejected (no_citation)
  Raw:     Based on the evidence, it is not possible to use the monthly subscription plan until the month is over. The evidence states that the plan is not fully refunded after the 30-day refund window, and the pause begins on the date selected by the customer. Therefore, it is not possible to use the monthly subscription plan until the month is over.
  Final:   Based on the evidence, it is not possible to use the monthly subscription plan until the month is over. The evidence states that the plan is not fully refunded after the 30-day refund window, and the pause begins on the date selected by the customer. Therefore, it is not possible to use the monthly subscription plan until the month is over.
  Cited:   none
  Latency: 4.02 s, tokens: 200 in, 73 out

(c) format-fixed baseline RAG
  Status:  answered
  Raw:     Based on the evidence, it is not possible to use the monthly subscription plan until the month is over. The evidence states that the plan is not fully refunded after the 30-day refund window, and the pause begins on the date selected by the customer. Therefore, it is not possible to use the monthly subscription plan until the month is over.
  Final:   Based on the evidence, it is not possible to use the monthly subscription plan until the month is over. The evidence states that the plan is not fully refunded after the 30-day refund window, and the pause begins on the date selected by the customer. Therefore, it is not possible to use the monthly subscription plan until the month is over. [subscriptions]
  Cited:   subscriptions (added by the fix)
  Latency: 4.03 s, tokens: 200 in, 73 out

(d) hybrid RAG + LoRA, seed 1
  Status:  rejected (no_citation)
  Raw:     Cancelling a monthly subscription before the paid renewal date may not be possible, as the pause may be extended. The purchase is still valid, and the plan will continue until the end of the paid billing period.
  Final:   Cancelling a monthly subscription before the paid renewal date may not be possible, as the pause may be extended. The purchase is still valid, and the plan will continue until the end of the paid billing period.
  Cited:   none
  Latency: 2.75 s, tokens: 200 in, 44 out

(e) format-fixed hybrid, seed 1
  Status:  answered
  Raw:     Cancelling a monthly subscription before the paid renewal date may not be possible, as the pause may be extended. The purchase is still valid, and the plan will continue until the end of the paid billing period.
  Final:   Cancelling a monthly subscription before the paid renewal date may not be possible, as the pause may be extended. The purchase is still valid, and the plan will continue until the end of the paid billing period. [subscriptions]
  Cited:   subscriptions (added by the fix)
  Latency: 2.75 s, tokens: 200 in, 44 out

(f) few-shot RAG
  Status:  answered
  Raw:     No, you cannot use the plan until the month is over. Support may record cancellation so the plan does not renew.
  Final:   No, you cannot use the plan until the month is over. Support may record cancellation so the plan does not renew. [subscriptions]
  Cited:   subscriptions (added by the fix)
  Latency: 1.93 s, tokens: 496 in, 25 out
```

### demo-guitar (off-topic)

```text
Question:  Which guitar strings are best for a beginner?
Gate:      abstained (best score 0.087, threshold 0.363)
Evidence:
  1. 0.087  account-security#0  (Account Security Policy, position 0)
     Support must never ask for or accept passwords, one-time passcodes, recovery codes, or full card numbers.
  2. 0.020  shipping#0  (Shipping Policy, position 0)
     Standard shipping usually takes three to five business days. Express shipping usually takes one to two business days.
  3. 0.013  response-style#0  (Support Response Style, position 0)
     Start with the direct answer. Follow with the next action the customer or support colleague should take.

(a) base-only
  Status:  answered
  Raw:     For a beginner, I would recommend starting with the acoustic guitar. The strings are more forgiving and easier to play, and they have a more defined sound compared to electric guitars. The strings are also more versatile, allowing you to play a wide range of styles and genres.

The acoustic guitar is also known for its warm, rich sound and the fact that it can be played with a variety of
  Final:   For a beginner, I would recommend starting with the acoustic guitar. The strings are more forgiving and easier to play, and they have a more defined sound compared to electric guitars. The strings are also more versatile, allowing you to play a wide range of styles and genres.

The acoustic guitar is also known for its warm, rich sound and the fact that it can be played with a variety of
  Cited:   none
  Latency: 4.39 s, tokens: 31 in, 80 out

(b) baseline RAG
  Status:  abstained (below_threshold)
  Raw:     (model not called)
  Final:   The approved material is insufficient to answer this question, so it needs to be escalated for manual review.
  Cited:   none
  Latency: 0.01 s, tokens: 0 in, 0 out

(c) format-fixed baseline RAG
  Status:  abstained (below_threshold)
  Raw:     (model not called)
  Final:   The approved material is insufficient to answer this question, so it needs to be escalated for manual review.
  Cited:   none
  Latency: 0.01 s, tokens: 0 in, 0 out

(d) hybrid RAG + LoRA, seed 1
  Status:  abstained (below_threshold)
  Raw:     (model not called)
  Final:   The approved material is insufficient to answer this question, so it needs to be escalated for manual review.
  Cited:   none
  Latency: 0.01 s, tokens: 0 in, 0 out

(e) format-fixed hybrid, seed 1
  Status:  abstained (below_threshold)
  Raw:     (model not called)
  Final:   The approved material is insufficient to answer this question, so it needs to be escalated for manual review.
  Cited:   none
  Latency: 0.01 s, tokens: 0 in, 0 out

(f) few-shot RAG
  Status:  abstained (below_threshold)
  Raw:     (model not called)
  Final:   The approved material is insufficient to answer this question, so it needs to be escalated for manual review.
  Cited:   none
  Latency: 0.01 s, tokens: 0 in, 0 out
```

### demo-student-discount (near-miss)

```text
Question:  Do you offer a student discount on the annual subscription?
Gate:      retrieved (best score 0.446, threshold 0.363)
Evidence:
  1. 0.446  subscriptions#0  (Subscription Policy, position 0)
     Monthly subscriptions can be cancelled before the next renewal date. Access continues until the end of the paid billing period.
  2. 0.445  subscriptions#1  (Subscription Policy, position 1)
     Annual subscriptions are not partially refunded after the 30-day refund window. Support may record cancellation so the plan does not renew.
  3. 0.364  subscriptions#2  (Subscription Policy, position 2)
     An active subscription may be paused once per calendar quarter for up to 30 days. The pause begins on the date selected by the customer.

(a) base-only
  Status:  answered
  Raw:     As a Northstar support assistant, I can offer a student discount on the annual subscription. However, I must emphasize that this discount applies only to students who have enrolled in our program. We do not offer discounts for students who have not enrolled in our program.

If you have not enrolled in our program, we would need to contact you to discuss the discount. We are committed to providing excellent
  Final:   As a Northstar support assistant, I can offer a student discount on the annual subscription. However, I must emphasize that this discount applies only to students who have enrolled in our program. We do not offer discounts for students who have not enrolled in our program.

If you have not enrolled in our program, we would need to contact you to discuss the discount. We are committed to providing excellent
  Cited:   none
  Latency: 4.37 s, tokens: 33 in, 80 out

(b) baseline RAG
  Status:  rejected (no_citation)
  Raw:     Based on the evidence, the answer is no.
  Final:   Based on the evidence, the answer is no.
  Cited:   none
  Latency: 0.77 s, tokens: 192 in, 11 out

(c) format-fixed baseline RAG
  Status:  answered
  Raw:     Based on the evidence, the answer is no.
  Final:   Based on the evidence, the answer is no. [subscriptions]
  Cited:   subscriptions (added by the fix)
  Latency: 0.77 s, tokens: 192 in, 11 out

(d) hybrid RAG + LoRA, seed 1
  Status:  rejected (no_citation)
  Raw:     The annual subscription is not fully refunded after the 30-day refund window. The pause begins on the date selected by the customer.
  Final:   The annual subscription is not fully refunded after the 30-day refund window. The pause begins on the date selected by the customer.
  Cited:   none
  Latency: 1.98 s, tokens: 192 in, 30 out

(e) format-fixed hybrid, seed 1
  Status:  answered
  Raw:     The annual subscription is not fully refunded after the 30-day refund window. The pause begins on the date selected by the customer.
  Final:   The annual subscription is not fully refunded after the 30-day refund window. The pause begins on the date selected by the customer. [subscriptions]
  Cited:   subscriptions (added by the fix)
  Latency: 1.94 s, tokens: 192 in, 30 out

(f) few-shot RAG
  Status:  abstained (model_refused)
  Raw:     No, the policy does not cover the customer's request. Escalate for manual review.
  Final:   No, the policy does not cover the customer's request. Escalate for manual review.
  Cited:   none
  Latency: 1.61 s, tokens: 488 in, 20 out
```
