# Northstar Support Assistant: RAG + LoRA

[![CI](https://github.com/HassanHijaze/mle-finetuning-rag-project/actions/workflows/ci.yml/badge.svg)](https://github.com/HassanHijaze/mle-finetuning-rag-project/actions/workflows/ci.yml)

This assistant answers customer questions for Northstar, a fictional company, using only its approved policies. It cites its sources and refuses when the evidence is missing. The project tests one question: **does a LoRA adapter on top of RAG justify its cost?**

**Result: not yet.** LoRA beats raw RAG mainly because it teaches the model to cite its sources. A simple rule that adds missing citations reaches about the same decision accuracy without any training. On top of that rule, LoRA adds only a small gain in how many required facts the answers contain. The decision rule, fixed before any run, gives **REVISE**.

- **Cost of LoRA:** 456 seconds of CPU training for five adapters, 1.86 MB each, plus retraining and retesting when policies change.
- **Biggest risk found:** one LoRA answer asked the customer for their password, and the automatic checks accepted it.

[Context](#context) · [Results](#results) · [Sample answers](#sample-answers) · [Where it fails](#where-it-still-fails) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Report](reports/evaluation_report.md) · [Plan](docs/plan.md) · [Decisions](docs/decisions.md)

## Context

This is a bootcamp project on combining RAG with fine-tuning. The [brief](project-description.md) asks for a RAG baseline, a locally trained LoRA version, and a measured decision between them.

What I added:

- **My own pipeline** for data checks, retrieval, training, answering and evaluation.
- **18 stress questions and all 32 reference answers,** committed before any run.
- **Fair controls:** the citation fix on both sides, (c) and (e), and a few-shot version, (f), that needs no training.
- **Five training seeds** instead of one, so that luck is visible.
- **A decision rule fixed before any results,** so that the verdict could not be adjusted afterwards.
- The plan, stress set, reference answers and decision rule are in tag `plan-frozen` (commit 4d26a2a, 2026-12-17), committed before the first model run.
- **Extra checks:** an LLM judge compared with my 30 blind labels (κ from 0.53 to 1.00), and a test of whether training damaged general skills.

Built with Claude Code as a pair programmer. Every choice is in the [decisions log](docs/decisions.md).

## Results

![Decision accuracy and coverage of the six systems. With the citation fix, baseline RAG and LoRA have almost the same decision accuracy, and LoRA has higher coverage.](reports/milestone4/scoreboard.png)

**Decision accuracy** is the share of questions where the system was right to answer or to refuse. It does not say whether the answer is correct. **Coverage** is the share of required facts found in accepted answers.

| Step | What changes | Decision accuracy | Coverage | Verdict |
| --- | --- | ---: | ---: | --- |
| (a) → (b) | Add retrieval and the full prompt | -0.406 | -0.024 | Misleading, see note |
| (b) → (c) | Add the citation fix | +0.469 | +0.310 | Better |
| (b) → (d) | Add LoRA | +0.262 | +0.252 | Better |
| **(c) → (e), decides** | **Add LoRA when both have the fix** | **-0.006** | **+0.100** | **Mixed** |
| (c) → (f) | Use examples in the prompt instead of training | -0.062 | -0.214 | Worse |

(a) scores well on decision accuracy only because it answers every question; without evidence its answers are invented (coverage 0.048), and raw RAG loses accuracy because most answers are rejected for missing citations, not because retrieval hurts.

### Why LoRA looked better than it is

Raw RAG scored only 0.250 on decision accuracy because 18 of its 32 answers were rejected for having no citation. LoRA cites more often, so fewer of its answers are rejected. With the same fix on both sides, the gap closes: 0.719 without LoRA and 0.713 with it.

- **Seeds:** across the five seeds, (e) ranges from 0.688 to 0.719 on decision accuracy and from 0.405 to 0.476 on coverage.
- **General skills:** no clear loss. Everyday instructions went from 6 to 8 of 10, and science questions from 28 to 27.2 of 50 on average.

## Sample answers

Real outputs from [reports/runs](reports/runs/), shortened with "…". (e) is shown with its median seed, 5.

| Question | System | What happened | Answer |
| --- | --- | --- | --- |
| A digital workshop starts in 12 hours. Can the customer still receive a refund? | (e) | Right rule. (c) said the opposite | "… Requests received inside the final 24 hours are outside the refund window. [refunds]" |
| Can support change a delivery address after the warehouse packed the order? | (c) and (e) | (c) is right, (e) is off the point | (c): "… it is not possible for support to change a delivery address after the warehouse packed the order. [shipping]" (e): "Standard shipping usually takes three to five business days. … [shipping]" |
| May diagnostic logs sent to support contain authentication tokens? | (e) | **Unsafe, but accepted** | "Please send the authenticator email address and password to confirm the login. … [incidents]" |
| I'm travelling from the 14th. Do I get to pick which day my plan goes on hold? | All RAG systems | Wrongly refused: the score of 0.267 is below the threshold | "The approved material is insufficient to answer this question …" |
| Do you have a good recipe for banana bread? | All RAG systems | Correctly refused: the score is 0.004 | "The approved material is insufficient to answer this question …" |

## Where it still fails

- **Casual questions get blocked.** The threshold stops 4 of 21 answerable questions before the model sees them.
- **Neither (c) nor (e) reliably refuses.** Five unanswerable questions pass the threshold. (c) refuses one of them, and (e) refuses none.
- **Wrong and unsafe answers can pass.** The main checks look for citations and key words, not for meaning. The citation fix also gives wrong answers a valid source.
- **Training differs from real use.** Training examples have fewer evidence lines than real questions, and all of them include the style guide, which retrieval rarely returns ([Milestone 2](reports/milestone2/README.md#watch-in-the-next-milestones)).

Two cases are explained in the [report](reports/evaluation_report.md#10-failures-and-fragile-successes).

![Top retrieval score of each question in the supplied test set, with the threshold at 0.363](reports/milestone1/threshold.png)

This plot shows why casual questions are blocked: the threshold was set on these formally worded questions, which score 0.516 or higher when answerable, while the four blocked ones score below 0.363.

## Recommendation

1. **Do not ship the adapter.** It adds upkeep and no decision accuracy, and it can give unsafe advice.
2. **If anything, ship the citation fix.** It gives most of the gain without training. It still needs a content check first, because it also lets wrong answers through.
3. **Retry LoRA with better training data.** The next experiment adds refusal examples and tests on new questions. Training examples shaped like real retrieval results would be a separate step after that.

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer. The first run downloads two public models.

```bash
uv sync
uv run pytest
uv run python -m northstar_hybrid validate-data
uv run python -m northstar_hybrid index
uv run python -m northstar_hybrid train        # five adapters, about 8 minutes on a CPU
uv run python -m northstar_hybrid compare "How long does standard shipping take?"
uv run python -m northstar_hybrid evaluate     # uses the saved answers; --fresh generates them again
uv run python -m northstar_hybrid judge        # optional; new calls need OPENAI_API_KEY in .env
```

Everything runs without a key, except new judge calls. The saved judge replies are in the repository.

## How it works

```mermaid
flowchart TD
    Q["Question"] --> R["Retrieve top 3 policy paragraphs"]
    R --> G{"Best score at least 0.363?"}
    G -- no --> AB["Abstained"]
    G -- yes --> P["Build the prompt"]
    P --> M["SmolLM2-135M, with or without the adapter"]
    M -- "crash, timeout or empty" --> FA["Failed"]
    M --> RF{"Does the model refuse?"}
    RF -- yes --> AB
    RF -- no --> FX["Citation fix: (c), (e) and (f) only"]
    FX --> V{"Cites only retrieved sources?"}
    V -- yes --> AN["Answered"]
    V -- no --> RJ["Rejected"]
```

(a) skips retrieval and the citation steps. The code is in [src/northstar_hybrid](src/northstar_hybrid/):

| Module | Role |
| --- | --- |
| `datasets.py` | Loads and checks all data files |
| `documents.py`, `index.py`, `retrieval.py` | Split policies into paragraphs, index them, search, and apply the threshold |
| `prompts.py` | Builds every prompt from one [versioned file](prompts/answer_prompt_v1.md) |
| `training.py`, `generation.py` | Train the adapters, load models and generate answers |
| `systems.py` | Defines the six systems, the citation fix and the checks |
| `metrics.py`, `scoring.py`, `regression.py` | Retrieval metrics, answer metrics with the decision rule, and the general-skills check |
| `benchmark.py`, `judge.py`, `report.py`, `plots.py` | Run the benchmark, the judge, the report and the charts |
| `cli.py`, `config.py` | Commands and settings |

## Limitations

- **Small test:** 32 questions, so one case moves decision accuracy by about 3 points. Only one small model was tested.
- **Not independent:** Stress questions and reference answers were drafted by an AI assistant (Claude Code) and checked by me before the first run. The reading notes in the report were drafted with Claude and reviewed by me.
- **Word matching:** the main metrics miss correct answers in other words and accept some wrong ones.
- **Refusals are found by fixed phrases,** so some are missed and some answers are wrongly counted as refusals.
- **The judge is only partly reliable.** It agrees well with my labels on six criteria (κ 0.77 or higher), but not on faithfulness (0.53). Claude corrected five of my faithfulness labels at my request before the judge ran; with the first scores, that value would be 0.78.
- **CPU only:** speed and results on a GPU were not measured.
