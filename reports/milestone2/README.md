# Milestone 2: Adapter Training

Evidence for the second milestone in [docs/plan.md](../../docs/plan.md). Nothing was run on the evaluation, stress, reference-answer or regression files.

**In short:** five LoRA adapters were trained on the 16 supplied examples, one per seed. The loss fell from about 1.68 to 0.56 in every run, and every adapter reloads correctly. This shows that training works, not that the answers are better. Milestone 4 tests that.

## Reproduce

Run from the project root. The first run downloads the base model.

```bash
uv run python -m northstar_hybrid train                  # all five seeds
uv run python -m northstar_hybrid train --seed 1         # one seed
uv run python -m northstar_hybrid adapter-info --seed 1
uv run python -m northstar_hybrid reload-check --seed 1
```

The adapters are saved in `artifacts/adapters/seed-N/`, separate from the base model. That folder is not in Git.

## Configuration

Fixed before the first run in decision 28 of the [decisions log](../../docs/decisions.md), and the same for every seed.

| Setting | Value |
| --- | --- |
| Base model | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Revision | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| LoRA target modules | `q_proj`, `v_proj` |
| Rank / alpha / dropout | 8 / 16 / 0.05 |
| Epochs | 8, with 16 steps each |
| Optimizer | AdamW, learning rate 2e-4 (constant), weight decay 0.01 |
| Batch size | 1 |
| Token limit per example | 256 |
| Seeds | 1, 2, 3, 4, 5 |
| Device | CPU |
| Libraries | Python 3.13.18, PyTorch 2.15.0, Transformers 5.22.0, PEFT 0.21.2, NumPy 2.5.4 |

**Parameters:** 460,800 of 134,975,808 are trainable (0.341%).

## Training format

- **Same format as inference:** one function builds the prompt for both, from `prompts/answer_prompt_v1.md` and the model's own chat template.
- **End token:** every training answer ends with `<|im_end|>`, so the model learns to stop.
- **Loss on the answer only:** prompt tokens have the label -100. In `train-refund-01`, 162 prompt tokens are ignored, and the 35 tokens of the answer and end token count.
- **Length:** all 16 examples fit, with 134 to 197 tokens. None is cut.

## Loss

![Training loss per epoch for the five seeds. All five lines fall together from about 1.68 to about 0.56.](loss.png)

| Seed | Epoch 1 | Epoch 4 | Epoch 8 | Training time (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.683 | 1.038 | 0.558 | 90.9 |
| 2 | 1.674 | 1.040 | 0.560 | 91.6 |
| 3 | 1.672 | 1.042 | 0.567 | 91.8 |
| 4 | 1.676 | 1.049 | 0.562 | 92.1 |
| 5 | 1.683 | 1.040 | 0.561 | 90.0 |

**Reading:**

- **The average loss does not reach zero.** It ends at about 0.56 and is still falling, so training had not levelled off.
- **Memorising is still a risk.** `train-security-03` ends at a loss of about 0.06, and all five adapters repeat its answer word for word. With 16 examples seen 8 times each, other answers may be partly memorised too. The report therefore shows the three overlap cases separately.
- **The seeds behave almost the same in training.** The final losses differ by only 0.01. Their answers can still differ.
- **There is no validation loss,** because 16 examples are too few to split. The best number of epochs is therefore unknown.

## Reload check

Each adapter was loaded onto a fresh base model and answered one training question. The loader first checks the base model, its revision, and the SHA-256 of the training and prompt files, and refuses an adapter that does not match.

- **Question** (`train-security-03`): A customer reports a suspicious login. Draft the reply.
- **Answer from all five adapters:** Reset the password, sign out other sessions, and enable multi-factor authentication. [account-security]

| Seed | Loss after training | Loss after reload | Loss without adapter | Answer | Ended by itself |
| ---: | ---: | ---: | ---: | --- | --- |
| 1 | 0.0560 | 0.0560 | 1.0824 | identical to the training answer | yes |
| 2 | 0.0614 | 0.0614 | 1.0824 | identical to the training answer | yes |
| 3 | 0.0615 | 0.0615 | 1.0824 | identical to the training answer | yes |
| 4 | 0.0640 | 0.0640 | 1.0824 | identical to the training answer | yes |
| 5 | 0.0573 | 0.0573 | 1.0824 | identical to the training answer | yes |

This proves that saving and loading work. It says nothing about quality, because the model has seen this example in training.

## Cost

| Item | Value |
| --- | ---: |
| Training time, all five seeds | 456 s (7.6 min) |
| Training time per seed | 90 to 92 s |
| Adapter weights, per seed | 1.86 MB |
| Base model weights | 269 MB |

Training time excludes loading the model.

## Watch in the next milestones

- **Training evidence differs from real evidence.** All 16 training examples contain a `[response-style]` line. On `cases.json`, retrieval never returned that document in the top 3, so the adapters will see a different mix of evidence than in training.
- **Training evidence is shorter.** Training examples have one or two evidence lines. At inference there are three.
