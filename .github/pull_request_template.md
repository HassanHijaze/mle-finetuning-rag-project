# Checklist for the Fine-Tuning + RAG Project

<!-- If you are done with a topic mark the checkboxes with an `x` (like `[x]`) -->

- [x] I read and understood the tasks.
  - Evidence: `docs/plan.md` covers every requirement of the brief
- [x] I validated the policy sources, training examples, and evaluation cases and kept them separate.
  - Evidence: `reports/milestone1/README.md`, section "Data validation"
- [x] I chunked, embedded, and indexed the policy sources in a real vector index, preserving source metadata.
  - Evidence: `reports/milestone1/README.md`, section "Sample chunks"; `src/northstar_hybrid/index.py`
- [x] I defined a top-k setting and an evidence threshold so unsupported questions abstain.
  - Evidence: `reports/evaluation_report.md`, section 1; decisions 5, 23 and 26 in `docs/decisions.md`
- [x] I ran a real local LoRA training loop and saved the adapter separately from the base model.
  - Evidence: `reports/milestone2/README.md`, sections "Loss" and "Reload check"
- [x] I built baseline RAG and hybrid RAG + LoRA answer paths that use the same retriever and prompt format.
  - Evidence: `src/northstar_hybrid/systems.py`; `reports/milestone3/README.md`
- [x] Generated citations are validated against the retrieved evidence.
  - Evidence: `check_output` in `src/northstar_hybrid/systems.py`; `tests/test_systems.py`
- [x] I evaluated both systems on the same held-out cases and reported retrieval and answer metrics separately.
  - Evidence: `reports/evaluation_report.md`, section 1 (retrieval) and section 2 (answers)
- [x] I wrote `reports/evaluation_report.md` with failure analysis, adapter trade-offs, and a recommendation.
  - Evidence: `reports/evaluation_report.md`, sections 6 (cost), 9 (verdict) and 10 (failures)
- [x] I added tests and they pass from the documented environment.
  - Evidence: `tests/`; run `uv run pytest` after `uv sync`
- [x] I documented how to run the project and answered the submission questions.
  - Evidence: `README.md`, section "Quick start"; `reports/evaluation_report.md`, section 11

Bonus:

- [x] I included a base-model-only result to show the value of retrieval.
  - Evidence: system (a) in `reports/evaluation_report.md`, sections 2 and 3
- [x] I added an LLM-based judge as a separate metric while keeping a no-key evaluation path.
  - Evidence: "Judge details" in `reports/evaluation_report.md`, section 2; `evaluate` needs no key
