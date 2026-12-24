# AGENTS.md — RinKaname/Afterimage-Commonsense-Constrained

> Migrated from Google Jules memories for Google Antigravity.

## Workflow & Preferences

- Before making code changes, enter deep planning mode: ask clarifying questions to confirm assumptions and requirements (avoiding questions whose answers can be derived directly from the codebase). Create an execution plan only after requirements are clear; once approved, execute autonomously without asking for further confirmation unless blocked.

## Build, Run & Test

- Repository structure convention: Exploratory analysis scripts and reports belong in the eda/ directory. Iterative testing scripts, model comparisons, feature importance scripts, and logs belong in the experiments/ directory. Final pipeline deliverables (e.g., solution.py, train_bge_advanced.py) should reside in the root directory.
- While the target production platform enforces a strict offline environment, for testing and benchmarking purposes, the preferred embedding model is the user's custom fine-tuned model 'RinKana/bge-small-en-v1.5-afterimage-v.0.1' to measure maximum potential.
- Project dependencies include numpy, pandas, scipy, scikit-learn, tqdm, sentence-transformers, torch, and datasets.

## Architecture & Project Notes

- When fine-tuning SentenceTransformers with MultipleNegativesRankingLoss and an InformationRetrievalEvaluator, the TrainingArguments must explicitly set metric_for_best_model (e.g., to the evaluator's MRR metric) and greater_is_better=True to avoid 'eval_loss' KeyErrors.
- The modeling pipeline relies on a SentenceTransformer dense embedding model and a HistGradientBoostingClassifier, leveraging footprint-aware similarity features, immediate context coherence, and lexical overlap heuristics for candidate selection.
- The official project execution environment is strictly CPU-only (no GPU or TPU support available) with limits of 10 CPU cores and 64 GB RAM, though Kaggle environments with GPU support may be used for model fine-tuning.
- The repository is for the Afterimage-Commonsense-Constrained machine learning challenge, focusing on multi-turn dialogue inverse-reasoning and reconstruction.
