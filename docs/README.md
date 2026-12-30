# Technical Documentation Index — E-Commerce Product Recommendation Engine

This directory is the single source of truth for all technical documentation of the **E-Commerce Product Recommendation Engine**. Every architectural decision, dataset schema, data flow, algorithm design, model training plan, evaluation protocol, and development milestone is maintained here.

> **Current Project Status:** Phases 1–19 Completed. Full end-to-end hybrid recommendation pipeline, FastAPI REST API, React frontend, leakage-safe unseen-item offline evaluation, and GitHub preparation are complete and verified (`155` backend Pytest tests, `10` frontend Vitest tests).

## Document Map

| # | File | Scope |
| :-: | :--- | :--- |
| 01 | [01-project-overview.md](01-project-overview.md) | Problem statement, objectives, industry relevance, and scope |
| 02 | [02-requirements-analysis.md](02-requirements-analysis.md) | Functional, non-functional, user-facing, backend/ML, and security requirements |
| 03 | [03-system-architecture.md](03-system-architecture.md) | End-to-end architecture, component boundaries, offline vs. online serving |
| 04 | [04-data-flow.md](04-data-flow.md) | Stage-by-stage data transformations from raw logs to ranked UI responses |
| 05 | [05-project-structure.md](05-project-structure.md) | Directory tree, module responsibilities, and backend/frontend separation |
| 06 | [06-algorithms-and-dsa.md](06-algorithms-and-dsa.md) | Data structures, algorithms, complexity analysis, and custom vs. library boundaries |
| 07 | [07-dataset-planning.md](07-dataset-planning.md) | Dataset schemas, validation rules, synthetic generation plan, and chronological splits |
| 08 | [08-feature-engineering.md](08-feature-engineering.md) | User, item, and user-item feature definitions and leakage prevention |
| 09 | [09-ranking-model-planning.md](09-ranking-model-planning.md) | LightGBM LambdaMART training, negative sampling, grouping, and inference separation |
| 10 | [10-evaluation-strategy.md](10-evaluation-strategy.md) | Offline ranking metrics (Recall@K, Precision@K, MAP@K, NDCG@K) and bandit simulation |
| 11 | [11-development-roadmap.md](11-development-roadmap.md) | Incremental build phases, tasks, test gates, and completion criteria |
| 12 | [12-technical-decisions.md](12-technical-decisions.md) | Architecture Decision Records (ADRs), trade-offs, risks, and open items |

## Phase 3+ Implementation & Validation Docs

| File | Scope |
| :--- | :--- |
| [02-data-dictionary.md](02-data-dictionary.md) | Implemented `users.csv`, `items.csv`, and `events.csv` schemas |
| [03-data-pipeline.md](03-data-pipeline.md) | Synthetic data generation flow, implicit feedback, chronological splitting & CLI |
| [04-feature-engineering.md](04-feature-engineering.md) | Beginner-friendly guide to user, product, and interaction feature tables |
| [06-dataset-and-data-validation.md](06-dataset-and-data-validation.md) | Storage locations, safe loader checks, and non-destructive validation rules |
| [10-execution-and-validation-log.md](10-execution-and-validation-log.md) | Chronological log of verified phase milestones and test outputs |
