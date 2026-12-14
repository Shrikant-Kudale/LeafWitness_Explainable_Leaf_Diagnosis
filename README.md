<div align="center">

# 🍃 LeafWitness

**Explainable leaf-disease recognition that shows where it looked and cites its advice.**

[![Python](https://img.shields.io/badge/Python-3.13-27633b)](https://docs.python.org/3/)
[![PyTorch](https://img.shields.io/badge/PyTorch-training-a53f17)](https://pytorch.org/docs/stable/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-inference-1f4e7a)](https://onnxruntime.ai/docs/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-27633b)](https://fastapi.tiangolo.com/)
[![Pydantic](https://img.shields.io/badge/Pydantic-contracts-a53f17)](https://docs.pydantic.dev/)
[![SQLite](https://img.shields.io/badge/SQLite-WAL-1f4e7a)](https://www.sqlite.org/wal.html)
[![React](https://img.shields.io/badge/React-19-1f4e7a)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-strict-27633b)](https://www.typescriptlang.org/docs/)
[![Vite](https://img.shields.io/badge/Vite-8-a53f17)](https://vite.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-4-1f4e7a)](https://tailwindcss.com/docs)
[![Vercel](https://img.shields.io/badge/Vercel-ready_to_deploy-13241b)](https://vercel.com/docs)
[![Groq](https://img.shields.io/badge/Groq-optional-a53f17)](https://console.groq.com/docs)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-optional-1f4e7a)](https://openrouter.ai/docs)
[![Pollinations](https://img.shields.io/badge/Pollinations-opt--in-27633b)](https://pollinations.ai/)
[![License](https://img.shields.io/badge/License-MIT-13241b)](LICENSE)

</div>

> [!WARNING]
> This is a research and portfolio project, not an agronomy tool. It is **98.3% accurate on lab photos and 22.3% accurate on field photos**. The confidence cutoff does not protect you outdoors: on field photos it still answers 41% of them and is right on 32% of those.

## 🎯 1. Problem, constraints and failure model

**Problem.** A grower sees spots on a leaf and wants to know what they are, why a model thinks so, and what to do.

**Constraints.** Training and measurement used 2 CPU threads and no GPU. The public demo must work with no API key. A photo is never required to leave the device in the Vercel build.

**Assumptions.** One leaf, filling the frame, on a plain background, from one of 14 crops and 38 classes. There is no "not a leaf" or "unknown disease" class.

| Failure or threat | What the system does | What it does not do |
|---|---|---|
| Blurry, dark, bright or non-leaf photo | Rejected by deterministic checks before any advice | The leaf-colour test is crude: any textured green object passes it |
| Low confidence | No diagnosis or advice below p = 0.71 | Does not catch confident mistakes, which are common on field photos |
| Invented advice from a language model | Schema check, Critic pass, citation and word-overlap check; otherwise the notes are quoted | Word overlap does not prove meaning: a negated sentence can pass |
| Prompt injection in the question | Question treated as data; retrieval limited to the predicted class | Not adversarially tested against a live model |
| Provider down, slow or rate limited | Timeouts, one retry with jitter, next provider, then notes verbatim | |
| Oversized or malformed upload | 8 MB, 8000 px, JPEG/PNG/WebP only; one error envelope, no tracebacks | |
| Abuse of the public API | Per-instance rate limit, CORS allowlist | No authentication; the limit resets per serverless instance |

## 💡 2. Solution and design philosophy

The classifier decides; deterministic code gates; a language model only rewords retrieved notes.

| Principle | Where you see it |
|---|---|
| Most important first | Overview opens on a real, freshly computed result |
| Show the evidence | The "witness lens": move over the leaf to see the Grad-CAM heatmap |
| Progressive disclosure | Formulas and cutoffs sit in expandable badges |
| Honest confidence | Verdict states the outdoor error rate next to every answer |
| Immediate feedback | Damage sliders re-run the model on release |

| Page | What you can do |
|---|---|
| Overview | See a live example and the lab-versus-field numbers |
| Sandbox | Upload, drop or pick a photo; blur, darken, rotate or cover it; ask for advice |
| Trace | Photo checks, probabilities, 7×7 attribution grid, retrieval scores, agent steps |
| Data | Filter and export history (CSV, JSON), search notes, see class balance |
| Evaluation | Baselines, cutoff slider, calibration, faithfulness, faults, retrieval, latency |

The browser test drives all five pages in local mode, against the built site with a serverless-style API, and it checks for sideways scrolling at 390 px.

## 📊 3. Data, validation and storage

| Set | Source | Photos | Use |
|---|---|---|---|
| Train | [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) | 9,681 | Fitting (capped at 260 per class) |
| Validation | PlantVillage | 1,723 | Checkpoint, temperature, cutoffs |
| Test | PlantVillage | 3,542 | Lab result |
| Field | [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | 2,576 | Field result; never used for fitting or tuning |

**Split.** Seed 42, grouped by physical leaf. Leaf IDs exist for 40,490 of 54,305 photos (75%). The other 25% are grouped in blocks of 10 consecutive shot numbers, which is a heuristic.

**Photo checks** (`configs/thresholds.yaml`, set from validation photos): brightness 59 to 203, sharpness (Laplacian variance) ≥ 40, leaf-coloured share ≥ 0.12. Non-finite values and impossible dimensions raise an error.

**Storage.** Local mode uses SQLite in WAL mode: `history(id PK, created_at, class_name, confidence, status, mode)`, newest 500 rows kept. The Vercel build uses IndexedDB. Photos are not stored. History is written after the decision, and a failed write never blocks it.

**Knowledge base.** 90 short notes in `data/knowledge.json`, **written for this project and not reviewed by an agronomist**. They have no external references. Replace them with reviewed extension material before any real use.

**Privacy.** In the Vercel build the photo stays in the browser. Only the class name, confidence and your optional question go to the server and, if configured, to an LLM provider.

## 🏗️ 4. System architecture

```mermaid
flowchart LR
  P[Leaf photo] --> C{Where can the model run?}
  C -->|local| PY[FastAPI + ONNX Runtime]
  C -->|Vercel| WEB[Browser + onnxruntime-web]
  PY --> M[(leafnet.onnx<br/>logits + Grad-CAM)]
  WEB --> M
  M --> G{Quality checks and<br/>confidence cutoff}
  G -->|fail| STOP[No advice]
  G -->|pass| API["/api/explain"]
  API --> R[BM25 + LSA retrieval<br/>filtered to predicted class]
  R --> E[Explainer LLM]
  E --> K[Critic LLM]
  K --> V[Citation check in code]
  V --> UI[Cited advice]
  PY -.history.-> DB[(SQLite WAL)]
  WEB -.history.-> IDB[(IndexedDB)]
```

## 🔄 5. Execution and agent workflow

```mermaid
sequenceDiagram
  actor U as Grower
  participant W as Web app
  participant M as ONNX model
  participant S as Explain service
  participant L as LLM provider
  U->>W: photo
  W->>M: 224x224 tensor
  M-->>W: logits, 7x7 Grad-CAM
  alt rejected or below cutoff
    W-->>U: reason, no advice
  else confident
    W-->>U: diagnosis and heatmap
    U->>W: Get advice
    W->>S: class, confidence, question
    S->>S: retrieve 3 notes
    S->>L: Explainer (JSON)
    L-->>S: claims with note IDs
    S->>L: Critic
    L-->>S: unsupported indexes
    S->>S: citation check
    S-->>W: surviving claims (or notes verbatim)
    W-->>U: cited advice
  end
```

There are two LLM agents (Explainer and Critic) between two deterministic steps (retriever and citation check). Provider order is Groq, then OpenRouter, then Pollinations if `ENABLE_POLLINATIONS=true`. The whole chain has a 14 s budget.

## 🧮 6. Algorithms and cutoffs

| Item | Formula | Justification |
|---|---|---|
| Confidence | `p = softmax(logits / T)`, T = 0.64 | T minimises validation negative log-likelihood |
| Answer gate | `p ≥ 0.71` | Lowest cutoff with ≥99% validation accuracy, floor 0.70 fixed in advance |
| Grad-CAM | `M = ReLU(Σₖ gₖ Aₖ)` | `g = W1ᵀ (W2[c] ⊙ hardswish′(z))` in closed form, so it runs in any ONNX runtime without autograd |
| BM25 | `Σ idf · tf(k1+1) / (tf + k1(1−b+b·len/avg))`, k1 = 1.5, b = 0.75 | Standard defaults |
| Dense index | TF-IDF, then SVD to 64 dimensions, cosine similarity | Latent semantic analysis, **not a neural embedding**; one fitted projection serves notes and queries |
| Fusion | `Σ 1/(60 + rank)` | Reciprocal rank fusion |
| Grounding | `|claim ∩ note| / |claim| ≥ 0.5` | A chosen value, not tuned |

Closed-form Grad-CAM matches PyTorch autograd (`eval/results/parity.json`). An early version clipped the hardswish gradient and was 33% off; a regression test now covers it.

## 📈 7. Evaluation

![Baseline ladder](docs/assets/baseline_ladder.png)

| Rung | Model | Lab accuracy (95% CI) | Lab macro-F1 | Field accuracy (95% CI) | Field macro-F1 |
|---|---|---|---|---|---|
| Trivial | Majority class | 2.8% (1.6% to 4.2%) | 0.001 | 3.6% (2.9% to 4.3%) | 0.003 |
| Simple | Colour histogram + logistic regression | 59.8% (57.4% to 62.4%) | 0.580 | 3.0% (2.4% to 3.7%) | 0.025 |
| Strong | Frozen ImageNet MobileNetV3 + logistic regression | 96.5% (95.7% to 97.3%) | 0.967 | 16.6% (15.2% to 18.0%) | 0.155 |
| **Chosen** | **Fine-tuned MobileNetV3-Large** | 98.3% (97.7% to 98.8%) | 0.984 | 22.3% (20.7% to 24.0%) | 0.215 |

![Threshold sensitivity](docs/assets/threshold_sensitivity.png)

**Calibration.** Expected calibration error on lab photos fell from 0.061 to 0.004 with temperature scaling. On field photos it **rose** from 0.222 to 0.423: sharpening that is right for lab photos makes field mistakes more confident.

**Gate.** Lab: answers 96.4%, right on 99.1%. Field: answers 40.9%, right on 32.3%.

**Heatmap faithfulness** (500 lab photos, 10 of 49 cells blanked). Confidence fell 16.2% for highlighted cells against 1.5% for random cells; difference 95% CI 12.3% to 17.1%. This shows the highlighted areas matter more than random ones, not that they are the diseased tissue.

![Fault injection](docs/assets/fault_injection.png)

| Damage | Accuracy if forced | Rejected by photo checks | Answered | Accuracy when answered |
|---|---|---|---|---|
| clean | 98.8% | 1.6% | 97.0% | 99.4% |
| blur r=2 | 95.6% | 100.0% | 0.0% | n/a |
| blur r=5 | 33.2% | 100.0% | 0.0% | n/a |
| brightness x0.4 | 98.2% | 93.4% | 6.6% | 100.0% |
| brightness x1.6 | 98.6% | 25.4% | 71.6% | 99.4% |
| jpeg q=10 | 90.0% | 0.8% | 83.4% | 95.7% |

The photo checks are strict: they reject most mildly blurred or dim photos that the model would usually have classified correctly. That trades coverage for caution.

**Retrieval** (31 questions over 90 notes, without the class filter):

| Method | Recall@1 | Recall@3 | MRR |
|---|---|---|---|
| random | 0.0% | 0.0% | 0.039 |
| bm25 | 74.2% | 96.8% | 0.858 |
| lsa | 74.2% | 93.5% | 0.841 |
| hybrid | 74.2% | 96.8% | 0.856 |

The hybrid does **not** beat BM25 alone. The questions were written by the same author as the notes, so these scores are optimistic. No answer-groundedness or live-LLM evaluation was run.

![Latency](docs/assets/latency.png)

### Evaluation card

| Field | Value |
|---|---|
| Task and metric | 38-class single-label leaf classification; accuracy and macro-F1 |
| Data | Real photos from PlantVillage (lab) and PlantDoc (field); labels as published, not re-verified |
| Split and seeds | Leaf-grouped, seed 42; one training seed |
| Baselines | Table above: trivial, simple, strong |
| Chosen system | Lab 98.3%, field 22.3%; 95% CIs by bootstrap over leaf groups (2,000 resamples) |
| Ablations | With and without temperature scaling; BM25 vs LSA vs hybrid. No augmentation or architecture ablation |
| Latency | Preprocess p50 4.4 / p95 5.5 ms; inference p50 4.7 / p95 6.1 ms (Xeon 2.3 GHz, 2 threads, 256 px input). Browser and LLM latency not measured |
| Cost | No paid service required |
| Leakage audit | No leaf group crosses train, validation and test (tested). 25% of groups are heuristic. Cutoffs chosen on validation only |
| What the numbers do not prove | Usefulness on real farms, robustness to unknown diseases, or correctness of the advice |
| Date and versions | 2026-12-13; Python 3.13.18, ONNX Runtime 1.29.0; see `requirements-train.txt` |
| Reproduce | `sh scripts/fetch_data.sh && make train eval` |

Weakest field classes include soybean healthy, tomato bacterial spot and tomato mosaic virus, each with 0% recall (`eval/results/metrics.json`).

## 🚀 8. Quick start

### Local (VS Code)

Needs Python 3.13 and Node.js 22.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                  # optional: add GROQ_API_KEY or OPENROUTER_API_KEY
python dev.py                                         # http://localhost:5173
```

The header shows **Local Engine Connected**. Tests: `python -m pytest`, then `cd frontend && npm test && npm run build`.

### Vercel

1. Push this folder to GitHub and import it at [vercel.com/new](https://vercel.com/new). Leave the framework preset to `vercel.json`.
2. Optionally add `GROQ_API_KEY` or `OPENROUTER_API_KEY` in Project Settings → Environment Variables. Never commit a key.
3. Deploy. The header shows **Vercel Edge Demo Mode**, and the model runs in the visitor's browser (about 17 MB model plus 4 MB compressed runtime on first load).

With no key, advice is quoted from the notes. This configuration has **not been deployed yet**; after deploying, check `/api/health` and `/api/ready`.

## 📁 9. Repository

```
├── api/              index.py (Vercel), main.py (app), _routers/, _deps.py, _errors.py
├── src/leafwitness/  core/ (pure), adapters/, services/, schemas/, storage/, security/, observability/
├── configs/          settings.py (only env reader), thresholds.yaml
├── pipelines/        01_ingest, 03_knowledge, 04_train, 05_evaluate
├── eval/             baselines.py, benchmarks/, golden_sets/, results/
├── tests/            unit/, integration/, api/, regression/
├── frontend/         React app; public/model/leafnet.onnx; public/samples/
├── data/             knowledge.json, classes.json, class_counts.json
├── models/           split.json (exact files in each split)
└── docs/assets/      charts and diagrams
```

Files in `api/` starting with `_` are deliberately ignored by Vercel's function builder.

## 🔍 10. Limitations and docs-versus-code audit

**Not implemented:** authentication, shared rate limiting, a Dockerfile, `/metrics`, an unknown-class detector, field-data fine-tuning, a neural embedding model.

**Deviations from the playbook:** the 17 MB model is committed so the static deployment can serve it; there is no `pyproject.toml`; `logging.yaml` is replaced by a small JSON logger.

**Next steps:** fine-tune with field photos from a separate training split, add leaf segmentation or an unknown class, have an agronomist review the notes.

| # | Release check | Status | Evidence or exception |
|---|---|---|---|
| 1 | Honest README | Met | Numbers generated from `eval/results/` |
| 2 | Pure core, adapters at edges | Met | `test_core_stays_pure` |
| 3 | Typed contracts | Partial | Pydantic and TypeScript mirrors; no mypy run |
| 4 | Dependency injection | Met | `api/_deps.py`; tests inject fakes |
| 5 | Config and secrets | Met | `.env.example` test; no secrets in the tree; gitleaks not run |
| 6 | Reproducible, one command | Partial | Pinned versions, `python dev.py`; no Docker; training needs about 7 GB of downloads |
| 7 | Auth matrix | **Exception** | Public demo without accounts |
| 8 | Two-layer validation | Met | API schemas and `core/validation.py`; NaN and range tests |
| 9 | Model output untrusted | Met | Malformed-output, retry and timeout tests with a mock transport |
| 10 | Durable state | Met locally | WAL, idempotent upsert; serverless keeps no server state |
| 11 | Cross-stage invariants | Met | Parity tests for Grad-CAM, ONNX and browser preprocessing |
| 12 | Tests in CI | Partial | Workflow included; it has not run on GitHub |
| 13 | Baselines and uncertainty | Met | Section 7; single training seed |
| 14 | Observability | Partial | Stage timings, JSON logs, health and ready; no metrics endpoint |
| 15 | Docs-versus-code audit | Partial | Provider calls never made live; Vercel not deployed |

| Claim | Evidence |
|---|---|
| Lab and field accuracy | `eval/results/metrics.json` |
| Browser matches Python | `frontend/tests/parity.test.ts` |
| Advice is withheld below the cutoff | `test_low_confidence_gets_no_advice_and_no_llm_call` |
| Invented advice is removed | `test_invented_advice_is_removed_and_grounded_advice_kept` (mock model) |
| Groq model is current | [Groq deprecations page](https://console.groq.com/docs/deprecations.md), checked 2026-12-13 |

**Authorship.** Code, notes and documentation were generated by Claude (Anthropic's AI assistant) from the owner's playbook and project brief. Review it and be able to explain it before presenting it as your own work.

## 📄 11. License and attribution

Code: MIT (`LICENSE`). Data and weights keep their own terms: PlantVillage sample photos CC BY-SA 3.0; PlantDoc sample photos CC BY 4.0 (Singh et al., 2020); ImageNet-pretrained weights from [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0).
