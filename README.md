# fair-data-learning

**Band-gap prediction for oxides: a reproducible, end-to-end machine learning pipeline on materials data.**

It covers the full cycle, from raw data to a deployed model:
**data collection and cleaning** (Materials Project API) → **feature engineering** (pymatgen) →
**model comparison and tuning** (scikit-learn, XGBoost, Optuna) → **honest evaluation** on a held-out
test set → **interpretation and error analysis** → **deployment** (FastAPI, Docker).
Every step is versioned and traceable: DVC pipeline, MLflow experiment tracking, pytest + GitHub Actions CI,
and FAIR metadata with a queryable knowledge graph linking materials, dataset and model.

## Results

Predicting the DFT band gap of **1,000 Materials Project oxides** from 11 composition
and structure features plus crystal system.

| Model | CV R² (5-fold, train set) | CV MAE (eV) |
|---|---|---|
| Ridge (linear baseline) | 0.31 ± 0.05 | 0.90 |
| Random forest | 0.71 ± 0.07 | 0.47 |
| Gradient boosting (HistGB) | 0.73 ± 0.06 | 0.46 |
| **XGBoost** | **0.75 ± 0.06** | **0.43** |

**Held-out test set (200 materials, never used for training or tuning):
R² = 0.68, MAE = 0.44 eV, RMSE = 0.79 eV** (XGBoost).

| Predicted vs. true (test set) | What drives the prediction (test set) |
|---|---|
| ![pred vs true](reports/pred_vs_true_test.png) | ![feature importance](reports/feature_importances.png) |

**How the evaluation is set up**
- One fixed 80/20 split. All hyperparameter tuning (Optuna, 30 trials per model)
  and model selection use 5-fold CV on the 800 training materials only.
- Imputation, scaling and encoding sit inside a scikit-learn `Pipeline`, so they
  are re-fitted in every CV fold and never see validation or test data.
- Feature importance is permutation importance on the **test** set, per original
  feature.

**Findings**
- Tree ensembles beat the linear baseline by a wide margin (R² 0.31 → 0.75): the
  feature–band gap relationship is strongly non-linear.
- Formation energy is by far the strongest driver, followed by electron count and
  electronegativity spread, which is consistent with more ionic, more strongly bound oxides
  having larger gaps. Crystal system adds nothing once the other features are known.
- The test R² (0.68) is a little below CV (0.75 ± 0.06), and the model fits the training data
  almost perfectly (R² 0.999), so it is overfitting. More data or stronger
  regularisation are the obvious levers.
- The two largest errors are **metals** (true gap = 0 eV, 39% of the test set)
  predicted as semiconductors. A natural next step is a two-stage model:
  a metal/non-metal classifier, then a regressor for non-metals only.
- **Data-quality flag:** several of the worst predictions are molecular solids (CO, H₂CO,
  H₄C₂O) that the "oxide" query pulled in, and a 0 eV gap for CO is physically
  implausible. Filtering or flagging them is the next cleaning step to test.

The step-by-step analysis, including the error table, is in
[`notebooks/02_band_gap_prediction.ipynb`](notebooks/02_band_gap_prediction.ipynb).

## What's in this repository

- **Data science:** cleaning, feature engineering, CV-based model selection, Optuna tuning, held-out evaluation,
  permutation importance, error analysis ([notebook 02](notebooks/02_band_gap_prediction.ipynb), `src/train.py`, `src/evaluate.py`)
- **Reproducibility / MLOps:** DVC pipeline, MLflow tracking and model registry, pytest, GitHub Actions, Docker
- **FAIR data:** Schema.org/DCAT/PROV-O metadata, OWL ontology, RO-Crate, RDF knowledge graph with SPARQL queries

## Project Structure

```
fair-data-learning/
├── data/
│   ├── raw/          # Original data from Materials Project
│   └── processed/    # Cleaned, feature-engineered data (DVC-managed)
├── notebooks/        # Jupyter notebooks for exploration and modeling
├── src/              # Reusable Python modules (pipeline stages)
├── tests/            # pytest unit tests for data & training code
├── metadata/         # FAIR metadata (Schema.org, DCAT)
├── models/           # Trained model artifacts (DVC-managed)
├── params.yaml       # ML configuration (features, models, mlflow)
├── dvc.yaml          # DVC pipeline: features -> train -> evaluate
├── Makefile          # Shortcuts: make setup/test/pipeline/ui
└── requirements.txt  # Python dependencies
```

## Getting Started

```bash
# 1. Environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. API key for fetching data (optional for re-running)
echo "MP_API_KEY=your_key_here" > .env

# 3. Run the full ML pipeline (DVC)
dvc repro

# 4. Inspect metrics
dvc metrics show

# 5. View experiment tracking
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000
```

## MLOps Workflow

| Tool | Purpose in this repo |
|------|----------------------|
| DVC | Version data + pipeline stages, caching, reproducibility |
| MLflow | Track experiments (params, metrics), model registry |
| pytest | Unit tests for feature engineering and pipeline code |
| GitHub Actions | CI: run tests + pipeline on every push (`dvc repro`) |
| Makefile | Convenience wrappers (`make test`, `make metrics`, `make ui`) |

### Pipeline stages

```
data/mp_oxides_clean.csv --features--> features.parquet
features.parquet --train--> train/test split, Optuna tuning, CV --> model.pkl + metrics.json
model.pkl --evaluate--> reports/ (test-set plots + feature importances)
mp_oxides_clean.csv + model.pkl + metrics.json --semantic--> knowledge_graph.ttl (RDF)
```

Change a value in `params.yaml` (e.g. a tuning range or `tuning.n_trials`)
and rerun `dvc repro` — only affected stages re-run.

## FAIR / Semantic Layer

- `metadata/dataset_metadata.jsonld` — machine-readable metadata using Schema.org + DCAT + PROV-O
- `metadata/materials_ontology.owl` — OWL ontology (classes/properties), editable in Protégé
- `metadata/ro-crate-metadata.json` — RO-Crate research object bundle
- `src/vocab.py` — URIs/namespaces for the materials ontology
- `src/rdf.py` — builds `knowledge_graph.ttl` (13k triples: materials → structures → properties → provenance)
- `src/model_rdf.py` — model provenance as RDF, merged into the same graph (see below)
- `src/sparql.py` — example SPARQL queries (run via `python src/sparql.py`)
- `notebooks/03_fair_semantic_layer.ipynb` — interactive walkthrough
- `CITATION.cff` — cite this repository (shown automatically on GitHub)
- `.zenodo.json` — Zenodo archive config (publish a GitHub Release → DOI)
- `FAIRNESS_CHECKLIST.md` — 15 FAIR sub-principles mapped to evidence (9/15 fully met)

Regenerate bundled artifacts:

```bash
python src/ontology.py   # -> metadata/materials_ontology.owl
python src/ro_crate.py   # -> metadata/ro-crate-metadata.json
```

## Semantic MLOps (model provenance in the knowledge graph)

`src/model_rdf.py` asserts the training history of `model.pkl` as RDF, using
the **PROV-O** and **ML-Schema** W3C vocabularies, and merges it into the same
graph as the materials:

```
model  --prov:wasGeneratedBy-->  run  --mls:hasInput-->  dataset (mp-oxides-v1)
                                    --mls:hasOutput-->   evaluation (CV R² = 0.75, test R² = 0.68)
                                    --mls:hasOutput-->   model
model  --prov:wasAttributedTo--> orcid:0000-0002-3072-8217   (FAIR F3)
model  --owl:versionInfo-->      <git sha>
```

The model URI is **content-addressed** (md5 of `model.pkl`), so the identity of
an artifact is a fingerprint of its exact bytes. Because materials, dataset and
model share one graph, a single SPARQL query traverses the whole chain, e.g.
`materials_behind_the_model` returns the material count, dataset, model and CV
R² together:

```sparql
?dataset prov:hadMember ?material .
?model   a mls:Model ; prov:wasGeneratedBy ?run .
?run     mls:hasInput ?dataset ; mls:hasOutput ?evaluation .
?evaluation mls:specifiedBy meas:cv_r2_mean ; mls:hasValue ?cvR2 .
```

This is what MLflow cannot do on its own: its facts stay inside MLflow, whereas
here they are queryable *alongside the data and the materials they describe*.

## Deployment (FastAPI + Docker)

The trained model is served as a REST API with input validation and
auto-generated OpenAPI docs.

```bash
# Local
make serve      # http://localhost:8000/docs

# Container
make docker-build && make docker-run
```

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Liveness probe (`model_loaded` flag) |
| `/model-info` | GET | Provenance: best model, CV + held-out test metrics, features (FAIR/R) |
| `/predict` | POST | `formula` + properties → predicted band gap (eV) |
| `/docs` | GET | Interactive Swagger UI |

Example:

```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"formula":"MgO","formation_energy_per_atom":-3.0,"density":3.58,
       "nsites":4,"energy_above_hull":0.0,"crystal_system":"Cubic",
       "space_group":"Fm-3m"}'
# {"formula":"MgO","predicted_band_gap_eV":4.4658}
```

**Production patterns implemented:**
- Model loaded **once** at startup (lifespan), not per request (~35 ms/prediction)
- Feature engineering **shared** with training via `src.data` — avoids train/serve skew
- Schema-driven input validation (Pydantic) → free OpenAPI docs
- Non-root container user, `HEALTHCHECK` using the `/health` endpoint
- `.dockerignore` excludes `.env`, venv, and DVC cache so secrets never enter the image

> Note: `models/model.pkl` is DVC-tracked (gitignored), so run `dvc pull`
> before `docker build` on a fresh clone.

## Data Source

Materials Project API: https://next-gen.materialsproject.org/api

## Background

This project started as a structured self-study plan for FAIR data infrastructure and MLOps;
see [LEARNING_ROADMAP.md](LEARNING_ROADMAP.md).

## License

Apache 2.0