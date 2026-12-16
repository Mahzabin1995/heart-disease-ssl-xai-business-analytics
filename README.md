# Heart Disease Risk Prediction with Self-Supervised Learning, Explainable AI and Healthcare Business Analytics

An offline-first research companion to **Heart Disease Risk Prediction Using Machine Learning and Explainable AI: A Data-Driven Approach for Early Diagnosis and Prevention**.

## Researcher spotlight: Mahzabin Binte Rahman

**Mahzabin Binte Rahman — First author and student researcher, Trine University**

- [GitHub](https://github.com/Mahzabin1995)
- [Google Scholar](https://scholar.google.com/citations?user=2YdyhAoAAAAJ&hl=en)
- Affiliation on the supplied manuscript: Trine University, Detroit, Michigan, United States.

Mahzabin Binte Rahman's documented technical contribution is central to this research: implementing the SimCLR self-supervised learning model and optimizing the training and evaluation pipeline. Those responsibilities turn a research design into an experimentally assessable system and support reproducibility, representation learning and meaningful technical evaluation. This companion highlights her documented implementation expertise through a modular, offline workflow that makes the approach easier to inspect, test and extend.

The manuscript also credits Mohammad Yasin with experimental validation, SHAP analysis and visualization; Md. Faishal Ahmed Rudro (corresponding author) with proposing the study, developing the EDA–SimCLR–SHAP framework design and leading research and manuscript preparation; and Afiah Rahman and Zannatul Ferduse Khushbu with data preparation, EDA, literature review, business analysis and editing. All authors reviewed and approved the final manuscript. See [contribution record](docs/CONTRIBUTIONS.md). Additional individual roles must be verified by the authors before being added.

## Paper and companion status

- Authors (manuscript order): Mahzabin Binte Rahman, Mohammad Yasin, Md. Faishal Ahmed Rudro, Afiah Rahman, Zannatul Ferduse Khushbu.
- [Public preprint listing](https://www.researchgate.net/publication/397676950_Heart_Disease_Risk_Prediction_Using_Machine_Learning_and_Explainable_Ai_A_Data-Driven_Approach_for_Early_Diagnosis_and_Prevention) (November 2025; listed DOI [10.5281/zenodo.17632137](https://doi.org/10.5281/zenodo.17632137)). DOI metadata was visible on the listing; the Zenodo record could not be independently opened during preparation. No peer-review or journal acceptance claim is made.
- This repository is a **new, AI-assisted research companion/reimplementation**, not a recovered copy of the original experimental source. Exact historical splits, checkpoints, code and economic assumptions were not supplied.
- **Offline execution:** all provided data processing, statistical analysis, training, evaluation, explainability and business scenario calculations are designed to run on a local computer without API calls, cloud services or internet access after dependencies and the dataset have been obtained. Offline synthetic baseline and business smoke checks were executed; the PyTorch and SHAP paths still require installation and execution verification. This describes the companion workflow, not an unsupported assertion about the historical paper experiments.
- Research only: not a diagnostic device, treatment tool, validated screening recommendation, or economic forecast. The model targets existing binary disease labels from retrospective recordings; it does not predict future incidence or establish causality.

## Why this work matters

Clinical datasets can be small and heterogeneous. Contrastive pretraining offers a way of learning representations from feature perturbations before labels are used. Explainability allows the resulting model's behavior to be examined at the feature level. Business intelligence scenarios translate model scores into explicit assumptions about screening volume, costs and potential detection benefit, rather than treating accuracy alone as evidence of deployment value. The contribution is the combination of these dimensions within one research workflow.

## Architecture

The manuscript describes two somewhat different versions. Section 3.5 specifies a dense five-layer encoder. The abstract/conclusion describe SE-ResNet and multihead attention without sufficient exact dimensions to reconstruct that variant. Both are available:

- **dense** (default): 11 → 256 → 128 → 128 → 64 → 64; projection 64 → 64 → 64; fine-tuning 64 → 32 → 2. Batch normalization, ReLU and dropout follow Section 3.5 where explicit. The fifth latent layer is implemented linearly (a documented assumption).
- **enhanced** (extension, not an exact historical architecture): same dense encoder plus a residual 128-channel feature gate (128 → 16 → 128 sigmoid); 64 latent units reshaped as eight 8-dimensional tokens, two-head self-attention and residual LayerNorm; same classifier head.
- SimCLR uses two independently perturbed train-only views, a symmetric NT-Xent contrastive objective, and discards the projection head for supervised fine-tuning.
- Focal Loss and weighted sampling reflect Table 5; optional CE and optional mixed-feature SMOTE-style resampling support controlled comparisons. Section 3.5 also mentions cross-entropy; don't claim the implemented default resolves the original ambiguity.

```mermaid
flowchart TD
    A[Local CSV: 11 predictors + binary target] --> B[Validate and deduplicate]
    B --> C[Stratified train / validation / test]
    C --> D[Fit scaling on train only]
    D --> E[Two independent augmented training views]
    E --> F[Shared 11-256-128-128-64-64 encoder]
    F --> G[64-64-64 projection head]
    G --> H[Symmetric NT-Xent loss]
    F --> I[Transfer pretrained encoder]
    I --> J[Optional residual latent attention]
    J --> K[64-32-2 classifier]
    K --> L[Validation-only early stop and threshold]
    L --> M[Held-out evaluation]
    M --> N[SHAP explanations]
    M --> O[Illustrative business scenarios]
```

## Dataset and training cohort

Primary source exactly as listed in the supplied manuscript: [Kaggle Heart Disease Dataset (mexwell)](https://www.kaggle.com/datasets/mexwell/heart-disease-dataset/data). The manuscript describes 1,190 rows, 11 predictors and one binary target, assembled from the Cleveland, Hungarian, Switzerland, Long Beach VA and Statlog datasets. Parent references: [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), [UCI Statlog Heart](https://archive.ics.uci.edu/dataset/145/statlog+heart). The parent UCI schema is not identical to the combined Kaggle schema; do not silently interchange them. The Kaggle page resolved but its data preview was unavailable during preparation. Confirm actual file name, coding, license, duplicate count and class distribution locally before running.

| Column | Meaning (manuscript Table 1) | Type / encoding |
|---|---|---|
| age | Age in years | numeric |
| sex | Recorded sex | 0 female, 1 male |
| chest_pain_type | Chest pain presentation | 1 typical, 2 atypical, 3 non-anginal, 4 asymptomatic |
| resting_bp_s | Resting blood pressure (mmHg) | numeric |
| cholesterol | Serum cholesterol (mg/dL) | numeric |
| fasting_blood_sugar | Fasting blood sugar >120 mg/dL | 0/1 |
| resting_ecg | Resting ECG category | 0 normal, 1 ST-T abnormality, 2 LV hypertrophy |
| max_heart_rate | Maximum exercise heart rate | numeric |
| exercise_angina | Exercise-induced angina | 0/1 |
| oldpeak | Exercise-induced ST depression | numeric |
| st_slope | Peak exercise ST slope | 1 up, 2 flat, 3 down |
| target | Existing heart disease label | 0 absent, 1 present |

The manuscript reports 52.9% positive, 47.1% negative (approximately 630 and 560 of 1,190; approximate counts, not checked against raw data). The companion accepts the numeric dictionary above, normalizes spaces/case in headers and rejects incompatible values rather than silently guessing. Resolve any source code such as ST slope 0 using the actual data dictionary, with a documented mapping; never silently recode it. No direct patient identifiers are needed. Data may contain repeated records across source cohorts. Exact predictor duplicates are removed before splitting; contradictory labels raise an error. This can change row counts. Patient/site identifiers were not supplied, so patient/site independence remains unverified.

### Leakage-safe split

The original paper does not specify the exact train/validation/test proportions, random seed or folds. Companion defaults are stratified 70/15/15 and seed 42 (if all 1,190 unique rows were retained, nominally 833/178/179 with rounding). All scalers are fit only on training, SSL only sees training features, resampling only sees training labels, validation is used for early stopping and F1 threshold selection, and the untouched test set is scored once. All actual split counts and SHA-256 of the local CSV are written to the manifest. Continuous attributes alone are standardized; categorical integer codes remain legal. Missing values are rejected, and nonnegative zero measurements/outliers are retained pending provenance review. A zero may be an undocumented missingness marker. No target-derived feature or test information enters training.

## Training configuration

| Setting | Pretraining (Table 4) | Fine-tuning (Table 5) |
|---|---|---|
| Max epochs | 180 | 250 |
| Batch size | 128 | 64 |
| Optimizer | AdamW | AdamW |
| Initial LR | 0.003 | 0.001 |
| Weight decay | 0.0001 | 0.0001 |
| Scheduler | CosineAnnealingWarmRestarts T0=20, Tmult=2, min LR 1e-6 | OneCycleLR max LR .003, pct_start .3, cosine |
| Loss | symmetric NT-Xent, tau=.2 | Focal Loss alpha=.25 (positive class), gamma=2 |
| Augmentation | Gaussian noise .15; scaling ±15%; masking 10% | optional mixed-feature interpolation |
| Early stopping | not specified | validation CE patience 40 (metric assumption) |
| Clipping | not specified | gradient norm 1 |
| Imbalance | unlabeled contrastive views | weighted sampler; optional SMOTE-style switch |
| Dropout | .30/.30/.25 by section 3.5 | .30 classifier; .20 attention extension |

The paper also mentions polynomial scaling and shuffling but does not provide precise parameters. The companion implements Table 4's numeric settings on continuous coordinates only to avoid invalid categorical values and omits feature shuffling. The first encoder block is frozen with its batch-normalization statistics during SSL transfer; details of historical partial unfreezing were not specified. A tail batch is dropped in training to avoid singleton BatchNorm. Short smoke runs use constant LR when OneCycle would be underspecified. Config JSON documents defaults; actual CLI options are authoritative.

The contrastive loss is the mean cross entropy over 2N normalized embeddings, excluding self similarity and using the corresponding opposite-view embedding as positive. Focal loss uses alpha_t (0.25 for positive, 0.75 for negative) times (1-p_t)^2 times cross entropy. Softmax is applied only to inference logits. Accuracy, positive-class precision, recall, F1, specificity, MCC, ROC-AUC, average precision, Brier score and 10-bin ECE are computed, with stratified bootstrap percentile intervals for selected metrics. Calibration metrics do not establish clinical reliability.

## Paper-reported results (not this repository's measurements)

| Model | Accuracy % | Precision % | Recall % | F1 % | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Ultra-Deep SimCLR | 94.97 | 94.79 | 95.79 | 95.29 | .9729 |
| Random Forest | 92.94 ± 1.69 | 92.10 | 92.60 | 92.35 | .955 |
| SVM RBF | 86.47 ± 1.83 | 85.90 | 86.20 | 86.00 | .910 |
| Logistic Regression | 82.52 ± 1.81 | 82.00 | 82.40 | 82.20 | .880 |

Manuscript §4.1/Table 6 also reports MCC .8990 and peak validation performance at epoch 146. No original experiment logs or fold details were supplied; the paper's reported values must remain separate from actual local results. Accuracy gain over its RF baseline is 2.03 percentage points (reported comparison, not new validation). Cross-paper comparisons in Table 7 are not equivalent independent benchmarks.

## Offline setup and execution

Python 3.10–3.12 recommended. Prepare dependencies on an authorized connected machine once, then copy wheelhouse and lawful local CSV to offline computer. Match wheel platform, Python version and CPU/GPU architecture. For CPU PyTorch select the suitable official wheel from https://pytorch.org/get-started/locally/ before going offline; GPU installations require matching drivers.

```bash
# Connected preparation machine (one time)
python -m pip download -r requirements-deep.txt -d wheelhouse
# Offline research computer
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows alternative: .venv\Scripts\activate
python -m pip install --no-index --find-links=wheelhouse -r requirements-deep.txt
python -m unittest discover -s tests -v
# Purely synthetic baseline demo (no real data)
python -m heartssl.run --synthetic --model baselines --output runs/synthetic-baselines --bootstrap 20
# Small deep software smoke test (not a paper experiment)
python -m heartssl.run --synthetic --model both --pre-epochs 1 --fin-epochs 1 --output runs/synthetic-deep --bootstrap 10
# Actual research data (obtain separately from Kaggle, use correct file)
python -m heartssl.run --csv data/heart.csv --model dense --shap --output runs/local-dense
python -m heartssl.run --csv data/heart.csv --model enhanced --shap --output runs/local-enhanced
# Optional controlled ablations
python -m heartssl.run --csv data/heart.csv --model dense --no-ssl --output runs/no-ssl
python -m heartssl.run --csv data/heart.csv --model dense --loss ce --output runs/ce
python -m heartssl.run --csv data/heart.csv --model dense --smote --no-weighted-sampler --output runs/smote
# Offline retrospective score export from trusted completed deep run
python -m heartssl.infer --run runs/local-dense --variant dense --csv data/heart.csv --output runs/scores.csv
```

For baseline-only offline installation use requirements.txt rather than requirements-deep.txt. No runtime fetches are implemented; source citations are ordinary documentation links. Output directories must be new to prevent overwriting. Do not commit datasets, model weights, run files or credentials. Treat model checkpoints as trusted local artifacts only; inference uses weights-only PyTorch loading. GPU runs are requested explicitly using --device cuda. CPU is default.

## XAI and business analytics

Kernel SHAP estimates contributions to the positive-class probability using a small train-only background and test explanations; global mean absolute SHAP and per-row signed effects are exported. Local additivity residuals are saved for checking. These attribution patterns are not causal effects or evidence of medical correctness. The manuscript Table 8 reports ST slope (.176952), chest pain type (.077679), cholesterol (.069648), sex (.063778), oldpeak (.053858), exercise angina (.050739), fasting sugar (.029463), age (.026478), max HR (.024660), resting ECG (.020913) and resting BP (.020210). Other manuscript passages emphasize exercise angina among the top three; the table ranking is the reference.

The paper Figure 3 describes rule-based scoring but does not supply reproducible scoring rules. Risk bands in the companion instead use illustrative model score cutoffs of 0.25, 0.50 and 0.75. Universal versus targeted screening is an economic simulation using actual held-out labels, a validation-locked threshold and explicitly assumed screening cost ($100/person), expected detection sensitivity (.90), $500 illustrative benefit per detected case and $50 follow-up cost per expected detection. Net benefit = gross benefit − costs; ROI = 100 × net benefit / costs, undefined if costs are zero. Sensitivity varies costs and assumed case benefits. The market example uses hypothetical population × eligible fraction × uptake × annual price. It is not a forecast or reimbursement evidence. No policy recommendation or clinical benefit is established.

The manuscript reports $21.42M universal versus $19.33M targeted net benefit, ROI 3600% and 4057%, and hypothetical US/global market estimates $38.7B/$225B (§4.4). The precise spreadsheet and assumptions are unavailable, so the companion does not reproduce or independently verify those amounts; see the detailed evidence map.

## Output and reproducibility

| Artifact | Purpose |
|---|---|
| manifest.json, preprocessing.json | Provenance, actual cohorts, train-only scaler |
| train_statistics.csv, train_subgroups.csv | EDA and Welch t/Pearson chi-square, Bonferroni-corrected; interpret sparse cells cautiously |
| metrics.csv, *_ci.json, roc_pr.png | Test scores and confidence intervals |
| *_config.json, *_history.json, *_training.png, *_weights.pt | Deep model settings, convergence and local weights |
| risk_bands.csv, screening_scenario.csv, economic_sensitivity.csv, market_scenario.json, business_dashboard.png | Clearly labeled hypothetical policy analysis |
| shap_global.csv, shap_local.csv, shap_explanations.png | Optional SHAP output (local sensitive analysis; do not publish row-level records) |
| complete.json | Successful completion marker |

## Verification and limitations

Re-verified on 16 Dec 2026 (Python 3.11.9, torch 2.15.0+cpu, shap 0.51.0, scikit-learn 1.9.1, CPU only): 12 tests run, 12 passed, 0 skipped, 88% branch coverage; synthetic baseline and dense+enhanced+SHAP smoke runs completed with finite losses, SHAP additivity error below 1e-8 and valid inference scores. Full commands, versions and gaps are in [docs/VERIFICATION.md](docs/VERIFICATION.md). No raw Kaggle data, real-data training, ablation, GPU run, external validation or clinical evaluation has been done, and no paper result is reproduced. Smoke metrics on synthetic data are execution evidence only.

Important limitations: small pooled retrospective cohort, possible duplicates/site overlap, categorical encoding uncertainty, historical split unknown, engineered perturbations, limited causal interpretability, lack of external/prospective validation, no medical device evaluation, no observed hospital-level cost data, possible demographic bias. A fair performance audit should evaluate subgroup sample size, discrimination and calibration with uncertainty, ideally site-wise and prospective external cohorts.

## Citations and responsible release

See [paper evidence map](docs/PAPER_EVIDENCE.md), [contributions](docs/CONTRIBUTIONS.md), and [citation metadata](CITATION.cff). Cite the preprint, dataset, SimCLR and SHAP when using this repository. Do not redistribute the paper, datasets or code under an unsupported license; the account owner and collaborators must authorize any public license. No affiliation or institutional endorsement is implied.
