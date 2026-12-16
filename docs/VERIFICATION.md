# Verification before delivery

Executed locally: Python compileall of package and tests; synthetic baseline CLI including plots, statistics, validation thresholding, bootstrap and business sensitivity; unittest discovery (12 tests: 9 passed, 3 skipped). Optional deep-model tests and SHAP tests skipped because PyTorch/SHAP were absent. No real cardiovascular dataset was retrieved and no paper results were reproduced. Test coverage percentage was not measured.

To complete verification: install compatible offline wheels; rerun the test suite with no dependency-related skips; run the deep synthetic smoke; verify shapes, training history and finite probabilities, then run on the lawfully acquired local CSV. Record actual package versions, actual split and hash, all metrics, failures and limitations. Only reviewable aggregate results may be made public. Treat the two variants as separate experiments.

## Actual synthetic smoke output (not clinical data)

320 artificial rows, train/validation/test 224/48/48, seed 42. Fixed 0.5 threshold results below are evidence of code execution only.

| Model | Accuracy | F1 | AUC |
|---|---:|---:|---:|
| random_forest | 0.6250 | 0.6538 | 0.7009 |
| svm_rbf | 0.6667 | 0.7037 | 0.7374 |
| logistic_regression | 0.6042 | 0.6415 | 0.7757 |

## Re-verification, 16 Dec 2026 (independent execution after delivery)

Environment: Windows 11, Python 3.11.9, numpy 2.4.6, pandas 2.3.3, scipy 1.17.1, scikit-learn 1.9.1, matplotlib 3.11.2, torch 2.15.0+cpu, shap 0.51.0. CPU only; CUDA not exercised.

| Check | Result |
|---|---|
| `python -m compileall -q heartssl tests` | passed |
| `python -m unittest discover -s tests -v` | **12 run, 12 passed, 0 failed, 0 skipped** (deep and SHAP tests ran) |
| Branch coverage (`coverage run --branch`) | **88%** total (669 stmts, 57 missed); lowest: plots.py 62%, run.py 77% |
| `--synthetic --model baselines --bootstrap 10` | completed |
| `--synthetic --model both --pre-epochs 1 --fin-epochs 1 --shap --bootstrap 10` | completed; split 224/48/48 (positives 120/26/25) |
| Losses finite (dense, enhanced) | yes |
| SHAP local additivity, max abs error | 3.7e-9 |
| `heartssl.infer` on a 60-row synthetic CSV, both variants | 60 scores each, all within [0,1] |
| bandit | no findings |
| ruff (E9,F,B,S) | 3 x B905 (`zip()` without `strict=`), style only, left unchanged |

Smoke-run metrics (synthetic data, one epoch; evidence of execution only, not performance): dense validation-threshold AUC 0.800, enhanced 0.595, random forest 0.701, SVM 0.737, logistic regression 0.776 on 48 test rows.

Warnings seen, not errors: scikit-learn 1.9 deprecates `SVC(probability=True)` (removal in 1.11); SHAP emits matplotlib colormap deprecation notices.

Not done: no real Kaggle dataset obtained, so no real-data training, split counts, duplicate counts, or metrics; no ablations; no GPU run; no external validation; no manuscript result reproduced. Tests did not cover: plots.py rendering paths, `run.py` CLI flags `--no-ssl`, `--smote`, `--loss ce`, `--device cuda`.
