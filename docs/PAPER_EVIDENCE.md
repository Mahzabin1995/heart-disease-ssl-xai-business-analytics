# Manuscript-to-implementation evidence map

Source: supplied 31-page PDF, HeartDiseaseSSLBusiness.pdf — sections and table identifiers are more durable than page numbers. No raw data or original code accompanies it. Public listing: https://www.researchgate.net/publication/397676950_Heart_Disease_Risk_Prediction_Using_Machine_Learning_and_Explainable_Ai_A_Data-Driven_Approach_for_Early_Diagnosis_and_Prevention ; DOI reported there https://doi.org/10.5281/zenodo.17632137 (Zenodo record access unsuccessful during preparation).

| Manuscript evidence | Implementation | Boundary |
|---|---|---|
| Abstract, §1: enhanced SSL, SE-ResNet, attention, focal | model.py, train.py | Enhanced variant is an explicit reconstruction; no complete original hyperparameters |
| §3.2/Table 1: 1190 cases, 11 inputs + target | data.py, README dataset dictionary | raw dataset not inspected |
| §3.3 Tables 2-3 | eda.py | train-only Welch tests, Pearson chi-square and multiplicity adjustment; paper tests may differ |
| §3.4 normalization, two views, manual SMOTE | data.py, model.py | continuous-only standardization and perturbation; optional categorical-safe interpolation |
| §3.5: dense encoder 11→256→128→128→64→64, projector 64→64→64, classifier 64→32→2 | model.py dense | explicit dense variant; fifth dimension assumption as documented |
| §3.6 Tables 4–5 | train.py, configs/paper-settings.json | reported default settings; exact seeds/folds/checkpoint/restarts unavailable |
| §3.7 & §4.1 Table 6 | metrics.py, baselines.py, plots.py | local results generated from local scores, never seeded with published results |
| §4.3 Table 8 | explain.py | Kernel SHAP choice is companion assumption; train background and held-out explanations |
| §4.4 Figure 7 | business.py | hypothetical assumptions explicit, not prior spreadsheet reproduction |
| §4.5 limitations | README | research-only and no guarantee of clinical utility |
| Declarations | CONTRIBUTIONS.md | exact paper attribution; no retroactive claim about companion authorship |

## Reported descriptive and inferential results (not independently recomputed)

Class distribution 52.9% disease vs 47.1% non-disease. Reported dataset percentages: male cases 61.5%, female cases 24.9%, age 60–69 prevalence 69.6%. These are sample associations, not population incidence.

### Table 2 reported categorical chi-square statistics
| Variable | Statistic | p |
|---|---:|---:|
| ST slope | 387.27 | 1.26e-83 |
| Chest pain type | 334.42 | 3.53e-72 |
| Exercise angina | 273.88 | 1.62e-61 |
| Sex | 113.83 | 1.42e-26 |
| Fasting blood sugar | 54.82 | 1.32e-13 |
| Resting ECG | 18.18 | 1.13e-4 |

### Table 3 reported continuous-feature tests
| Variable | Mean no disease | Mean disease | t | p |
|---|---:|---:|---:|---:|
| Age | 51.12 | 56.03 | -9.36 | 3.91e-20 |
| Resting BP | 129.79 | 134.26 | -4.22 | 2.67e-5 |
| Cholesterol | 231.66 | 191.37 | 6.98 | 5.04e-12 |
| Max HR | 150.89 | 129.78 | 15.64 | 2.69e-50 |
| Oldpeak | .46 | 1.33 | -14.97 | 1.51e-46 |

### Table 7 reported cross-study comparison
| Method | Accuracy % | AUC |
|---|---:|---:|
| This work | 94.97 | .9729 |
| EDA–SimCLR–SHAP | 90.76 | .936 |
| CNN-LSTM | 89.80 | .926 |
| LightGBM | 88.23 | .917 |
| XGBoost | 88.18 | .916 |
| SVM | 91.51 | .930 |
| RF | 94.00 | .950 |

These are manuscript-reported cross-paper numbers with heterogeneous protocols and source populations; not a head-to-head reproduction. Verify reference relevance and all bibliographic metadata before public use. Some related-work paragraphs mention suicide ideation or other disease tasks unrelated to this implementation; they should not be treated as direct heart-disease comparisons. The paper's AUC does not establish calibration. Report Brier/ECE separately.

### Paper business figures
Section 4.4 reported low to very high risk disease prevalence 28.3% to 90.4%, estimated net benefit $21.42M universal / $19.33M targeted, ROI 3600% / 4057%, US $38.7B and global $225B market scenarios. The paper's own §4.5 describes estimated costs rather than hospital data. Spreadsheet inputs, eligible population, price, uptake, causal benefit, and time horizon are not fully documented. These are attributed estimates, not observed savings or verified market sizes. For numerical replication, obtain the original formulas, parameters and provenance.

## Sources and citation links
1. Primary supplied manuscript, public listing and DOI above.
2. Exact primary dataset link in §3.2 and Availability of data and materials: https://www.kaggle.com/datasets/mexwell/heart-disease-dataset/data (page reachable, data preview unavailable; license/version not checked).
3. UCI Heart Disease: https://archive.ics.uci.edu/dataset/45/heart+disease (original parent database information, not the 1190-row merged dataset).
4. UCI Statlog (Heart): https://archive.ics.uci.edu/dataset/145/statlog+heart (parent source; check before use).
5. Chen et al. (2020), A Simple Framework for Contrastive Learning of Visual Representations, ICML, PMLR 119, 1597–1607: https://proceedings.mlr.press/v119/chen20j.html
6. Lundberg and Lee (2017), A Unified Approach to Interpreting Model Predictions: https://doi.org/10.48550/arXiv.1705.07874
7. Official PyTorch documentation for schedulers: https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingWarmRestarts.html and https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.OneCycleLR.html
8. SHAP KernelExplainer: https://shap.readthedocs.io/en/latest/generated/shap.KernelExplainer.html
9. Related EDA–SimCLR–SHAP preprint cited in manuscript: https://doi.org/10.21203/rs.3.rs-7890495/v1 (reported citation, not independently replicated).
10. WHO cardiovascular diseases facts: https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds) and Census Bureau population release referenced by manuscript: https://www.census.gov/newsroom/press-releases/2021/2021-population-estimates.html (context only, not validated economic assumptions).
