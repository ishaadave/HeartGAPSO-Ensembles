# Data card

Janosi, A., Steinbrunn, W., Pfisterer, M. and Detrano, R. [Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease). UCI Machine Learning Repository. DOI [10.24432/C52P4X](https://doi.org/10.24432/C52P4X). Shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No endorsement is implied.

Only the four processed data files and the [UCI field notes](heart+disease/heart-disease.names) are included in the release. The files have no header. The loader treats ? as missing and maps target 0 to 0 and grades 1–4 to 1. Derived files include fold assignments, binary labels, model predictions and summaries. Input hashes and missing fractions are in the [audit](research_results/four_models_v1/data_audit.json).

| Cohort | Rows | Positive | Role |
|---|---:|---:|---|
| Cleveland | 303 | 139 | 242 development, 61 excluded |
| Hungarian | 294 | 106 | Historical transfer |
| Swiss | 123 | 115 | Historical transfer |
| VA | 200 | 149 | Historical transfer |

Exact feature and binary-label matches with Cleveland are excluded from transfer scoring. No matches were found in these files. Within-site duplicates can remain. Patient independence cannot be verified from these fields.

## Prediction CSV

Use [the synthetic example](examples/demo.csv). Supply these headers in any order. The optional target is ignored. Missing values can be blanks or ?. Do not include identifiers.

| Column | UCI coding |
|---|---|
| age | Years |
| sex | 0 female, 1 male, as recorded |
| cp | Chest pain type, 1–4 |
| trestbps | Resting blood pressure, mm Hg |
| chol | Serum cholesterol, mg/dL |
| fbs | Fasting blood sugar above 120 mg/dL, 0 or 1 |
| restecg | Resting ECG category, 0–2 |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina, 0 or 1 |
| oldpeak | ST depression induced by exercise relative to rest |
| slope | Peak exercise ST segment slope, 1–3 |
| ca | Major vessels colored by fluoroscopy, 0–3 |
| thal | 3 normal, 6 fixed defect, 7 reversible defect |

The CLI checks categorical codes and finite numeric values. It does not verify units or physiological plausibility. Historical site files can contain nonstandard codes, missing measurements and zero placeholders. The benchmarks retain original coding and therefore do not model a harmonized clinical population.
