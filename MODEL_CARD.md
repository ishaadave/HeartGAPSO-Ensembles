# Model card · HeartGAPSO Ensembles

## Availability-aware models (v2)

The [v2 study](reports/Availability_Study.md) describes four feature panels, inner model selection, paired masking and cross-site limitations. The saved panels.pkl contains fitted transforms, logistic and SVM models, convex weights and the selected logistic index. AdaptiveVote uses the panel-specific stack and SimpleVote uses the selected logistic model. Each adds a 25% contribution from HybridVote only when both ca and thal are present. Missingness is defined by blanks or question marks. Neither model has established clinical validity. The strongest observed accuracy came from RoutedLR. The highest ROC-AUC came from AdaptiveVote. See [metrics](research_results/adaptive_v2/summary.csv).

## HybridVote v1

**Intended use** — Reproduce an exploratory binary classification benchmark on historical UCI records. No clinical or individual risk assessment use. A score of 0.8 does not establish an 80% probability of disease.

## Fitted components

| Component | Inputs and fitting | Contribution |
|---|---|---:|
| Random forest | 13 fields, randomized tuning | 1/12 |
| GAPSO-RF | Training-selected fields and forest parameters | 1/12 |
| Bagging | Randomized tuning of bagged trees | 1/12 |
| Gradient boosting | Randomized tuning of sequential trees | 1/12 |
| Logistic regression | 13 fields, L2 regularization, C=1 | 1/3 |
| RBF SVM | 13 fields, C=1, gamma=scale, five-fold sigmoid calibration | 1/3 |

The first four pipelines use training medians and min-max scaling. Logistic regression and the SVM use median imputation and standardization for age, resting BP, cholesterol, maximum heart rate, oldpeak and vessel count. Other fields use most-frequent imputation and one-hot encoding. Unseen categories generate zero indicators. Each SVM calibration split fits preprocessing separately.

The [baseline directory](research_results/four_models_v1/) holds four development pickles and JSON parameter records. The two new pipelines share [additional.pkl](research_results/voting_v1/additional.pkl). [ensemble.py](ensemble.py) implements the fixed weights. Model files trained on all development rows support inference and external testing only. The reported development estimates use held-out predictions.

## Output and risks

The [CLI](predict.py) emits one JSON object per example. The primary score averages class-1 scores before thresholding at 0.5. Training-selected baseline cutoffs never enter the vote. Class 1 corresponds to UCI grades 1–4. An optional threshold override changes only the demonstration.

HybridVote achieved 81.2% mean development accuracy and 75.6% sensitivity. External sensitivity fell to 40.0% in Switzerland. High missingness, shifts in prevalence, the small historical sample and unverified subgroup performance preclude deployment. The aggregate score has no independent calibration or prospective clinical validation. See [full results](reports/Paper_Draft.md).
