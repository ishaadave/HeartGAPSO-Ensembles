# A reproducible comparison of GA-PSO Random Forest, bagging and gradient boosting for heart-disease classification

Research manuscript draft for review. This is not a submission-ready paper or a claim of broad novelty.

## Abstract

This study extends an existing implementation inspired by El-Shafiey et al. (2022) by comparing four methods: tuned Random Forest, GA-PSO Random Forest, bagged decision trees and Gradient Boosting. The original 61-record Cleveland holdout is excluded. Evaluation uses 5-fold outer cross-validation repeated 2 times on the remaining 242 development records, with training-only hyperparameter search, fold-local preprocessing and a common training-selected threshold policy. Feature selection for GA-PSO is rerun within each outer training partition. In this run, GradientBoosting achieved the highest mean outer accuracy, 79.1%. Sensitivity, specificity, ROC-AUC, feature-selection stability and runtime are also evaluated. Locked development models are assessed on other documented UCI collection sites when external testing is enabled. Results are descriptive and subject to small sample size, unequal search budgets, historical-data limitations and substantial external missingness. No guaranteed improvement over the reference paper or clinical validity is claimed.

## 1. Introduction and motivation

The supplied reference paper uses hybrid GA-PSO feature selection with Random Forest for heart-disease classification. Its Cleveland results differ by protocol: 87.8% for 10-fold CV and 95.6% for 70/30 holdout validation averaged over five runs. This distinction motivates consistent evaluation rather than optimizing toward a single headline number. Our earlier implementation used one seed-42 80/20 split and a different selected subset. Those results cannot establish a direct reproduction of the paper.

An additional reproducibility discrepancy is present in dataset class counts. Figure 2 and the adjoining text of the reference report 165 disease-positive and 138 disease-negative Cleveland records. The local processed Cleveland data contain 139 positive and 164 negative records under the documented target-greater-than-zero mapping. A different dataset version or a reporting error is possible; the cause is unverified. Labels are not changed to force agreement with the publication.

## 2. Focused research questions

RQ1: Under common outer evaluation folds, how do tuned RF, GA-PSO RF, bagged trees and Gradient Boosting compare?

RQ2: How stable is GA-PSO feature selection across distinct training partitions?

RQ3: How does a common training-selected threshold policy affect sensitivity and specificity compared with the default 0.5 threshold?

RQ4: How do locked Cleveland development models transfer to the Hungarian, Swiss and VA collection sites?

These are gaps in the scope of the supplied paper's experiments. A systematic review is still required before claiming novelty relative to the wider literature.

Existing publications already study bagging and boosting for heart disease, including Improving the accuracy of prediction of heart disease risk based on ensemble classification techniques (2019), and A proposed technique for predicting heart disease using machine learning algorithms and an explainable AI method (2024). Mahajan et al. (2024) also compare multiple ensemble approaches across disease datasets. The focused RELATED_WORK.md check documents publisher links and the limits of abstract/excerpt access. No first-use or broad algorithmic-novelty claim is made.

## 3. Materials and methods

### Data and target

The local processed Cleveland file contains 303 records and 13 predictors. Target zero is mapped to absence and targets one through four to presence. Missing values represented by question marks are imputed using training medians and followed by Min-Max normalization, preserving the original code. The original seed-42 stratified 20% holdout remains excluded; development uses 242 records. Exact source hashes and row IDs are stored in manifest.json. No new patient data were collected.

### Models and training

Random Forest, bagged decision trees and Gradient Boosting are tuned with 12 randomized configurations using inner 3-fold ROC-AUC. GA-PSO reuses the original joint binary feature-mask and RF-parameter search with 30 fast evaluations, three high-fidelity candidate slots, and two stability finalists checked over two seeds. The original composite fitness is retained. GA-PSO budgets and objectives differ from the standard-model searches; comparisons are not equal-compute and cannot isolate the causal contribution of feature selection alone. All models remain within the fixed four-method main comparison.

### Nested evaluation and threshold policy

The same repeated stratified outer splits evaluate all methods. Preprocessing, model selection, statistical seeding and GA-PSO search exclude the current outer validation records. For each selected configuration, inner out-of-fold predictions determine a threshold maximizing balanced accuracy subject to an inner sensitivity target of 80%. This target is a study setting, not a clinical performance requirement. Inner threshold estimates reuse training-selected configurations and are therefore optimistic; the separate outer predictions provide the reported development evaluation. The fixed 0.5 threshold is scored on the same outer probabilities for an ablation.

### Metrics and analysis

Reported metrics include accuracy, balanced accuracy, sensitivity, specificity, precision, F1, probability ROC-AUC, Brier score, feature count and runtime. Mean and standard deviation summarize outer folds. Repeated folds overlap; standard deviations are not confidence intervals and no significance claims are made. One repeat's OOF predictions support interpretable confusion matrices and exploratory age/recorded-sex subgroup summaries. GA-PSO selected-feature frequencies describe stability rather than medical causality.

## 4. Results

| Model | Accuracy | Balanced accuracy | Sensitivity | Specificity | ROC-AUC | Mean features | Mean fit seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RandomForest | 77.5 +/- 7.1% | 77.6 +/- 6.9% | 79.2 +/- 10.1% | 75.9 +/- 12.4% | 0.889 | 13.0 | 29.7 |
| GAPSO_RF | 77.3 +/- 6.2% | 77.3 +/- 5.9% | 78.8 +/- 9.3% | 75.9 +/- 11.7% | 0.877 | 8.8 | 86.1 |
| Bagging | 74.8 +/- 7.7% | 75.0 +/- 7.4% | 78.8 +/- 10.0% | 71.3 +/- 13.3% | 0.880 | 13.0 | 20.1 |
| GradientBoosting | 79.1 +/- 6.3% | 79.2 +/- 6.2% | 80.6 +/- 11.0% | 77.8 +/- 12.1% | 0.889 | 13.0 | 11.8 |

Detailed threshold ablations are in threshold_ablation.csv. Descriptive paired differences against RF are in paired_differences.csv. Subgroup sample sizes and metrics are in subgroup_metrics.csv. The report figures use outer predictions rather than in-sample predictions. External transfer results, if requested, are in external_metrics.csv and project_Report.pdf; exact numbers should be transcribed from those tables without selecting only favorable sites.

## 5. Cross-site evaluation

Each model is refitted using only Cleveland development records and the same training-only selection procedure. Its fixed preprocessing and threshold are then used on the other documented collection sites. Feature-plus-label records exactly matching Cleveland are excluded from external scoring. This check does not establish patient-level independence where identifiers are absent. External cohort missingness and prevalence differ sharply; notably the Swiss cohort contains only eight negative records before any exclusion. Missing features are imputed using Cleveland training statistics, and zero-coded measurements are not harmonized. These are historical transfer stress tests, not contemporary clinical validation.

| model | cohort | samples | accuracy | sensitivity | specificity | roc_auc |
| --- | --- | --- | --- | --- | --- | --- |
| RandomForest | Hungarian | 294 | 0.840 | 0.726 | 0.904 | 0.887 |
| RandomForest | Swiss | 123 | 0.650 | 0.643 | 0.750 | 0.779 |
| RandomForest | VA | 200 | 0.655 | 0.617 | 0.765 | 0.749 |
| GAPSO_RF | Hungarian | 294 | 0.670 | 0.094 | 0.995 | 0.845 |
| GAPSO_RF | Swiss | 123 | 0.463 | 0.435 | 0.875 | 0.763 |
| GAPSO_RF | VA | 200 | 0.340 | 0.141 | 0.922 | 0.654 |
| Bagging | Hungarian | 294 | 0.789 | 0.491 | 0.957 | 0.871 |
| Bagging | Swiss | 123 | 0.537 | 0.513 | 0.875 | 0.785 |
| Bagging | VA | 200 | 0.520 | 0.409 | 0.843 | 0.727 |
| GradientBoosting | Hungarian | 294 | 0.810 | 0.528 | 0.968 | 0.881 |
| GradientBoosting | Swiss | 123 | 0.496 | 0.470 | 0.875 | 0.751 |
| GradientBoosting | VA | 200 | 0.540 | 0.456 | 0.784 | 0.724 |

The current GA-PSO model detects only 9.4% of positive Hungarian records and 14.1% of positive VA records at its Cleveland-selected threshold. This is a substantial transfer failure under the current data representation and missing-value handling. It must be reported as a limitation, not hidden behind overall accuracy. No external-label tuning was performed.

## 6. Discussion and limitations

The principal contribution of this implementation is an auditable comparison and a separation of model-selection records from outer evaluation records. A lower nested estimate than an earlier holdout score is not evidence of a software failure. Gains in sensitivity can reduce specificity or accuracy, and added ensembles need not outperform RF. Dataset size, overlapping repeated folds, algorithm-specific search budgets, original numeric categorical encoding, missing-data handling and development choices limit inference. Brier scores do not establish calibrated probabilities. Exploratory subgroup metrics do not certify fairness. Full GA-only and PSO-only controls, equal-compute comparisons, a broader preregistered multi-seed study and verified contemporary external data remain future work.

## 7. Conclusion

The project provides a four-model evaluation using original HeartGAPSO code with explicit bagging and Gradient Boosting. Findings should be reported as observed development and historical transfer results, with all methods and sites retained. Broad novelty, statistical superiority and clinical readiness remain unestablished.

## References

1. El-Shafiey et al. A hybrid GA and PSO optimized approach for heart-disease prediction based on random forest. Multimedia Tools and Applications (2022). https://doi.org/10.1007/s11042-022-12425-x
2. Scikit-learn. Nested versus non-nested cross-validation. https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html
3. Scikit-learn. Tuning the decision threshold for class prediction. https://scikit-learn.org/stable/modules/classification_threshold.html
4. Local UCI heart-disease documentation: heart+disease/heart-disease.names, with cohort provenance and class coding.
5. A proposed technique for predicting heart disease using machine learning algorithms and an explainable AI method (2024). https://www.nature.com/articles/s41598-024-74656-2
6. Mahajan et al. A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets (2024). https://doi.org/10.1007/s12553-024-00835-w
7. Improving the accuracy of prediction of heart disease risk based on ensemble classification techniques (2019). https://www.sciencedirect.com/science/article/pii/S235291481830217X
