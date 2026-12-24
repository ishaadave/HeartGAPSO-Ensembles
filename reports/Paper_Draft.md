# Does family-weighted soft voting improve heart-disease classification across historical cohorts?

*Exploratory manuscript draft · UCI Heart Disease · development study*

## Abstract

We compared a soft vote over six classifiers with its individual components and a four-tree vote. Each family received one third of the total weight. On 242 Cleveland development records, repeated five-fold validation yielded 81.2% mean accuracy for hybrid voting, 78.7% for the local GAPSO-RF comparator and 83.1% for logistic regression. Hybrid voting had the highest observed mean ROC-AUC (0.895). Sensitivity fell from 75.6% in development to 40.0% in the Swiss cohort. These results motivate separate evaluation of ranking, classification and transfer.

## 1. Research question

El-Shafiey et al. [1] used a hybrid genetic algorithm and particle swarm optimization for random forest feature selection. Here we ask whether including models with different decision functions improves classification relative to that local implementation. A tree-only average tests whether any difference is explained by averaging the four existing models. A logistic comparator tests whether additional complexity is justified. We make no claim of inventing soft voting or the optimizer.

## 2. Data and methods

We used the four processed files of the UCI Heart Disease collection [2]. The endpoint was grade 0 versus grades 1–4. A stratified 20% partition of Cleveland with seed 42 excluded 61 of 303 records from fitting and scoring. The remaining 242 records included 111 positives. We used two repeats of five stratified folds with seed 42. This yielded 484 validation decisions per method on 242 distinct records.

The earlier benchmark ran a three-fold inner search using twelve randomized candidates per conventional tree model and a different GA-PSO search budget. We reused its outer probabilities after matching validation IDs. We trained logistic regression and a radial kernel SVM on the corresponding training partitions, with the transformations in the [model card](../MODEL_CARD.md). The SVM used five-fold sigmoid calibration within each training partition. All scores refer to the positive class.

For scores R (forest), G (GAPSO-RF), B (bagging), D (gradient boosting), L (logistic) and S (SVM), we defined the tree score T = (R + G + B + D) / 4 and the hybrid score H = (T + L + S) / 3. Grouping related trees gives equal weight to each family. We used a common threshold of 0.5 without selecting weights or thresholds from outer outcomes. Earlier baseline results were already known, so this comparison is exploratory.

We averaged metrics equally across folds. For paired accuracy differences we averaged correctness across repeats per record, then resampled the 242 records with replacement 5,000 times using seed 42. Percentiles 2.5 and 97.5 describe variation in these fixed predictions. These ranges omit refitting variability and dependence induced by overlapping training sets. We did not conduct a confirmatory hypothesis test.

## 3. Development results

![Accuracy and ranking by method](comparison.png)

| Method | Accuracy | Sensitivity | Specificity | AUC | Brier |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 83.1% | 77.9% | 87.4% | 0.891 | 0.1330 |
| Gradient boosting | 81.6% | 75.6% | 86.6% | 0.889 | 0.1408 |
| Hybrid vote | 81.2% | 75.6% | 85.8% | 0.895 | 0.1329 |
| RBF SVM | 81.2% | 77.5% | 84.3% | 0.882 | 0.1397 |
| Tree vote | 81.2% | 76.1% | 85.5% | 0.888 | 0.1388 |
| Random forest | 80.6% | 76.1% | 84.3% | 0.889 | 0.1388 |
| Bagging | 80.2% | 73.8% | 85.5% | 0.880 | 0.1420 |
| GAPSO-RF | 78.7% | 77.4% | 79.7% | 0.877 | 0.1454 |

Relative to GAPSO-RF, the hybrid made 12 additional correct decisions across 484 predictions. The paired difference was +2.48 percentage points (descriptive range 0.00 to +5.17). Specificity increased while sensitivity decreased. Against logistic regression the difference was −1.86 points (−4.13 to +0.21). Against the tree vote it was 0.00 points (−1.86 to +1.86). The hybrid improved observed ranking over the tree vote without increasing pooled accuracy. Equal-fold means differ slightly from pooled means.

## 4. Transfer across sites

We refitted all components on the Cleveland development partition. We screened for identical features and binary labels shared with Cleveland and found no exact matches. Site labels did not tune the vote.

| Cohort | n | Accuracy | Sensitivity | Specificity | AUC | Missed positives |
|---|---:|---:|---:|---:|---:|---:|
| Hungarian | 294 | 82.7% | 58.5% | 96.3% | 0.895 | 44/106 |
| Swiss | 123 | 43.1% | 40.0% | 87.5% | 0.759 | 69/115 |
| VA | 200 | 53.0% | 42.3% | 84.3% | 0.711 | 86/149 |

Swiss specificity reflects only eight negatives. The high Hungarian accuracy also hides 44 missed positives. See [every comparator by site](../research_results/voting_v1/external.csv).

## 5. Discussion and limitations

The strongest accuracy result came from a single linear classifier. The score ranking of the hybrid warrants further investigation, but small AUC differences may reflect sampling variation. The two new pipelines use different categorical preprocessing from the tree models, so the experiment cannot isolate the effect of algorithm family alone. Search budgets also differ. Missingness, historical collection practices, zero-coded measurements and severe prevalence shifts limit transfer. External labels were available in earlier work. These data cannot establish prospective performance, subgroup safety or individual calibration.

A follow-up should lock preprocessing, weights and endpoints before acquiring independent data. Compare matched encodings and equal budgets, assess calibration and subgroup uncertainty, and isolate the contribution of GAPSO by removing that component. A complete literature review and author review of provenance, ethics requirements and disclosure statements remain necessary before submission.

## Reproducibility and sources

[Run guide](../RUN_GUIDE.md) · [Matched predictions](../research_results/voting_v1/predictions.csv) · [Paired results](../research_results/voting_v1/paired_accuracy.csv) · [Baseline methods](Baseline.pdf)

1. El-Shafiey et al. (2022). [A hybrid GA and PSO optimized approach for heart-disease prediction based on random forest](https://doi.org/10.1007/s11042-022-12425-x).
2. Janosi, Steinbrunn, Pfisterer and Detrano. [Heart Disease](https://doi.org/10.24432/C52P4X). UCI Machine Learning Repository. CC BY 4.0.
