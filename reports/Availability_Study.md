# When two cardiac test results are missing, does routing outperform imputation?

Exploratory research draft · HeartGAPSO Ensembles v2

## Abstract

We compared fixed voting, learned voting and logistic regression using the same ten validation partitions of 242 Cleveland records. A secondary vote reached 83.28% mean accuracy compared with 83.07% for ordinary logistic regression and 83.48% for a tuned logistic model that switched predictors when tests were missing. We then withheld vessel count and thallium results at evaluation time. Relative to the same stacking procedure with imputation, routing to a model trained without these measurements increased mean sensitivity by 27.5 percentage points and decreased specificity by 13.4 points. The results support further evaluation of missing-test handling. They do not establish superior ensemble accuracy.

## Motivation and prior work

The [GAPSO-RF study](https://doi.org/10.1007/s11042-022-12425-x) motivates the forest component of the existing six-model vote. [Pattern submodels](https://pmc.ncbi.nlm.nih.gov/articles/PMC7868046/) and [models fitted on subsets of predictors](https://doi.org/10.1002/sim.8682) already address unavailable measurements. [Cross-validated convex weighting](https://tlverse.org/enar2021-workshop/sl3.html) is also established. Our proposed contribution is a paired evaluation that separates the effect of switching predictors from the effect of combining models, then compares artificial masking with historical site differences. This focused review does not establish priority.

## Study design

We used four processed files from Janosi et al., [UCI Heart Disease](https://doi.org/10.24432/C52P4X), CC BY 4.0. Positive labels represent grades 1–4. We kept the original 61 reserved Cleveland rows outside model training and scoring. Each of the other 242 records was scored once per repeat in two repeats of five stratified outer folds. The threshold was 0.5 throughout. We matched the earlier vote by row and fold and verified the reproduced ordinary logistic scores.

We chose vessel count (ca) and thallium test result (thal) after examining missingness and earlier transfer results. For each outer training set we trained four panels using all its rows, omitting neither field, ca, thal or both. Excluded measurements become constants for fitting and inference. Other missing values use training medians or categorical modes. The earlier preprocessing specification is in the project model card.

Within each panel we generated five-fold inner predictions for four L2 logistic regressions with C in {0.01, 0.1, 1, 10} and an RBF support vector machine with C=1. We applied a fixed sigmoid to the SVM margin. The resulting score is not a calibrated risk estimate. We fitted nonnegative weights summing to one by minimizing inner out-of-fold squared error. Individual weights may be zero. For a matched single-model comparator we selected the logistic C with the lowest inner squared error. We refitted the candidates on the outer training data. No outer labels entered weight estimation.

| Method | Decision rule |
|---|---|
| Logistic | Full-panel logistic regression with C=1 |
| TunedLR | Full-panel logistic regression with C chosen inside each fold |
| FullStack | Learned combination using all fields with imputation |
| RoutedLR | Selected logistic model for the available panel |
| RoutedStack | Learned combination for the available panel |
| HybridVote | Earlier six-model family vote |
| AdaptiveVote | With both fields observed, 75% RoutedStack and 25% HybridVote. Otherwise RoutedStack alone |
| SimpleVote | Secondary analysis substituting RoutedLR for RoutedStack in that rule |

The 75/25 blend is a design choice. SimpleVote was added after examining the first comparison. Baseline and site results were already known. All analyses are exploratory.

## Development performance

| Method | Mean accuracy | ROC-AUC | Brier score |
|---|---:|---:|---:|
| RoutedLR | 83.48% | 0.8945 | 0.1351 |
| SimpleVote | 83.28% | 0.8943 | 0.1336 |
| AdaptiveVote | 83.07% | 0.8967 | 0.1311 |
| Logistic | 83.07% | 0.8907 | 0.1330 |
| TunedLR | 83.07% | 0.8939 | 0.1358 |
| RoutedStack | 82.66% | 0.8955 | 0.1315 |
| FullStack | 82.24% | 0.8950 | 0.1323 |
| HybridVote | 81.21% | 0.8952 | 0.1329 |

SimpleVote corrected six Logistic errors and introduced five. Its pooled difference of +0.21 percentage points had a descriptive 95% bootstrap range of −1.45 to +1.86 points. Against RoutedLR, SimpleVote gained one decision and lost two. AdaptiveVote gained five and lost five against Logistic. We resampled 242 row IDs 5,000 times with both repeats together. These ranges condition on fitted predictions and omit refitting and model-selection variability. Ten folds do not constitute independent studies.

## Controlled masking

We hid measurements only in the outer validation inputs, retaining the same cases and fitted models. The stack comparison changes which panel is used. The corresponding logistic comparison tests how much routing helps without ensembling.

| Both measurements hidden | Accuracy | Sensitivity | Specificity | Brier |
|---|---:|---:|---:|---:|
| FullStack | 71.7% | 45.0% | 94.3% | 0.1953 |
| RoutedStack | 77.1% | 72.5% | 80.9% | 0.1606 |
| TunedLR | 71.5% | 44.6% | 94.3% | 0.1971 |
| RoutedLR | 76.9% | 72.1% | 80.9% | 0.1643 |

Routing recovered sensitivity at the cost of more false positives. Its effect on accuracy was similar for both model families. With only ca hidden, stack accuracy changed from 78.1% to 79.8%. With only thal hidden, it changed from 77.1% to 80.6%. Artificial masking cannot reproduce the reasons a measurement is absent at a particular site.

## Historical transfer

| Site | Both tests present | Logistic accuracy | RoutedLR accuracy | AdaptiveVote accuracy | AdaptiveVote sensitivity / specificity |
|---|---:|---:|---:|---:|---:|
| Hungarian | 1/294 | 82.7% | 83.0% | 84.0% | 76.4% / 88.3% |
| Swiss | 0/123 | 40.7% | 61.8% | 62.6% | 60.9% / 87.5% |
| VA | 1/200 | 52.5% | 68.5% | 66.5% | 66.4% / 66.7% |

Only two of 617 external records used the six-model branch. External performance therefore mainly describes reduced panels. At VA the adaptive method increased sensitivity relative to ordinary logistic regression from 41.6% to 66.4%, while specificity fell from 84.3% to 66.7%. Swiss ROC-AUC fell from 0.737 to 0.721 despite an accuracy increase. Only eight Swiss cases were negative. These cohorts have substantial differences in prevalence, coding and other missing features.

## Conclusion and confirmatory study

The main finding is that panel choice mattered more than averaging on the masked data. For confirmation, preregister the primary comparison of RoutedStack against RoutedLR on independently collected data, freeze the panels and cutoff, and specify the acceptable sensitivity-specificity trade-off before viewing results. Evaluate both complete and incomplete panels, include a matched imputation control, assess calibration and report paired uncertainty by site. A broader prior-art search, dataset governance review and independent validation remain necessary. These classifiers are unsuitable for clinical decisions.

