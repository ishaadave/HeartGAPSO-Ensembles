<div align="center">

# HeartGAPSO-Ensembles

### Availability-Aware Adaptive Ensemble Learning for Heart Disease Classification

An experimental machine learning framework combining Genetic Algorithms, Particle Swarm Optimization, heterogeneous ensemble learning, and adaptive classification under missing clinical measurements.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.0-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.3.2-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.3.2-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Ensemble-00897B?style=for-the-badge)
![Research](https://img.shields.io/badge/Research-Exploratory-7952B3?style=for-the-badge)

[Overview](#overview) •
[Architecture](#system-architecture) •
[Results](#experimental-results) •
[Installation](#installation) •
[Usage](#usage) •
[Research](#research-documentation)

</div>

---

## Overview

HeartGAPSO-Ensembles is a research-oriented machine learning project that investigates heart disease classification through evolutionary feature selection, heterogeneous ensemble learning, and adaptive model selection.

The project extends an existing GA-PSO Random Forest implementation by introducing additional classifiers, family-weighted soft voting, cross-validated ensemble weighting, and availability-aware prediction strategies.

A central research question is whether an ensemble can maintain classification performance when important clinical measurements are unavailable.

The framework evaluates predictive performance, sensitivity, specificity, ranking quality, feature-selection stability, and cross-site generalization using historical datasets from the UCI Heart Disease repository.

> **Research disclaimer:** This project is intended for academic, educational, and experimental purposes only. It has not undergone prospective clinical validation and must not be used for medical diagnosis or treatment decisions.

---

## Project Highlights

| Category | Details |
|---|---|
| Problem type | Binary classification |
| Domain | Healthcare and machine learning |
| Dataset | UCI Heart Disease |
| Clinical input features | 13 |
| Historical datasets | 4 |
| Total source records | 920 |
| Development records | 242 |
| Reserved Cleveland records | 61 |
| External evaluation records | 617 |
| Base classifiers in original voting ensemble | 6 |
| Optimization techniques | Genetic Algorithm and Particle Swarm Optimization |
| Ensemble strategies | Soft voting, convex stacking and adaptive routing |
| Evaluation strategy | Repeated stratified cross-validation |
| Best observed ensemble accuracy | **83.28%** |
| Best observed ensemble ROC-AUC | **0.8967** |
| Best observed overall accuracy | **83.48%** |
| Automated tests | 8 |

The reported accuracy and ROC-AUC values are mean development-validation results. Different models achieved the highest accuracy and ROC-AUC.

---

## Table of Contents

- [Research Motivation](#research-motivation)
- [Key Contributions](#key-contributions)
- [System Architecture](#system-architecture)
- [Machine Learning Models](#machine-learning-models)
- [Proposed Methodology](#proposed-methodology)
- [Dataset Description](#dataset-description)
- [Data Preprocessing](#data-preprocessing)
- [Experimental Protocol](#experimental-protocol)
- [Experimental Results](#experimental-results)
- [Missing Measurement Analysis](#missing-measurement-analysis)
- [Cross-Site Validation](#cross-site-validation)
- [Evaluation Metrics](#evaluation-metrics)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Testing and Verification](#testing-and-verification)
- [Research Documentation](#research-documentation)
- [Limitations](#limitations)
- [Future Scope](#future-scope)
- [References](#references)
- [Author](#author)

---

## Research Motivation

Heart disease classification presents several challenges for conventional machine learning systems.

- Limited availability of high-quality labeled datasets.
- Redundant or weakly informative clinical features.
- Missing clinical measurements across healthcare institutions.
- Differences in disease prevalence across populations.
- Overfitting on small medical datasets.
- Variations in measurement availability and recording practices.
- Trade-offs between sensitivity and specificity.

Although evolutionary optimization can improve feature selection, a single optimized classifier may struggle to generalize across different data distributions.

This project investigates whether combining complementary model families and adapting the prediction strategy to available measurements can improve robustness.

### Research Questions

1. Can heterogeneous ensemble learning improve classification performance over GA-PSO Random Forest?
2. Does combining linear, tree-based, and kernel-based classifiers improve predictive discrimination?
3. Can availability-aware model selection reduce performance degradation caused by missing clinical measurements?
4. How well do models trained on Cleveland data generalize to other historical populations?
5. Does the additional complexity of ensemble learning provide measurable benefits over logistic regression?
6. How do changes in classification accuracy affect sensitivity and specificity?

---

## Key Contributions

### 1. Hybrid Evolutionary Feature Optimization

The framework incorporates an existing hybrid GA-PSO optimization approach for Random Forest classification.

The optimization process includes:

- Feature subset selection.
- Genetic crossover and mutation.
- Particle swarm-based candidate refinement.
- Random Forest hyperparameter optimization.
- Fitness-based candidate evaluation.
- Feature-selection stability analysis.

### 2. Heterogeneous Ensemble Learning

Six classifiers with complementary learning characteristics contribute to the original voting ensemble.

- Random Forest
- GA-PSO Random Forest
- Bagging Classifier
- Gradient Boosting Classifier
- Logistic Regression
- Support Vector Machine

### 3. Family-Weighted Soft Voting

The ensemble assigns equal aggregate importance to three model families.

- Tree-based classifiers.
- Linear classifiers.
- Kernel-based classifiers.

This design limits the influence of multiple correlated tree-based models on the final prediction.

### 4. Availability-Aware Adaptive Classification

The adaptive framework selects an appropriate feature panel according to the availability of two clinical measurements:

- `ca` — Number of major vessels colored by fluoroscopy.
- `thal` — Thallium stress-test result.

Separate models are trained for different measurement availability patterns.

### 5. Cross-Validated Ensemble Weight Learning

The adaptive stacking framework learns model combination weights using inner cross-validation predictions.

Weights are constrained to remain nonnegative and sum to one.

### 6. Multi-Cohort Evaluation

The framework evaluates model transfer across four historical UCI Heart Disease datasets.

- Cleveland
- Hungarian
- Switzerland
- Long Beach VA

### 7. Reproducible Experimental Framework

The repository includes:

- Saved trained models.
- Experiment configurations.
- Fold-level performance metrics.
- Out-of-fold predictions.
- Feature-selection records.
- Model verification scripts.
- Automated unit tests.
- Research documentation.
- Reproducible dependency specifications.

---

## System Architecture

### Overall Machine Learning Pipeline

```mermaid
flowchart TD
    A[UCI Heart Disease Dataset] --> B[Data Loading and Validation]
    B --> C[Development and Reserved Split]

    C --> D[242 Development Records]
    C --> E[61 Reserved Records]

    D --> F[Repeated Stratified Cross-Validation]

    F --> G[Training-Fold Preprocessing]

    G --> H[Tree-Based Models]
    G --> I[Logistic Regression]
    G --> J[Kernel-Based SVM]

    H --> K[Random Forest]
    H --> L[GA-PSO Random Forest]
    H --> M[Bagging]
    H --> N[Gradient Boosting]

    K --> O[Tree Family Vote]
    L --> O
    M --> O
    N --> O

    O --> P[Family-Weighted Soft Voting]
    I --> P
    J --> P

    P --> Q[Original Hybrid Ensemble]

    D --> R[Availability-Aware Feature Panels]
    R --> S[Cross-Validated Weight Learning]

    Q --> T[Adaptive Ensemble]
    S --> T

    T --> U[Classification Score]
    U --> V[Performance Evaluation]
    V --> W[Cross-Site Validation]

    style A fill:#1565C0,color:#fff
    style E fill:#616161,color:#fff
    style Q fill:#00897B,color:#fff
    style T fill:#6A1B9A,color:#fff
    style W fill:#2E7D32,color:#fff
```

### Availability-Aware Routing Architecture

```mermaid
flowchart TD
    A[Input Record] --> B{Are ca and thal available?}

    B -->|Both available| C[Full Feature Panel]
    B -->|ca missing| D[Panel Without ca]
    B -->|thal missing| E[Panel Without thal]
    B -->|Both missing| F[Reduced Feature Panel]

    C --> G[Full-Panel Stack]
    C --> H[Original Hybrid Vote]

    G --> I[75 Percent Stack Contribution]
    H --> J[25 Percent Hybrid Contribution]

    I --> K[Adaptive Vote]
    J --> K

    D --> L[Reduced-Panel Stack]
    E --> L
    F --> L

    K --> M[Final Classification Score]
    L --> M

    M --> N{Score at least 0.5}

    N -->|Yes| O[Predicted Class 1]
    N -->|No| P[Predicted Class 0]

    style A fill:#1565C0,color:#fff
    style K fill:#6A1B9A,color:#fff
    style L fill:#00897B,color:#fff
    style O fill:#C62828,color:#fff
    style P fill:#2E7D32,color:#fff
```

---

## Machine Learning Models

| Model | Learning Approach | Purpose |
|---|---|---|
| Random Forest | Tree-based ensemble | Baseline nonlinear classification |
| GA-PSO Random Forest | Evolutionary optimization | Feature selection and parameter optimization |
| Bagging | Bootstrap aggregation | Variance reduction |
| Gradient Boosting | Sequential ensemble | Iterative error correction |
| Logistic Regression | Linear classification | Interpretable statistical baseline |
| RBF SVM | Kernel-based classification | Nonlinear decision boundaries |
| TreeVote | Soft voting | Aggregation of tree-based models |
| HybridVote | Family-weighted voting | Combination of heterogeneous classifiers |
| FullStack | Convex stacking | Learned full-panel ensemble |
| RoutedLR | Adaptive logistic regression | Availability-aware linear baseline |
| RoutedStack | Adaptive stacking | Measurement-specific ensemble selection |
| AdaptiveVote | Adaptive hybrid ensemble | Combination of panel-specific and original ensemble scores |
| SimpleVote | Adaptive weighted voting | Combination of routed logistic regression and original ensemble scores |

---

## Proposed Methodology

### Stage 1 — GA-PSO Random Forest Optimization

The existing GA-PSO implementation combines two population-based optimization techniques.

#### Genetic Algorithm

The Genetic Algorithm explores candidate feature subsets and Random Forest configurations through:

- Population initialization.
- Fitness evaluation.
- Tournament selection.
- Crossover.
- Mutation.
- Elitism.

#### Particle Swarm Optimization

Particle Swarm Optimization refines candidate solutions using swarm-based search.

The hybrid process uses PSO to repair selected lower-performing candidates while GA continues population evolution.

```mermaid
flowchart LR
    A[Initialize Population] --> B[Evaluate Fitness]
    B --> C[Genetic Selection]
    C --> D[Crossover and Mutation]
    D --> E[PSO Candidate Refinement]
    E --> F[Updated Population]
    F --> G{Stopping Criteria}
    G -->|Continue| B
    G -->|Complete| H[Selected Features and RF Parameters]
    H --> I[Optimized Random Forest]
```

---

### Stage 2 — Family-Weighted Soft Voting

Let the positive-class scores generated by the four tree classifiers be:

- $P_{RF}$ — Random Forest
- $P_{GA-PSO}$ — GA-PSO Random Forest
- $P_{Bag}$ — Bagging
- $P_{GB}$ — Gradient Boosting

The aggregated tree-family score is calculated as:

$$
P_{Tree} =
\frac{P_{RF}+P_{GA-PSO}+P_{Bag}+P_{GB}}{4}
$$

The original hybrid ensemble combines the tree-family score with Logistic Regression and calibrated SVM scores.

$$
P_{Hybrid} =
\frac{P_{Tree}+P_{LR}+P_{SVM}}{3}
$$

#### Individual Model Contributions

| Classifier | Weight | Contribution |
|---|---:|---:|
| Random Forest | 1/12 | 8.33% |
| GA-PSO Random Forest | 1/12 | 8.33% |
| Bagging | 1/12 | 8.33% |
| Gradient Boosting | 1/12 | 8.33% |
| Logistic Regression | 1/3 | 33.33% |
| Calibrated RBF SVM | 1/3 | 33.33% |

The three model families receive equal aggregate weights.

---

### Stage 3 — Availability-Aware Feature Panels

Four feature panels are constructed according to the availability of `ca` and `thal`.

| Panel | Available Measurements | Active Features |
|---|---|---:|
| Full Panel | Both available | 13 |
| Panel A | `ca` unavailable | 12 |
| Panel B | `thal` unavailable | 12 |
| Panel C | Both unavailable | 11 |

Each panel is trained independently using the training partition.

Excluded measurements are replaced with constants during both fitting and inference, preventing them from contributing predictive information.

The appropriate panel is selected during inference according to observed measurement availability.

---

### Stage 4 — Cross-Validated Convex Stacking

Each feature panel contains five candidate learners.

| Candidate | Configuration |
|---|---|
| Logistic Regression 1 | C = 0.01 |
| Logistic Regression 2 | C = 0.1 |
| Logistic Regression 3 | C = 1.0 |
| Logistic Regression 4 | C = 10.0 |
| RBF SVM | C = 1.0 |

The SVM decision margin is transformed through a fixed sigmoid function for the adaptive stacking experiment.

Inner five-fold cross-validation generates out-of-fold scores for weight estimation.

The stacking objective minimizes the mean squared prediction error.

$$
\min_{w}
\frac{1}{n}
\sum_{i=1}^{n}
\left(
y_i-\sum_{j=1}^{m}w_jp_{ij}
\right)^2
$$

Subject to:

$$
w_j \geq 0
$$

$$
\sum_{j=1}^{m}w_j=1
$$

Where:

- $n$ represents the number of training observations.
- $m$ represents the number of candidate learners.
- $w_j$ represents the weight assigned to model $j$.
- $p_{ij}$ represents the score generated by model $j$ for observation $i$.
- $y_i$ represents the actual binary target.

The optimization is implemented using Sequential Least Squares Programming (SLSQP).

---

### Stage 5 — Adaptive Ensemble Prediction

Two adaptive voting approaches are evaluated.

#### AdaptiveVote

When both selected clinical measurements are available:

$$
P_{Adaptive}=0.75P_{RoutedStack}+0.25P_{Hybrid}
$$

When either measurement is unavailable:

$$
P_{Adaptive}=P_{RoutedStack}
$$

#### SimpleVote

When both selected clinical measurements are available:

$$
P_{Simple}=0.75P_{RoutedLR}+0.25P_{Hybrid}
$$

When either measurement is unavailable:

$$
P_{Simple}=P_{RoutedLR}
$$

The 75/25 weighting represents an experimental design choice.

SimpleVote was introduced during exploratory analysis after reviewing the initial adaptive comparison.

### Final Classification

A common classification threshold of 0.5 is used for the principal model comparisons.

$$
\hat{y}=
\begin{cases}
1 & \text{if } P \geq 0.5 \\
0 & \text{if } P < 0.5
\end{cases}
$$

---

## Dataset Description

This project uses the publicly available **UCI Heart Disease Dataset**.

- **Repository:** UCI Machine Learning Repository
- **Dataset:** [Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **DOI:** [10.24432/C52P4X](https://doi.org/10.24432/C52P4X)
- **Dataset License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

### Dataset Distribution

| Dataset | Records | Positive | Negative | Purpose |
|---|---:|---:|---:|---|
| Cleveland | 303 | 139 | 164 | Model development and reserved partition |
| Hungarian | 294 | 106 | 188 | External evaluation |
| Switzerland | 123 | 115 | 8 | External evaluation |
| Long Beach VA | 200 | 149 | 51 | External evaluation |
| **Total** | **920** | **509** | **411** | |

The datasets are evaluated separately.

The Cleveland dataset supplies the development records. The remaining three datasets are used to investigate historical cross-site performance.

### Feature Description

| No. | Feature | Description |
|---:|---|---|
| 1 | `age` | Age in years |
| 2 | `sex` | Sex as recorded in the dataset |
| 3 | `cp` | Chest pain type |
| 4 | `trestbps` | Resting blood pressure |
| 5 | `chol` | Serum cholesterol |
| 6 | `fbs` | Fasting blood sugar indicator |
| 7 | `restecg` | Resting electrocardiographic results |
| 8 | `thalach` | Maximum heart rate achieved |
| 9 | `exang` | Exercise-induced angina |
| 10 | `oldpeak` | ST depression induced by exercise |
| 11 | `slope` | Slope of peak exercise ST segment |
| 12 | `ca` | Number of major vessels colored by fluoroscopy |
| 13 | `thal` | Thallium stress-test result |
| 14 | `target` | Original disease classification |

### Target Transformation

The original target is converted into a binary classification problem.

| Original Label | Binary Label | Interpretation |
|---|---:|---|
| 0 | 0 | Disease absent |
| 1, 2, 3, 4 | 1 | Disease present |

Additional details are available in the [Data Card](DATA.md).

---

## Data Preprocessing

The preprocessing pipeline includes:

- Dataset loading and validation.
- Missing-value identification.
- Binary target transformation.
- Numerical feature conversion.
- Training-fold imputation.
- Feature scaling.
- Categorical feature encoding.
- Feature subset optimization.
- Measurement availability detection.

### Model-Specific Preprocessing

| Model Family | Missing Value Handling | Transformation |
|---|---|---|
| Tree-based classifiers | Median imputation | Min-Max scaling |
| Logistic Regression | Median and most-frequent imputation | Standardization and one-hot encoding |
| RBF SVM | Median and most-frequent imputation | Standardization and one-hot encoding |
| Adaptive models | Panel-specific preprocessing | Availability-aware feature handling |

Preprocessing parameters are fitted within the corresponding training partitions to maintain separation between training and validation data.

---

## Experimental Protocol

### Development and Evaluation Strategy

The Cleveland dataset is divided into development and reserved partitions.

```mermaid
flowchart TD
    A[Cleveland Dataset: 303 Records] --> B[Development Set: 242 Records]
    A --> C[Reserved Set: 61 Records]

    B --> D[Repeated Stratified 5-Fold Validation]
    D --> E[2 Repeats]
    E --> F[10 Outer Validation Folds]

    F --> G[Training-Fold Model Selection]
    G --> H[Outer Validation Predictions]
    H --> I[484 Predictions Per Method]

    B --> J[Final Development Model Training]

    J --> K[Hungarian: 294 Records]
    J --> L[Swiss: 123 Records]
    J --> M[VA: 200 Records]

    style B fill:#1565C0,color:#fff
    style C fill:#616161,color:#fff
    style I fill:#00897B,color:#fff
```

### Experimental Configuration

| Parameter | Value |
|---|---|
| Development dataset | Cleveland |
| Total Cleveland records | 303 |
| Development records | 242 |
| Reserved records | 61 |
| Outer validation folds | 5 |
| Outer validation repeats | 2 |
| Total outer folds | 10 |
| Validation decisions per method | 484 |
| Tree-model inner folds | 3 |
| Adaptive weight-learning inner folds | 5 |
| Random seed | 42 |
| Primary classification threshold | 0.5 |
| Paired bootstrap iterations | 5,000 |
| External evaluation cohorts | 3 |

The 61 reserved records remain excluded from the reported model fitting and evaluation.

Each development record contributes one validation prediction per repeat.

The original four-model predictions are reused with matched outer validation partitions for the ensemble experiments.

---

## Experimental Results

### 1. Baseline and Ensemble Comparison

The following results represent mean outer-fold performance using a common classification threshold of 0.5.

| Model | Accuracy | Sensitivity | Specificity | ROC-AUC |
|---|---:|---:|---:|---:|
| GA-PSO Random Forest | 78.72% | 77.43% | 79.70% | 0.8771 |
| Bagging | 80.17% | 73.81% | 85.46% | 0.8803 |
| Random Forest | 80.59% | 76.09% | 84.32% | 0.8887 |
| TreeVote | 81.20% | 76.07% | 85.46% | 0.8882 |
| RBF SVM | 81.21% | 77.47% | 84.30% | 0.8819 |
| HybridVote | 81.21% | 75.63% | 85.84% | 0.8952 |
| Gradient Boosting | 81.63% | 75.65% | 86.64% | 0.8888 |
| FullStack | 82.24% | 76.54% | 87.01% | 0.8950 |
| RoutedStack | 82.66% | 77.45% | 87.01% | 0.8955 |
| Logistic Regression | 83.07% | 77.92% | 87.38% | 0.8907 |
| TunedLR | 83.07% | 77.89% | 87.39% | 0.8940 |
| **AdaptiveVote** | **83.07%** | **77.89%** | **87.38%** | **0.8967** |
| **SimpleVote** | **83.28%** | **78.34%** | **87.38%** | **0.8943** |
| **RoutedLR** | **83.48%** | **78.79%** | **87.39%** | **0.8945** |

### 2. Original Ensemble Performance Visualization

![Original Ensemble Model Comparison](reports/comparison.png)

*Figure 1. Mean development accuracy and ROC-AUC for the original voting experiment.*

### 3. Adaptive Model Comparison

| Model | Accuracy | ROC-AUC | Brier Score |
|---|---:|---:|---:|
| HybridVote | 81.21% | 0.8952 | 0.1329 |
| FullStack | 82.24% | 0.8950 | 0.1323 |
| RoutedStack | 82.66% | 0.8955 | 0.1315 |
| Logistic Regression | 83.07% | 0.8907 | 0.1330 |
| TunedLR | 83.07% | 0.8940 | 0.1358 |
| AdaptiveVote | 83.07% | **0.8967** | **0.1311** |
| SimpleVote | 83.28% | 0.8943 | 0.1336 |
| RoutedLR | **83.48%** | 0.8945 | 0.1351 |

Lower Brier scores indicate lower mean squared error for the predicted scores.

### 4. Accuracy Improvements

| Comparison | Accuracy Difference |
|---|---:|
| HybridVote vs GA-PSO RF | +2.49 percentage points |
| SimpleVote vs GA-PSO RF | +4.55 percentage points |
| SimpleVote vs HybridVote | +2.07 percentage points |
| SimpleVote vs Logistic Regression | +0.21 percentage points |
| RoutedLR vs Logistic Regression | +0.41 percentage points |

### Key Findings

- SimpleVote achieved the highest observed ensemble accuracy at **83.28%**.
- AdaptiveVote achieved the highest observed ROC-AUC at **0.8967**.
- AdaptiveVote achieved the lowest observed Brier score at **0.1311**.
- RoutedLR achieved the highest overall development accuracy at **83.48%**.
- The adaptive ensemble experiments improved observed performance relative to the original HybridVote.
- The small accuracy difference between SimpleVote and Logistic Regression requires further validation.

### Detailed Result Files

| Experiment | Results |
|---|---|
| Four-model baseline | [Baseline Results](research_results/four_models_v1/) |
| Original voting ensemble | [Voting Summary](research_results/voting_v1/summary.csv) |
| Adaptive ensemble | [Adaptive Summary](research_results/adaptive_v2/summary.csv) |
| Adaptive fold metrics | [Fold Results](research_results/adaptive_v2/folds.csv) |
| Learned ensemble weights | [Weight Records](research_results/adaptive_v2/weights.csv) |
| Paired comparison | [Paired Results](research_results/adaptive_v2/paired.csv) |
| External evaluation | [External Metrics](research_results/adaptive_v2/external.csv) |

---

## Missing Measurement Analysis

One of the central experiments investigates how model performance changes when important clinical measurements become unavailable.

Three controlled masking scenarios are evaluated:

1. Missing vessel count (`ca`).
2. Missing thallium measurement (`thal`).
3. Both measurements missing.

Measurements are masked in the outer validation inputs while retaining the same evaluation records.

### Scenario 1 — Accuracy Under Different Missing Measurements

| Missing Measurements | FullStack | RoutedStack |
|---|---:|---:|
| `ca` | 78.10% | **79.77%** |
| `thal` | 77.08% | **80.59%** |
| `ca` and `thal` | 71.70% | **77.08%** |

### Scenario 2 — Both Clinical Measurements Missing

| Model | Accuracy | Sensitivity | Specificity | Brier Score |
|---|---:|---:|---:|---:|
| FullStack | 71.70% | 45.02% | 94.26% | 0.1953 |
| TunedLR | 71.50% | 44.57% | 94.26% | 0.1971 |
| RoutedLR | 76.87% | 72.09% | 80.91% | 0.1643 |
| **RoutedStack** | **77.08%** | **72.53%** | **80.91%** | **0.1606** |

### Observed Effect of Adaptive Routing

When both measurements were unavailable, RoutedStack demonstrated the following changes relative to FullStack:

| Metric | Observed Change |
|---|---:|
| Accuracy | +5.38 percentage points |
| Sensitivity | +27.51 percentage points |
| Specificity | −13.35 percentage points |
| Brier score | −0.0347 |

The adaptive approach recovered a substantial proportion of positive cases that the full-panel model missed under simulated measurement loss.

This improvement was accompanied by an increase in false-positive classifications.

The corresponding logistic regression experiment showed similar benefits from adaptive routing, suggesting that feature availability management contributes substantially to the observed improvements.

[View detailed missing-measurement experiments](research_results/adaptive_v2/masked_folds.csv)

---

## Cross-Site Validation

Models fitted on the Cleveland development records are evaluated on three historical external datasets.

The external evaluation investigates how performance changes across populations with different feature availability, disease prevalence, and recording practices.

### External Accuracy Comparison

| Dataset | Records | Logistic Regression | Original HybridVote | AdaptiveVote | RoutedLR |
|---|---:|---:|---:|---:|---:|
| Hungarian | 294 | 82.65% | 82.65% | **84.01%** | 82.99% |
| Switzerland | 123 | 40.65% | 43.09% | **62.60%** | 61.79% |
| Long Beach VA | 200 | 52.50% | 53.00% | 66.50% | **68.50%** |

### AdaptiveVote External Performance

| Dataset | Accuracy | Sensitivity | Specificity | ROC-AUC |
|---|---:|---:|---:|---:|
| Hungarian | 84.01% | 76.42% | 88.30% | 0.8948 |
| Switzerland | 62.60% | 60.87% | 87.50% | 0.7207 |
| Long Beach VA | 66.50% | 66.44% | 66.67% | 0.7172 |

### External Performance Improvement

AdaptiveVote compared with the original HybridVote:

| Dataset | Accuracy Improvement |
|---|---:|
| Hungarian | +1.36 percentage points |
| Switzerland | +19.51 percentage points |
| Long Beach VA | +13.50 percentage points |

### Interpretation

The adaptive strategy produced higher observed accuracy than the original voting ensemble across all three external datasets.

However, only two of the 617 external records contained both `ca` and `thal` measurements.

Consequently, most external predictions relied on the reduced feature panels.

The external results provide evidence about the behavior of availability-aware classification under historical distribution shifts. Independent contemporary validation remains necessary.

[View complete external evaluation results](research_results/adaptive_v2/external.csv)

---

## Statistical Analysis

A paired comparison is performed using matched validation predictions from the evaluated methods.

The analysis uses:

- Identical development records.
- Matched outer validation folds.
- Two validation repeats.
- Record-level paired correctness differences.
- 5,000 bootstrap resamples.
- Fixed random seed.

### Paired Accuracy Comparison

| Comparison | Corrected Errors | Newly Introduced Errors | Pooled Accuracy Difference |
|---|---:|---:|---:|
| AdaptiveVote vs Logistic Regression | 5 | 5 | 0.00 pp |
| SimpleVote vs Logistic Regression | 6 | 5 | +0.21 pp |
| SimpleVote vs HybridVote | 14 | 4 | +2.07 pp |
| SimpleVote vs RoutedLR | 1 | 2 | −0.21 pp |

The descriptive 95% bootstrap range for SimpleVote relative to standard Logistic Regression extends from approximately **−1.45 to +1.86 percentage points**.

The observed improvement corresponds to one additional correct classification across 484 validation decisions.

These estimates are conditional on the fitted predictions and do not account for all model-refitting and selection uncertainty.

Statistical superiority over Logistic Regression remains unestablished.

[View paired statistical results](research_results/adaptive_v2/paired.csv)

---

## Evaluation Metrics

The framework evaluates multiple complementary metrics.

### Accuracy

Measures the proportion of correctly classified observations.

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
$$

### Precision

Measures the proportion of predicted positive cases that are actually positive.

$$
Precision=\frac{TP}{TP+FP}
$$

### Sensitivity / Recall

Measures the proportion of actual positive cases correctly identified.

$$
Sensitivity=\frac{TP}{TP+FN}
$$

### Specificity

Measures the proportion of actual negative cases correctly identified.

$$
Specificity=\frac{TN}{TN+FP}
$$

### F1-Score

Represents the harmonic mean of precision and recall.

$$
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
$$

### Balanced Accuracy

$$
BalancedAccuracy=\frac{Sensitivity+Specificity}{2}
$$

### ROC-AUC

Measures the ability of a model to rank positive observations above negative observations across classification thresholds.

### Brier Score

Measures the mean squared difference between predicted scores and actual binary outcomes.

$$
BrierScore=\frac{1}{N}\sum_{i=1}^{N}(p_i-y_i)^2
$$

---

## Project Structure

```text
HeartGAPSO-Ensembles/
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── heart+disease/
│   ├── processed.cleveland.data
│   ├── processed.hungarian.data
│   ├── processed.switzerland.data
│   ├── processed.va.data
│   └── heart-disease.names
│
├── src/
│   ├── __init__.py
│   ├── builder.py
│   ├── cross_validation.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── feature_selection.py
│   ├── fitness.py
│   ├── gapso_optimizer.py
│   ├── genetic_algorithm.py
│   ├── metrics_calculator.py
│   ├── model_definitions.py
│   ├── models.py
│   ├── particle_swarm.py
│   ├── preprocessing.py
│   ├── preprocessing_pipeline.py
│   ├── random_forest.py
│   └── statistical_analysis.py
│
├── research_results/
│   ├── four_models_v1/
│   │   ├── fold_00/ ... fold_09/
│   │   ├── manifest.json
│   │   ├── data_audit.json
│   │   ├── fold_metrics.csv
│   │   ├── outer_predictions.csv
│   │   ├── external_metrics.csv
│   │   └── *_development.pkl
│   │
│   ├── voting_v1/
│   │   ├── additional.pkl
│   │   ├── summary.csv
│   │   ├── predictions.csv
│   │   ├── fold_metrics.csv
│   │   └── external.csv
│   │
│   └── adaptive_v2/
│       ├── panels.pkl
│       ├── summary.csv
│       ├── predictions.csv
│       ├── folds.csv
│       ├── weights.csv
│       ├── paired.csv
│       ├── masked_folds.csv
│       └── external.csv
│
├── reports/
│   ├── Report.pdf
│   ├── Baseline.pdf
│   ├── Paper_Draft.md
│   ├── Baseline_Draft.md
│   ├── Availability_Study.md
│   ├── comparison.png
│   └── model_comparison.csv
│
├── examples/
│   └── demo.csv
│
├── tests/
│   ├── test_voting.py
│   └── test_adaptive.py
│
├── adaptive.py
├── ensemble.py
├── research_compare.py
├── compare_models.py
├── inference.py
├── predict.py
├── show_results.py
├── test_model.py
├── verify_research.py
├── build_report.py
├── build_research_report.py
│
├── README.md
├── MODEL_CARD.md
├── DATA.md
├── RUN_GUIDE.md
├── RELATED_WORK.md
├── CONTRIBUTING.md
├── SECURITY.md
├── NOTICE.md
├── source_provenance.csv
├── requirements.txt
├── requirements-research-lock.txt
├── requirements-optional.txt
├── .gitattributes
└── .gitignore
```

The directory tree highlights the principal source files, trained models, experiment artifacts and documentation.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computation |
| Pandas | Data processing and analysis |
| Scikit-learn | Machine learning and evaluation |
| SciPy | Mathematical optimization |
| Matplotlib | Performance visualization |
| ReportLab | PDF report generation |
| Unittest | Automated testing |
| GitHub Actions | Continuous integration |

### Research Environment

| Dependency | Version |
|---|---|
| Python | 3.13.2 |
| NumPy | 2.3.2 |
| Pandas | 2.3.2 |
| Scikit-learn | 1.9.0 |
| SciPy | 1.16.1 |
| Matplotlib | 3.10.5 |
| ReportLab | 4.4.9 |

The principal dependency versions are maintained in [requirements-research-lock.txt](requirements-research-lock.txt).

---

## Installation

### Prerequisites

- Python 3.13
- Git
- pip
- A Python virtual environment

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/HeartGAPSO-Ensembles.git
```

### 2. Navigate to the Project Directory

```bash
cd HeartGAPSO-Ensembles
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

#### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

#### Windows Command Prompt

```cmd
.venv\Scripts\activate.bat
```

#### Linux / macOS

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
python -m pip install -r requirements.txt
```

### 6. Verify Installation

```bash
python -m unittest discover -s tests -v
```

> **Security:** The repository includes serialized Python model files. Only load pickle files obtained from a trusted source. Review [SECURITY.md](SECURITY.md) before running model inference or verification.

---

## Usage

### 1. Display Original Ensemble Results

```bash
python show_results.py
```

This displays the stored development and external evaluation results for the original voting experiment.

### 2. Run a Demonstration Prediction

```bash
python predict.py
```

The default command uses the original HybridVote model and known Cleveland examples.

### 3. Run AdaptiveVote

```bash
python predict.py --method AdaptiveVote --input examples/demo.csv
```

### 4. Run SimpleVote

```bash
python predict.py --method SimpleVote --input examples/demo.csv
```

### 5. Run Availability-Aware Logistic Regression

```bash
python predict.py --method RoutedLR --input examples/demo.csv
```

### 6. Display Individual Component Scores

```bash
python predict.py --method AdaptiveVote --input examples/demo.csv --components
```

### 7. Customize the Demonstration Threshold

```bash
python predict.py --method AdaptiveVote --input examples/demo.csv --threshold 0.6
```

The threshold override applies to demonstration predictions. It does not modify the stored experimental results.

---

## Input Data Format

The prediction interface accepts a CSV file containing the 13 UCI feature columns.

### Example CSV

```csv
age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal
48,0,2,120,208,0,0,163,0,0.4,1,0,3
60,1,4,138,256,0,2,131,1,1.8,2,?,7
```

Missing measurements can be represented using `?` or empty CSV fields.

### Example Command

```bash
python predict.py --method AdaptiveVote --input examples/demo.csv
```

### Example Output

```json
{
  "row": 0,
  "score": 0.0277,
  "threshold": 0.5,
  "prediction": 0
}
```

The example score is rounded for readability.

### Prediction Interpretation

| Prediction | Dataset Classification |
|---|---|
| 0 | Disease absent class |
| 1 | Disease present class |

The model score is an experimental classifier output. It should not be interpreted as an independently calibrated medical risk probability.

[Download the synthetic example CSV](examples/demo.csv)

---

## Training and Reproducibility

### Reproduce the Original Four-Model Experiment

```bash
python compare_models.py --output runs/base --external
```

### Verify the New Baseline Experiment

```bash
python test_model.py --run runs/base
```

### Train the Original Voting Ensemble

```bash
python ensemble.py --base runs/base --output runs/voting
```

### Reproduce the Adaptive Ensemble Experiment

```bash
python adaptive.py --output runs/adaptive
```

The adaptive experiment uses the bundled baseline partitions, saved voting predictions, and trained development components.

### Display a New Voting Experiment

```bash
python show_results.py --run runs/voting
```

### Generate the Voting Research Report

```bash
python build_report.py --run runs/voting --output runs/voting-report
```

### Rebuild the Included Reports

```bash
python build_report.py
```

```bash
python build_research_report.py
```

Use fresh output directories when running new training experiments to preserve previous results.

The complete execution guide is available in [RUN_GUIDE.md](RUN_GUIDE.md).

---

## Trained Models

The repository contains serialized development models for reproducible inference.

| Model | Saved Artifact |
|---|---|
| Random Forest | [RandomForest_development.pkl](research_results/four_models_v1/RandomForest_development.pkl) |
| GA-PSO Random Forest | [GAPSO_RF_development.pkl](research_results/four_models_v1/GAPSO_RF_development.pkl) |
| Bagging | [Bagging_development.pkl](research_results/four_models_v1/Bagging_development.pkl) |
| Gradient Boosting | [GradientBoosting_development.pkl](research_results/four_models_v1/GradientBoosting_development.pkl) |
| Logistic Regression and Calibrated SVM | [additional.pkl](research_results/voting_v1/additional.pkl) |
| Adaptive Feature Panels | [panels.pkl](research_results/adaptive_v2/panels.pkl) |

The ensemble combination logic is implemented in:

- [ensemble.py](ensemble.py)
- [adaptive.py](adaptive.py)
- [inference.py](inference.py)

The development models are fitted on the 242 development records. Reported development performance is calculated from out-of-fold predictions.

---

## Testing and Verification

Automated tests verify experimental consistency and model behavior.

### Run All Tests

```bash
python -m unittest discover -s tests -v
```

### Run Baseline Verification

```bash
python test_model.py
```

### Verification Coverage

| Verification | Status |
|---|:---:|
| Source and input data integrity | ✅ |
| Training-validation partition separation | ✅ |
| Reserved record exclusion | ✅ |
| Original voting weight calculations | ✅ |
| Input validation | ✅ |
| Stored prediction consistency | ✅ |
| Recomputed development metrics | ✅ |
| External model inference | ✅ |
| Adaptive ensemble weight constraints | ✅ |
| Availability-aware routing | ✅ |

### Locally Verified Results

```text
Ran 8 tests

OK
```

The baseline verification additionally checks:

- 40 outer model fits.
- 1,936 baseline validation predictions.
- 242 development records.
- 61 excluded historical records.
- 2,468 baseline external predictions.

A GitHub Actions workflow is included for automated research checks.

[View the CI workflow](.github/workflows/tests.yml)

---

## Research Documentation

### Primary Research Study

**When Two Cardiac Test Results Are Missing, Does Routing Outperform Imputation?**

The latest exploratory study investigates the relationship between clinical measurement availability, ensemble weighting, sensitivity, specificity and historical cross-site transfer.

[Read the Adaptive Ensemble Study](reports/Availability_Study.md)

### Available Documentation

| Document | Description |
|---|---|
| [Adaptive Research Study](reports/Availability_Study.md) | Latest availability-aware experiments and findings |
| [Research Report PDF](reports/Report.pdf) | Original voting ensemble research brief |
| [Baseline Report PDF](reports/Baseline.pdf) | Four-model baseline analysis |
| [Voting Research Manuscript](reports/Paper_Draft.md) | Original ensemble manuscript draft |
| [Baseline Manuscript](reports/Baseline_Draft.md) | Earlier comparative study |
| [Model Card](MODEL_CARD.md) | Model design, intended use and limitations |
| [Data Card](DATA.md) | Dataset descriptions, coding and attribution |
| [Execution Guide](RUN_GUIDE.md) | Installation and reproducibility instructions |
| [Related Work](RELATED_WORK.md) | Preliminary literature review |
| [Source Provenance](source_provenance.csv) | Historical source module comparison |
| [Security Guidelines](SECURITY.md) | Safe model and data handling |
| [Attribution Notice](NOTICE.md) | Source attribution and reuse information |

> The research manuscripts included in this repository are exploratory drafts and have not been peer-reviewed.

---

## Relationship to the Original GA-PSO Research

This project builds upon the research methodology presented by El-Shafiey et al. (2022).

### Reference Paper

**A hybrid GA and PSO optimized approach for heart-disease prediction based on random forest**

[Research Paper](https://doi.org/10.1007/s11042-022-12425-x)

### Project Evolution

| Stage | Description |
|---|---|
| Reference methodology | Hybrid GA-PSO feature selection with Random Forest |
| Baseline extension | Four-model comparison with repeated nested evaluation |
| Voting ensemble | Six heterogeneous classifiers with family-based aggregation |
| Adaptive ensemble | Cross-validated weighting and measurement-aware routing |
| Robustness analysis | Controlled missing-measurement experiments and historical transfer evaluation |

The original local GA-PSO optimization implementation is retained as a component of the extended framework.

The additional contributions include heterogeneous ensemble integration, adaptive feature panels, matched comparison experiments, and missing-measurement robustness analysis.

The results reported in this repository are generated from the local experimental framework. Differences in preprocessing, dataset composition, model selection and evaluation protocols prevent direct comparison with headline accuracy values from other publications.

The broader research novelty of the proposed framework remains subject to comprehensive literature review and independent evaluation.

---

## Limitations

The current implementation has several limitations.

- The Cleveland development dataset contains only 242 records.
- The source datasets are historical and may differ from contemporary clinical populations.
- Repeated cross-validation produces dependent observations.
- Hyperparameter optimization budgets differ across model families.
- The adaptive and original model families use different preprocessing strategies.
- External datasets contain substantial missing measurements and recording differences.
- Artificially masking features cannot fully reproduce real-world missing-data mechanisms.
- The observed ensemble accuracy improvement over standard Logistic Regression is small.
- The external datasets were available during exploratory project development.
- The aggregate prediction scores lack independent prospective calibration.
- Clinical safety, fairness and deployment suitability remain unverified.

These limitations should be considered when interpreting the experimental results.

---

## Future Scope

- [ ] Evaluate independently collected contemporary cardiac datasets.
- [ ] Conduct a comprehensive systematic literature review.
- [ ] Investigate dynamic ensemble weight optimization.
- [ ] Evaluate additional missing-feature combinations.
- [ ] Compare adaptive routing against advanced imputation techniques.
- [ ] Perform equal-compute model comparisons.
- [ ] Investigate GA-only and PSO-only optimization controls.
- [ ] Evaluate the contribution of individual ensemble components.
- [ ] Incorporate explainable AI techniques such as SHAP.
- [ ] Perform independent probability calibration.
- [ ] Conduct subgroup and fairness analysis.
- [ ] Evaluate uncertainty across independent training runs.
- [ ] Investigate cost-sensitive ensemble classification.
- [ ] Develop an interactive research demonstration dashboard.
- [ ] Conduct a preregistered confirmatory evaluation.

---

## References

1. El-Shafiey et al. (2022).
   **A hybrid GA and PSO optimized approach for heart-disease prediction based on random forest.**
   Multimedia Tools and Applications.
   [https://doi.org/10.1007/s11042-022-12425-x](https://doi.org/10.1007/s11042-022-12425-x)

2. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R.
   **Heart Disease Dataset.**
   UCI Machine Learning Repository.
   [https://doi.org/10.24432/C52P4X](https://doi.org/10.24432/C52P4X)

3. **Missing data and prediction: the pattern submodel.**
   [Research Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC7868046/)

4. **Handling missing predictor values when validating and applying a prediction model to new patients.**
   [https://doi.org/10.1002/sim.8682](https://doi.org/10.1002/sim.8682)

5. **Super Learning and Cross-Validated Ensemble Learning.**
   [Targeted Learning Workshop](https://tlverse.org/enar2021-workshop/sl3.html)

6. **Scikit-learn — Ensemble Methods.**
   [Documentation](https://scikit-learn.org/stable/modules/ensemble.html)

7. **Scikit-learn — Nested versus Non-Nested Cross-Validation.**
   [Documentation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)

8. **Scikit-learn — Probability Calibration.**
   [Documentation](https://scikit-learn.org/stable/modules/calibration.html)

---

## Contributing

Contributions that improve experimental reproducibility, implementation quality, evaluation methodology and documentation are welcome.

Before proposing changes:

1. Review the existing experimental methodology.
2. Preserve the original experiment records.
3. Create a separate development branch.
4. Implement the proposed changes.
5. Run the automated test suite.
6. Document any changes in model performance.
7. Submit a pull request with the experimental findings.

Please refer to [CONTRIBUTING.md](CONTRIBUTING.md) for additional guidelines.

---

## Data License and Attribution

The UCI Heart Disease dataset is distributed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).

Dataset attribution belongs to the original contributors.

The software incorporates an existing local HeartGAPSO implementation. Software licensing and redistribution permissions are addressed separately in [NOTICE.md](NOTICE.md).

No additional open-source software license is granted through this README.

---

## Acknowledgements

- The original contributors to the UCI Heart Disease dataset.
- El-Shafiey et al. for the foundational GA-PSO Random Forest research.
- The contributors to the existing HeartGAPSO implementation.
- The Scikit-learn, NumPy, Pandas, SciPy and Matplotlib communities.
- Researchers working on ensemble learning, medical data analysis and missing-data prediction.

---

## Author

### Isha Dave

**Project Maintainer | Machine Learning Research & Development**

[![GitHub](https://img.shields.io/badge/GitHub-ishaadave-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ishaadave)

### Mohitrajsinh Jadeja

**Contributor | Machine Learning Research & Development**

[![GitHub](https://img.shields.io/badge/GitHub-jadeja--mohitrajsinh-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/jadeja-mohitrajsinh)

**Research Interests**

- Machine Learning
- Artificial Intelligence
- Evolutionary Computation
- Ensemble Learning
- Healthcare Analytics
- Predictive Modeling

---

<div align="center">

### HeartGAPSO-Ensembles

**Exploring robust machine learning through evolutionary optimization and availability-aware ensemble learning.**

If you find this project useful, consider giving it a ⭐ on GitHub.

</div>
