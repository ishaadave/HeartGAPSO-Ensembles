# Background for the baseline study

This preliminary review predates the voting extension. It does not establish novelty for family-weighted voting.

This is a small scope check, not a systematic literature review. Entries below use the supplied paper and publisher-indexed abstracts/excerpts. Full methodology audits are still needed before making comparative claims. We do not compare headline accuracy values across different datasets or splits.

| Work | Verified scope | Implication for this project |
| --- | --- | --- |
| El-Shafiey et al. (2022), A hybrid GA and PSO optimized approach for heart-disease prediction based on random forest | Hybrid GA-PSO feature selection with RF; Cleveland and Statlog experiments | Reference implementation being extended; no claim of inventing GA-PSO RF |
| Improving the accuracy of prediction of heart disease risk based on ensemble classification techniques (2019) | Bagging and boosting with feature selection for heart-disease prediction | Adding bagging and boosting alone is already established |
| A proposed technique for predicting heart disease using machine learning algorithms and an explainable AI method (2024) | Includes bagging, AdaBoost, XGBoost and other models with feature selection | A broad multi-classifier comparison is also established |
| Mahajan et al. (2024), A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets | Fifteen ensemble variants across sixteen disease datasets | Comparative ensemble studies are not a novel category |
| Comprehensive evaluation and performance analysis of machine learning in heart disease prediction (2024) | Includes GA/recursive-feature-elimination discussion and reports Cleveland counts of 164 absent and 139 present | Supports checking exact local label mapping and cohort provenance rather than forcing the reference paper's class counts |

## Sources

- Reference paper: https://doi.org/10.1007/s11042-022-12425-x
- Ensemble classification (2019): https://www.sciencedirect.com/science/article/pii/S235291481830217X
- Multi-classifier feature-selection study (2024): https://www.nature.com/articles/s41598-024-74656-2
- Multi-dataset ensemble comparison (2024): https://doi.org/10.1007/s12553-024-00835-w
- Cleveland class-count and ML evaluation study (2024): https://www.nature.com/articles/s41598-024-58489-7

Access note: publisher search excerpts were available; some full-page requests were blocked or redirected. No claims about those papers' validation leakage or omitted analyses are made from excerpts alone.
