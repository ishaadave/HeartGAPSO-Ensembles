# Reproduce the study

Use Python 3.13 (tested with 3.13.2) and run commands from the repository root. Create an isolated environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in bash. Alternatively replace `python` below with the virtual environment's Python executable.

## Availability study (v2)

After installing the requirements, run these commands from the root. Use a fresh output directory for the refit.

```bash
python predict.py --method AdaptiveVote --input examples/demo.csv
python predict.py --method SimpleVote --input examples/demo.csv
python predict.py --method RoutedLR --input examples/demo.csv
python adaptive.py --output runs/adaptive
python -m unittest discover -s tests -v
```

The last training command reproduces the v2 analysis from bundled v1 predictions, original splits and saved components. Compare runs/adaptive/summary.csv with research_results/adaptive_v2/summary.csv. The CLI reads bundled models and defaults to the original HybridVote. Only load trusted model files. The two PDF generators and show_results.py cover v1.

## Inspect and verify the saved study

```bash
python -m pip install -r requirements.txt
python show_results.py
python predict.py --input examples/demo.csv --components
python test_model.py
python -m unittest discover -s tests -v
```

The requirements pin the main libraries. Use scikit-learn 1.9.0 for the saved pipelines. Review [SECURITY.md](SECURITY.md) before loading models. The baseline verifier checks source and input hashes, row partitions, predictions and external metrics. It regenerates VERIFICATION.json and external_predictions.csv in the selected baseline run. Run with assertions enabled. The five voting tests check saved outputs, including external inference from all six models.

## Refit the voting extension

```bash
python ensemble.py --output runs/vote
python show_results.py --run runs/vote
python build_report.py --run runs/vote --output runs/brief
```

This reuses the supplied out-of-fold probabilities from the four tree classifiers. It fits new logistic and calibrated SVM pipelines on each training partition and again on all 242 development rows. It requires the four development pickles for external evaluation. Compare runs/vote/summary.csv with research_results/voting_v1/summary.csv. Small numeric differences can occur across platforms.

## Train all six classifiers from source

```bash
python compare_models.py --output runs/base --external
python test_model.py --run runs/base
python ensemble.py --base runs/base --output runs/full
python show_results.py --run runs/full
python build_report.py --run runs/full --output runs/full-report
```

Use fresh directories for each training command. The initial nested search is the expensive step. Keep the default folds, repeats, seed and datasets for the published protocol. The external option creates the four development models. The original runner may store local paths in new manifests. Keep scratch runs private. The default prediction command always uses the bundled study.

## Rebuild the included reports

```bash
python build_report.py
python build_research_report.py
```

The first command writes Report.pdf and comparison.png. The second writes Baseline.pdf and model_comparison.csv for the earlier four models, including a separate threshold experiment. The editable manuscripts are independent of both commands.
