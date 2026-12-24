# Contributing

Use Python 3.13 and the [run guide](RUN_GUIDE.md). Run the unit tests and baseline checks before proposing changes. Include the command, seed, input versions and changed metrics in the review description.

Keep the published v1 run intact. Put new experiments under runs/ with a fresh directory. Preserve matched splits across models and report unsuccessful variants. Fit transforms, tuning and calibration within training partitions. Do not use reserved records to select models. If a baseline source changes, retain the historical version and publish a separate run with its own hashes.

Use synthetic data in tests and include provenance for new datasets. Keep the README, model card and paper consistent with the measured results.
