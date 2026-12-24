"""Display mean validation metrics and cross-site results at threshold 0.5."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("research_results/voting_v1"))
    run = parser.parse_args().run
    print("Cleveland | development folds")
    print(pd.read_csv(run / "summary.csv", index_col=0).round(4).to_string())
    sites = pd.read_csv(run / "external.csv")
    print("\nHybridVote | historical transfer")
    print(sites.loc[sites.model == "HybridVote",
                    ["cohort", "samples", "accuracy", "sensitivity", "specificity", "roc_auc"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
