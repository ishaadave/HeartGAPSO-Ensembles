"""Render the voting study from saved metrics, without fitting models."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import simpleSplit

NAVY, TEAL, MUTED = "#122B43", "#00786D", "#50687C"
LABELS = {"Logistic": "Logistic regression", "GradientBoosting": "Gradient boosting",
          "GAPSO_RF": "GAPSO-RF", "RandomForest": "Random forest",
          "RBF": "RBF SVM", "TreeVote": "Tree vote", "HybridVote": "Hybrid vote"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("research_results/voting_v1"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.run / "summary.csv", index_col=0)
    sites = pd.read_csv(args.run / "external.csv").query("model == 'HybridVote'")
    paired = pd.read_csv(args.run / "paired_accuracy.csv", index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    fig.subplots_adjust(left=.205, top=.83, bottom=.12, right=.93, wspace=.26)
    for ax, col, title, scale in zip(axes, ["accuracy", "roc_auc"],
                                     ["Accuracy at 0.5", "ROC-AUC"], [100, 1]):
        ax.set_title(title, loc="left", color=NAVY, fontweight="bold", pad=13)
        ax.set_yticks(range(len(table)), [LABELS.get(n, n) for n in table.index])
        ax.tick_params(length=0, colors=MUTED, pad=9)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#E0E8EE")
        ax.set_axisbelow(True)
        x = table[col] * scale
        span = max(.01, x.max() - x.min())
        ax.set_xlim(x.min() - span*.12, x.max() + span*.39)
        ax.locator_params(axis="x", nbins=4)
        for i, (name, value) in enumerate(x.items()):
            color = TEAL if name == "HybridVote" else NAVY
            ax.scatter(value, i, s=85 if name == "HybridVote" else 32, color=color)
            ax.text(value + .055*span, i, f"{value:.1f}%" if scale == 100 else f"{value:.3f}",
                    color=color, va="center", fontsize=10, weight="bold" if name == "HybridVote" else "normal")
    axes[0].invert_yaxis()
    fig.savefig(out / "comparison.png", dpi=180)
    plt.close(fig)
    c = Canvas(str(out / "Report.pdf"), pagesize=A4)
    c.setTitle("HeartGAPSO Ensembles | Soft voting and cross-site transfer")

    def text(x, y, msg, size=10, color=NAVY, bold=False):
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawString(x, y, msg)

    def paragraph(y, msg):
        for line in simpleSplit(msg, "Helvetica", 11, 490):
            text(48, y, line, 11)
            y -= 16

    def page(number, title):
        text(48, 793, "HEARTGAPSO    /    ENSEMBLES                                      RESEARCH BRIEF", 10, TEAL, True)
        text(48, 747, title, 24, NAVY, True)
        c.setStrokeColor(HexColor("#CAD8DE"))
        c.line(48, 56, 545, 56)
        text(48, 36, "UCI Heart Disease    /    Exploratory analysis only", 9, MUTED)
        text(510, 36, f"0{number} / 02", 9, MUTED)

    page(1, "Does soft voting improve accuracy?")
    a = table.loc["HybridVote"]
    paragraph(711, f"Hybrid voting averaged {a.accuracy:.1%} accuracy and {a.roc_auc:.3f} ROC-AUC. "
              f"{LABELS.get(table.index[0], table.index[0])} had the highest mean accuracy at "
              f"{table.accuracy.iloc[0]:.1%}. Accuracy depends on a cutoff. ROC-AUC measures ranking across cutoffs.")
    c.drawImage(str(out / "comparison.png"), 38, 430, width=520, height=218)
    text(48, 410, "Mean of outer folds. Each panel uses its own expanded horizontal scale.", 9, MUTED)
    text(48, 365, "One vote per model family", 15, TEAL, True)
    paragraph(340, "Random forest, GAPSO-RF, bagging and gradient boosting share one vote. Logistic regression and a sigmoid-calibrated radial basis function SVM each supply one more. The score is the mean of the three votes. All comparisons use the same cutoff of 0.5.")
    text(48, 243, "A paired comparison", 15, TEAL, True)
    r = paired.loc["GAPSO_RF"]
    paragraph(217, f"Across pooled predictions the hybrid minus GAPSO-RF accuracy difference was {100*r.delta:+.2f} percentage points. A descriptive 95% bootstrap range was {100*r.low:+.2f} to {100*r.high:+.2f} points. We resampled records 5,000 times, keeping repeat predictions together. This conditional range omits training variability and cannot establish superiority.")
    text(48, 100, "See Paper_Draft.md for the study design, references and limitations.", 10, MUTED)
    c.showPage()
    page(2, "Performance varies across sites")
    paragraph(707, "The six classifiers were fitted on Cleveland development data. The same weights and cutoff were applied to three historical cohorts. The table reports the hybrid score only.")
    for i, row in enumerate([["Site", "Rows", "Accuracy", "Sensitivity", "Specificity", "AUC"]] +
                            [[r.cohort, str(r.samples), f"{r.accuracy:.1%}", f"{r.sensitivity:.1%}",
                              f"{r.specificity:.1%}", f"{r.roc_auc:.3f}"] for r in sites.itertuples()]):
        for x, val in zip([48, 141, 202, 295, 390, 491], row):
            text(x, 632-i*29, val, 10, TEAL if not i else NAVY, not i)
    text(48, 485, "Where the model fails", 15, TEAL, True)
    r = sites.loc[sites.sensitivity.idxmin()]
    paragraph(458, f"The lowest sensitivity was {r.sensitivity:.1%} in the {r.cohort} cohort, where the classifier missed {r.fn} of {r.fn+r.tp} positive records. Differences in missing measurements, coding and prevalence complicate interpretation. Eight Swiss negative records make specificity especially uncertain.")
    text(48, 355, "Validation protocol", 15, TEAL, True)
    paragraph(327, "The published run uses 242 Cleveland development records in two repeats of five stratified folds. The historical 61-record partition was excluded from fitting and scoring. Each validation row receives predictions from models fitted without it. The tree probabilities come from archived outer folds. Linear and kernel models use the same splits.")
    paragraph(209, "These historical results do not justify medical use. A confirmatory study should lock the protocol before assessing an independent cohort and report calibration and uncertainty.")
    text(48, 125, "Data    Janosi et al.  /  UCI Heart Disease  /  doi:10.24432/C52P4X  /  CC BY 4.0", 9, MUTED)
    text(48, 107, "Method    El-Shafiey et al. (2022)  /  doi:10.1007/s11042-022-12425-x", 9, MUTED)
    c.save()


if __name__ == "__main__":
    main()

