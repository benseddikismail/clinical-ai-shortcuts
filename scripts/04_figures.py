"""Publication figures, generated only from saved outputs (results/raw, results/tables).

usage: python scripts/04_figures.py [--head lr]
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cda.data import load_metadata

# reference categorical palette, fixed order (blue, orange, aqua, yellow, magenta, green, violet)
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150,
                     "savefig.bbox": "tight", "legend.frameon": False})


def fig_shortcut(out):
    d = load_metadata()
    fig, ax = plt.subplots(figsize=(5.2, 1.7))
    rows = [("Intake form missing", d[d.documented == 0]), ("Intake form completed", d[d.documented == 1])]
    for i, (lab, g) in enumerate(rows):
        r = g.y.mean()
        ax.barh(i, r * 100, color=PAL[0], height=0.55)
        ax.text(r * 100 + 1.5, i, f"{r*100:.0f}%  ({g.y.sum():,} of {len(g):,} images)", va="center", color=INK)
    ax.set_yticks([0, 1], [r[0] for r in rows]); ax.set_xlim(0, 110); ax.invert_yaxis()
    ax.set_xlabel("Cancer (BCC / SCC / MEL), % of images"); ax.grid(axis="y", visible=False)
    ax.set_title("PAD-UFES-20: whether the intake form was filled in predicts the label", loc="left", color=INK)
    fig.savefig(out / "fig1_documentation_shortcut.png"); plt.close(fig)


def fig_envs(tab, out):
    P = pd.read_csv(tab / "performance_by_env.csv").set_index(["env", "model"])
    envs = ["ENV0", "RAND50", "REV", "MIN"]
    env_lab = ["As collected", "Random\ndocumentation", "Reversed\nprocess", "Minimal-intake\nclinic"]
    models = [("IMG", "Image only"), ("FUSE_CORE", "Fusion, core fields only (retrained)"),
              ("FUSE_NAIVE", "Fusion, standard (naive)"), ("FUSE_NAIVE+DSP", "Naive + DSP (ours, no retraining)")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, metric, lab in [(axes[0], "Sens", "Sensitivity at pre-specified threshold"),
                            (axes[1], "BalAcc", "Balanced accuracy")]:
        x = np.arange(len(envs))
        for j, (m, ml) in enumerate(models):
            v = [P.loc[(e, m), metric] for e in envs]
            ax.plot(x, v, "-o", color=PAL[j], lw=2, ms=6, mec="white", mew=1.5, label=ml)
        ax.set_xticks(x, env_lab); ax.set_title(lab, loc="left", color=INK)
        ax.set_ylim(0.2 if metric == "Sens" else 0.6, 1.0)
    axes[0].axhline(0.9, color=INK2, lw=0.8, ls=":"); axes[0].text(3.05, 0.905, "target 0.90", color=INK2, fontsize=7, ha="right", va="bottom")
    h, l = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.25, wspace=0.25)
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Documentation-workflow shift breaks the standard fused model; DSP makes it invariant without retraining",
                 x=0.02, ha="left", color=INK, fontsize=10)
    fig.savefig(out / "fig2_environments.png"); plt.close(fig)


def fig_risk_coverage(raw, out, head):
    df = pd.concat([pd.read_parquet(p) for p in sorted(raw.glob(f"{head}_seed*.parquet"))], ignore_index=True)
    sys.path.insert(0, str(ROOT / "scripts"))
    from importlib import import_module
    sc = import_module("03_analyze").add_combo(df[df.model == "SCORES_FUSE_NAIVE"])
    series = [("s_neg_conf", "Confidence (MSP)"), ("s_ens_var", "Ensemble variance"),
              ("s_tta_var", "TTA variance"), ("s_img_disagree", "Image–fusion disagreement"),
              ("s_A_drd_dir", "DRD-dir alone (ours)"),
              ("s_conf_drd", "DRD-dir ∨ confidence (ours, label-free)"),
              ("s_learn_SHIFTA_cda", "Learned + CDA features (ours)")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=False)
    cov = np.linspace(0.3, 1, 71)
    for ax, env, title in [(axes[0], "ENV0", "As collected (no shift)"), (axes[1], "MIN", "Minimal-intake clinic (shift)")]:
        for j, (col, lab) in enumerate(series):
            curves = []
            for s, g in sc[sc.env == env].groupby("seed"):
                y, z, t = g.y.values, g.logit.values, g.thr.values
                fn = ((z < t) & (y == 1)).astype(int)
                order = np.argsort(g[col].values, kind="stable")
                curves.append([fn[order[:int(c * len(y))]].sum() / y.sum() for c in cov])
            ax.plot(cov * 100, np.mean(curves, 0) * 100, color=PAL[j], lw=2.4 if "ours" in lab else 1.6,
                    label=lab, ls="-" if "ours" in lab else (0, (4, 2)))
        ax.set_title(title, loc="left", color=INK); ax.set_xlabel("Coverage: % of cases the AI answers")
        ax.invert_xaxis()
    axes[0].set_ylabel("Missed cancers among answered cases\n(% of all cancers)")
    h, l = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.3, wspace=0.25)
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Selective prediction: what should trigger the AI to abstain?", x=0.02, ha="left", color=INK, fontsize=10)
    fig.savefig(out / "fig3_risk_coverage.png"); plt.close(fig)


def fig_ablation(tab, out):
    B = pd.read_csv(tab / "bootstrap_failure_detection.csv")
    B = B[(B.method == "s_learn_SHIFTA_cda") & (B.comparator == "s_learn_SHIFTA_base")]
    envs = ["ENV0", "RAND50", "REV", "MIN", "CUEB", "MIN+CUEB"]
    lab = {"ENV0": "As collected", "RAND50": "Random documentation", "REV": "Reversed process",
           "MIN": "Minimal intake", "CUEB": "Symptom history UNK (held-out family)",
           "MIN+CUEB": "Minimal intake + symptom UNK"}
    B = B.set_index("env").loc[envs]
    fig, ax = plt.subplots(figsize=(5.6, 2.4))
    y = np.arange(len(envs))
    ax.errorbar(B.d_err_AUROC, y, xerr=[B.d_err_AUROC - B.d_err_AUROC_lo, B.d_err_AUROC_hi - B.d_err_AUROC],
                fmt="o", color=PAL[0], ms=6, mec="white", mew=1.5, elinewidth=2, capsize=0)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, [lab[e] for e in envs]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ error-detection AUROC (with − without CDA features), 95% CI")
    ax.set_title("Ablation: CDA features help under documentation shifts, not on the held-out cue", loc="left", color=INK)
    fig.savefig(out / "fig4_cda_ablation.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--head", default="lr"); a = ap.parse_args()
    out = ROOT / "results/figures"; out.mkdir(parents=True, exist_ok=True)
    tab = ROOT / "results/tables" / a.head
    fig_shortcut(out); fig_envs(tab, out); fig_risk_coverage(ROOT / "results/raw", out, a.head); fig_ablation(tab, out)
    print("figures in", out)


if __name__ == "__main__":
    main()
