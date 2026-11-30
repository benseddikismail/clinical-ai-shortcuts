"""Aggregate saved per-sample outputs into tables (+ patient-cluster bootstrap CIs).

usage: python scripts/03_analyze.py [--boot 2000]
Writes results/tables/*.csv and prints the key tables.
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cda.core import selective_metrics

RAW, TAB = ROOT / "results/raw", ROOT / "results/tables"

SCORES = {  # display name -> column (higher = more suspicious)
    "Confidence (MSP)": "s_neg_conf",
    "Entropy": "s_entropy",
    "Deep-ensemble var.": "s_ens_var",
    "TTA variance": "s_tta_var",
    "Image-vs-fusion disagreement": "s_img_disagree",
    "Random field dropout (untargeted)": "s_rand_drop",
    "Learned error model (retro, no CDA)": "s_learn_RETRO_base",
    "Learned error model (retro, +CDA)": "s_learn_RETRO_cda",
    "Learned error model (shift-A, no CDA)": "s_learn_SHIFTA_base",
    "Learned error model (shift-A, +CDA)": "s_learn_SHIFTA_cda",
    "DRD cue A (ours)": "s_A_drd",
    "DRD-dir cue A (ours)": "s_A_drd_dir",
    "DRD cue B (ours)": "s_B_drd",
    "DRD-dir cue B (ours)": "s_B_drd_dir",
    "DRD-dir A+B (ours, max)": None,
    "DRD-dir ∨ confidence (ours, label-free)": "s_conf_drd",
}


def load(head):
    return pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob(f"{head}_seed*.parquet"))], ignore_index=True)


def perf(g):
    y, z, t = g["y"].values, g["logit"].values, g["thr"].values
    p, yhat = expit(z), (z >= t).astype(int)
    sens = yhat[y == 1].mean(); spec = 1 - yhat[y == 0].mean()
    return pd.Series(dict(AUROC=roc_auc_score(y, z), AUPRC=average_precision_score(y, z),
                          Brier=np.mean((p - y) ** 2), Sens=sens, Spec=spec, BalAcc=(sens + spec) / 2,
                          missed_cancers=int(((yhat == 0) & (y == 1)).sum()), n=len(y)))


def add_combo(sc):
    from scipy.stats import rankdata
    sc = sc.copy()
    sc["s_AB"] = np.nan
    sc["s_conf_drd"] = np.nan
    for _, g in sc.groupby(["seed", "env"]):
        n = len(g)
        sc.loc[g.index, "s_AB"] = np.maximum(rankdata(g["s_A_drd_dir"]), rankdata(g["s_B_drd_dir"])) / n
        # label-free combination: abstain if EITHER the case is low-confidence OR its decision
        # leans on documentation (max of within-environment percentile ranks)
        sc.loc[g.index, "s_conf_drd"] = np.maximum(rankdata(g["s_neg_conf"]), rankdata(g["s_A_drd_dir"])) / n
    return sc


def selective(sc):
    y, z, t = sc["y"].values, sc["logit"].values, sc["thr"].values
    yhat = (z >= t).astype(int)
    err = (yhat != y).astype(int); fn = ((yhat == 0) & (y == 1)).astype(int)
    out = {}
    for name, col in SCORES.items():
        col = col or "s_AB"
        s = sc[col].values
        m = selective_metrics(s + 1e-9 * np.random.default_rng(0).random(len(s)), err, fn)
        m["err_AUROC"] = roc_auc_score(err, s) if 0 < err.sum() < len(err) else np.nan
        conf_err = err * (np.abs(z - t) > np.quantile(np.abs(z - t), 0.5))  # confident errors
        m["conf_err_AUROC"] = roc_auc_score(conf_err, s) if conf_err.sum() > 0 else np.nan
        out[name] = m
    o = pd.DataFrame(out).T
    o["n_err"], o["n_FN"] = err.sum(), fn.sum()
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--head", default="lr")
    args = ap.parse_args()
    global TAB
    TAB = TAB / args.head
    TAB.mkdir(parents=True, exist_ok=True)
    df = load(args.head)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.precision", 3)

    # ---------------- model performance per environment (mean over seeds)
    mods = df[~df.model.str.startswith("SCORES")]
    P = mods.groupby(["env", "model", "seed"]).apply(perf).groupby(["env", "model"]).mean()
    P.to_csv(TAB / "performance_by_env.csv")
    order = ["IMG", "CORE_TAB", "FULL_TAB", "FUSE_CORE", "FUSE_NAIVE", "FUSE_NAIVE+DSP", "FUSE_DDA"]
    for env in ["ENV0", "MIN", "RAND50", "REV", "CUEB"]:
        print(f"\n=== {env}"); print(P.loc[env].reindex(order)[["AUROC", "AUPRC", "Brier", "Sens", "Spec", "BalAcc", "missed_cancers"]])
    # documented-only subpopulation, as collected
    sub = mods[(mods.env == "ENV0") & (mods.documented == 1)]
    Pd = sub.groupby(["model", "seed"]).apply(perf).groupby("model").mean()
    print("\n=== ENV0, documented-only subpopulation"); print(Pd.reindex(order)[["AUROC", "Brier", "Sens", "Spec", "BalAcc"]])
    Pd.to_csv(TAB / "performance_documented_subpop.csv")

    # ---------------- selective prediction / failure detection for FUSE_NAIVE
    sc = add_combo(df[df.model == "SCORES_FUSE_NAIVE"])
    allsel = []
    for env in ["ENV0", "MIN", "RAND50", "REV", "CUEB", "MIN+CUEB"]:
        S = pd.concat([selective(g).assign(seed=s) for s, g in sc[sc.env == env].groupby("seed")])
        S = S.groupby(level=0).mean()
        S["env"] = env
        allsel.append(S)
        print(f"\n=== Failure detection for FUSE_NAIVE, {env}")
        print(S[["err_AUROC", "conf_err_AUROC", "aurc", "risk@0.8", "fn_captured@0.8", "err_captured@0.8", "n_err", "n_FN"]].reindex(list(SCORES)))
    pd.concat(allsel).to_csv(TAB / "failure_detection.csv")

    # ---------------- full training-free pipeline: DSP prediction + abstention
    dsp = df[df.model == "FUSE_NAIVE+DSP"][["seed", "env", "idx", "logit", "thr"]].rename(
        columns={"logit": "z_dsp", "thr": "t_dsp"})
    m = sc.merge(dsp, on=["seed", "env", "idx"])
    from scipy.special import logit as lgt
    zd, zu = lgt(np.clip(m.s_A_p_doc, 1e-6, 1 - 1e-6)), lgt(np.clip(m.s_A_p_und, 1e-6, 1 - 1e-6))
    m["s_dsp_conf"] = -np.abs(m.z_dsp - m.t_dsp)
    # documentation ambiguity of the standardized prediction: do the two documentation
    # states lead to different decisions, relative to the standardized margin?
    m["s_dsp_amb"] = (np.abs(zd - zu) / (np.abs(m.z_dsp - m.t_dsp) + 1e-3))
    pipe = []
    for env in ["ENV0", "MIN", "RAND50", "REV", "CUEB"]:
        for s_, g in m[m.env == env].groupby("seed"):
            y = g.y.values
            for pname, z, t, col in [("NAIVE + MSP abstain", g.logit.values, g.thr.values, "s_neg_conf"),
                                     ("NAIVE + DRD-dir abstain", g.logit.values, g.thr.values, "s_A_drd_dir"),
                                     ("NAIVE + (DRD-dir ∨ conf) abstain", g.logit.values, g.thr.values, "s_conf_drd"),
                                     ("NAIVE + learned(shift-A,+CDA) abstain", g.logit.values, g.thr.values, "s_learn_SHIFTA_cda"),
                                     ("DSP + MSP abstain", g.z_dsp.values, g.t_dsp.values, "s_dsp_conf"),
                                     ("DSP + doc-ambiguity abstain", g.z_dsp.values, g.t_dsp.values, "s_dsp_amb")]:
                yhat = (z >= t).astype(int); err = (yhat != y).astype(int); fn = ((yhat == 0) & (y == 1)).astype(int)
                r = selective_metrics(g[col].values, err, fn)
                k = int(round(0.8 * len(y))); acc = np.argsort(g[col].values, kind="stable")[:k]
                pipe.append(dict(env=env, seed=s_, pipeline=pname, err_full=err.mean(), aurc=r["aurc"],
                                 risk80=r["risk@0.8"], sens_accepted80=1 - fn[acc].sum() / max(y[acc].sum(), 1),
                                 missed_cancers_accepted80=fn[acc].sum()))
    pipe = pd.DataFrame(pipe).groupby(["env", "pipeline"]).mean().drop(columns="seed")
    pipe.to_csv(TAB / "pipelines.csv")
    print("\n=== Training-free deployment pipelines (80% coverage)"); print(pipe)

    if args.boot:
        bootstrap(sc, df, args.boot)


def _ci(a):
    a = np.asarray(a)
    return a.mean(), np.quantile(a, .025), np.quantile(a, .975)


def bootstrap(sc, df, B):
    """Patient-cluster bootstrap (seed 0: every image appears once in a test fold).
    Paired differences; positive = first-named method better."""
    rng = np.random.default_rng(123)
    res = []
    pairs = [("s_conf_drd", c) for c in ["s_neg_conf", "s_img_disagree", "s_learn_RETRO_base"]]
    pairs += [("s_A_drd_dir", c) for c in ["s_neg_conf", "s_entropy", "s_ens_var", "s_tta_var",
                                           "s_img_disagree", "s_rand_drop", "s_learn_RETRO_base"]]
    pairs += [("s_learn_SHIFTA_cda", "s_learn_SHIFTA_base"), ("s_learn_RETRO_cda", "s_learn_RETRO_base")]
    for env in ["ENV0", "MIN", "RAND50", "REV", "CUEB", "MIN+CUEB"]:
        g = sc[(sc.env == env) & (sc.seed == 0)].reset_index(drop=True)
        y, z, t = g.y.values, g.logit.values, g.thr.values
        yhat = (z >= t).astype(int); err = (yhat != y).astype(int); fn = ((yhat == 0) & (y == 1)).astype(int)
        pats = g.patient.values; up = np.unique(pats)
        rows_of = {p: np.where(pats == p)[0] for p in up}
        draws = [np.concatenate([rows_of[p] for p in rng.choice(up, len(up))]) for _ in range(B)]
        cache = {}
        def met(col, idx, key):
            if (col, key) not in cache:
                e, f, s_ = err[idx], fn[idx], g[col].values[idx]
                m = selective_metrics(s_, e, f)
                m["err_AUROC"] = roc_auc_score(e, s_)
                cache[(col, key)] = m
            return cache[(col, key)]
        for a_, c_ in pairs:
            d = {"aurc": [], "err_AUROC": [], "fn_captured@0.8": []}
            for bi, idx in enumerate(draws):
                ma, mc = met(a_, idx, bi), met(c_, idx, bi)
                d["aurc"].append(mc["aurc"] - ma["aurc"])
                d["err_AUROC"].append(ma["err_AUROC"] - mc["err_AUROC"])
                d["fn_captured@0.8"].append(ma["fn_captured@0.8"] - mc["fn_captured@0.8"])
            row = dict(env=env, method=a_, comparator=c_)
            for k, v in d.items():
                m_, lo, hi = _ci(v); row.update({f"d_{k}": m_, f"d_{k}_lo": lo, f"d_{k}_hi": hi})
            res.append(row)
    R = pd.DataFrame(res)
    R.to_csv(TAB / "bootstrap_failure_detection.csv", index=False)
    print("\n=== Bootstrap, failure detection (positive = method better than comparator)")
    print(R[["env", "method", "comparator", "d_err_AUROC", "d_err_AUROC_lo", "d_err_AUROC_hi",
             "d_aurc", "d_aurc_lo", "d_aurc_hi", "d_fn_captured@0.8_lo", "d_fn_captured@0.8_hi"]].to_string())

    # ---- model-level paired comparisons
    res = []
    mods = df[(df.seed == 0) & ~df.model.str.startswith("SCORES")]
    def stats(g):
        y, z, t = g.y.values, g.logit.values, g.thr.values
        yhat = (z >= t).astype(int)
        sens, spec = yhat[y == 1].mean(), 1 - yhat[y == 0].mean()
        return dict(AUROC=roc_auc_score(y, z), BalAcc=(sens + spec) / 2, Sens=sens,
                    Brier=np.mean((expit(z) - y) ** 2))
    comps = [("FUSE_NAIVE+DSP", "FUSE_NAIVE", e, False) for e in ["ENV0", "MIN", "RAND50", "REV"]]
    comps += [("FUSE_NAIVE", "FUSE_CORE", "ENV0", False), ("FUSE_NAIVE", "FUSE_CORE", "ENV0", True),
              ("FUSE_CORE", "IMG", "ENV0", False), ("FUSE_NAIVE", "IMG", "ENV0", False),
              ("FUSE_NAIVE", "IMG", "MIN", False), ("FUSE_NAIVE+DSP", "FUSE_CORE", "MIN", False)]
    for m1, m2, env, doc_only in comps:
        g1 = mods[(mods.model == m1) & (mods.env == env)].sort_values("idx").reset_index(drop=True)
        g2 = mods[(mods.model == m2) & (mods.env == env)].sort_values("idx").reset_index(drop=True)
        if doc_only:
            keep = g1.documented == 1
            g1, g2 = g1[keep].reset_index(drop=True), g2[keep].reset_index(drop=True)
        pats = g1.patient.values; up = np.unique(pats); rows_of = {p: np.where(pats == p)[0] for p in up}
        d = {k: [] for k in ["AUROC", "BalAcc", "Sens", "Brier"]}
        for _ in range(B):
            idx = np.concatenate([rows_of[p] for p in rng.choice(up, len(up))])
            s1, s2 = stats(g1.iloc[idx]), stats(g2.iloc[idx])
            for k in d:
                d[k].append(s1[k] - s2[k])
        row = dict(model=m1, minus=m2, env=env + (" (documented only)" if doc_only else ""))
        for k, v in d.items():
            m_, lo, hi = _ci(v); row.update({k: f"{m_:+.3f} [{lo:+.3f}, {hi:+.3f}]"})
        res.append(row)
    R = pd.DataFrame(res)
    R.to_csv(TAB / "bootstrap_models.csv", index=False)
    print("\n=== Bootstrap, model differences (model − minus), 95% CI"); print(R.to_string())


if __name__ == "__main__":
    main()
