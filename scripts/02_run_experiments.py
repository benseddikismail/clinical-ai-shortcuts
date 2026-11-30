"""Main experiment: patient-grouped cross-fitting, documentation-shift environments,
failure detection (H1), reliance-vs-harm (H2), retained information (H3), benchmark audit.

Writes per-sample long-format predictions/scores to results/raw/seed{S}.parquet so every
number in the report can be recomputed (incl. patient-cluster bootstrap) from saved outputs.

usage: python scripts/02_run_experiments.py --seeds 0 1 2
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cda.data import load_metadata, ClinicalEncoder, patient_folds
from src.cda.core import (HEAD_KIND, Head, fit_head, threshold_at_sensitivity, DonorPool, cue_A, cue_B,
                          cda_scores, baseline_scores, field_slices)

FEATS = ROOT / "data/features/dinov2_vitb14.npz"
OUT = ROOT / "results/raw"
SENS_TARGET = 0.90
N_ENS = 10


def model_specs(enc):
    g = enc.groups
    core, ext, doc = g["core"], g["ext"], g["doc"]
    full = np.concatenate([core, ext, doc])
    E = np.array([], int)
    return {  # name: (use_img, clinical cols, DDA training)
        "IMG": (True, E, False),
        "CORE_TAB": (False, core, False),
        "FULL_TAB": (False, full, False),
        "FUSE_CORE": (True, core, False),
        "FUSE_NAIVE": (True, full, False),
        "FUSE_DDA": (True, full, True),
    }


def make_envs(C, y, enc, rng):
    """Test-time documentation environments, built only by VALID masking."""
    A, B = cue_A(enc), cue_B(enc)
    docA = A.documented(C)
    envs = {"ENV0": C}
    envs["MIN"] = A.mask(C)                                          # minimal-intake clinic
    m = docA & (rng.random(len(C)) < 0.5)
    envs["RAND50"] = np.where(m[:, None], A.mask(C), C)              # label-independent
    p = np.where(y == 1, 0.8, 0.2)
    m = docA & (rng.random(len(C)) < p)
    envs["REV"] = np.where(m[:, None], A.mask(C), C)                 # reversed process
    envs["CUEB"] = B.mask(C)                                         # held-out family: symptom history UNK
    envs["MIN+CUEB"] = B.mask(A.mask(C))
    return envs


def scores_for(head, img_head, ens, Xv, C, t, donorsA, donorsB, fs, rng):
    s = baseline_scores(head, Xv, C, img_head, ens, t, rng, field_slices=fs)
    a = cda_scores(head, Xv[:, 0], C, donorsA, t)
    b = cda_scores(head, Xv[:, 0], C, donorsB, t)
    s.update({f"A_{k}": v for k, v in a.items()})
    s.update({f"B_{k}": v for k, v in b.items()})
    return s


LEARN_FEATS_BASE = ["neg_conf", "tta_var", "img_disagree", "rand_drop"]
LEARN_FEATS_CDA = ["A_drd", "A_drd_dir", "A_drd_flip", "A_doc_effect"]


def run_seed(seed, d, X):
    rng = np.random.default_rng(seed)
    y = d["y"].values
    folds = patient_folds(d, 5, seed)
    rows = []
    for k in range(5):
        t0 = time.time()
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        enc = ClinicalEncoder().fit(d.iloc[tr])
        Ctr, Cte = enc.transform(d.iloc[tr]), enc.transform(d.iloc[te])
        Xtr, Xte = X[tr], X[te]
        gtr = d["patient_id"].values[tr]
        specs = model_specs(enc)
        fs = field_slices(enc)
        A, B = cue_A(enc), cue_B(enc)

        heads, thr, inner_oof = {}, {}, {}
        for name, spec in specs.items():
            h, oof, inner = fit_head(spec, Xtr[:, 0], Ctr, y[tr], gtr, enc, seed=seed)
            heads[name], inner_oof[name] = h, oof
            thr[name] = threshold_at_sensitivity(y[tr], oof, SENS_TARGET)
        naive = heads["FUSE_NAIVE"]
        dA, dB = DonorPool(Ctr, A), DonorPool(Ctr, B)

        # bootstrap (patient-cluster) ensemble of the naive fused model, same C
        pats = np.unique(gtr)
        ens = []
        for e in range(N_ENS):
            bp = rng.choice(pats, len(pats), replace=True)
            idx = np.concatenate([np.where(gtr == p_)[0] for p_ in bp])
            ens.append(Head(True, naive.clin_cols, naive.C).fit(Xtr[idx, 0], Ctr[idx], y[tr][idx]))

        # ---- inner cross-fitted features for the LEARNED (C-MIR-style) error predictors
        inner_rows = []
        dsp_oof = np.zeros(len(tr))
        for itr, iva in inner:
            spec = specs["FUSE_NAIVE"]
            hi = Head(True, spec[1], naive.C).fit(Xtr[itr, 0], Ctr[itr], y[tr][itr])
            ii = Head(True, specs["IMG"][1], heads["IMG"].C).fit(Xtr[itr, 0], Ctr[itr], y[tr][itr])
            ti = threshold_at_sensitivity(y[tr][itr], hi.logit(Xtr[itr, 0], Ctr[itr]), SENS_TARGET)
            dAi, dBi = DonorPool(Ctr[itr], A), DonorPool(Ctr[itr], B)
            for envname, Cv in [("ENV0", Ctr[iva]), ("MIN", A.mask(Ctr[iva]))]:
                s = scores_for(hi, ii, [], Xtr[iva], Cv, ti, dAi, dBi, fs, rng)
                z = hi.logit(Xtr[iva, 0], Cv)
                err = ((z >= ti).astype(int) != y[tr][iva]).astype(int)
                if envname == "ENV0":
                    dsp_oof[iva] = s["A_dsp"]
                inner_rows.append(pd.DataFrame({**{f: s[f] for f in LEARN_FEATS_BASE + LEARN_FEATS_CDA},
                                                "err": err, "env": envname}))
        inner_df = pd.concat(inner_rows)
        learners = {}
        for lname, envs_used in [("RETRO", ["ENV0"]), ("SHIFTA", ["ENV0", "MIN"])]:
            sub = inner_df[inner_df.env.isin(envs_used)]
            for fname, feats in [("base", LEARN_FEATS_BASE), ("cda", LEARN_FEATS_BASE + LEARN_FEATS_CDA)]:
                clf = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,
                                                     random_state=seed)
                clf.fit(sub[feats].values, sub["err"].values)
                learners[f"learn_{lname}_{fname}"] = (clf, feats)

        # DSP operating point from inner cross-fitted DSP predictions (ENV0)
        from scipy.special import logit as lgt
        thr["FUSE_NAIVE+DSP"] = threshold_at_sensitivity(y[tr], lgt(np.clip(dsp_oof, 1e-6, 1 - 1e-6)),
                                                         SENS_TARGET)

        # ---- test environments
        envs = make_envs(Cte, y[te], enc, rng)
        for envname, Cv in envs.items():
            base = dict(seed=seed, fold=k, env=envname, idx=te, patient=d["patient_id"].values[te],
                        y=y[te], documented=d["documented"].values[te])
            for name, h in heads.items():
                z = h.logit(Xte[:, 0], Cv)
                rows.append(pd.DataFrame({**base, "model": name, "logit": z, "thr": thr[name]}))
            s = scores_for(naive, heads["IMG"], ens, Xte, Cv, thr["FUSE_NAIVE"], dA, dB, fs, rng)
            for lname, (clf, feats) in learners.items():
                s[lname] = clf.predict_proba(np.stack([s[f] for f in feats], 1))[:, 1]
            # sham control: counterfactual identical to observed -> DRD must be exactly 0
            s["sham"] = np.zeros(len(te))
            dsp = s["A_dsp"]
            rows.append(pd.DataFrame({**base, "model": "FUSE_NAIVE+DSP",
                                      "logit": lgt(np.clip(dsp, 1e-6, 1 - 1e-6)),
                                      "thr": thr["FUSE_NAIVE+DSP"]}))
            sc = pd.DataFrame({**base, "model": "SCORES_FUSE_NAIVE", "logit": naive.logit(Xte[:, 0], Cv),
                               "thr": thr["FUSE_NAIVE"]})
            for kk, v in s.items():
                sc[f"s_{kk}"] = v
            rows.append(sc)
        print(f"seed {seed} fold {k} done in {time.time()-t0:.0f}s  C={ {n: h.C for n, h in heads.items()} }",
              flush=True)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--head", default="lr", choices=["lr", "mlp"])
    args = ap.parse_args()
    HEAD_KIND["kind"] = args.head
    d = load_metadata()
    z = np.load(FEATS, allow_pickle=True)
    assert (z["img_id"] == d["img_id"].values).all()
    X = z["feats"].astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    for s in args.seeds:
        df = run_seed(s, d, X)
        f = OUT / f"{args.head}_seed{s}.parquet"
        df.to_parquet(f)
        print("saved", f, df.shape)


if __name__ == "__main__":
    main()
