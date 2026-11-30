"""Models, documentation interventions, CDA scores (DRD / DSP), and baseline failure scores.

Terminology
-----------
obs state     : the clinical matrix C as observed in a given environment
cf states     : counterfactual documentation states of the same patient
                 - documented in obs  -> masked (valid removal of recorded info)
                 - undocumented in obs -> K hot-deck donor blocks from TRAINING patients
                   matched on CORE fields only (no label, no image)
DRD           : decision reliance on documentation (flip fraction; continuous version
                 = mean |logit change| / |logit margin to threshold|)
DSP           : documentation-standardized prediction = E_{r ~ pi_ref}[ f(x, c, r) ]
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.special import expit, logit as _logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import log_loss
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from scipy.special import logit as _lgt

HEAD_KIND = {"kind": "lr"}  # global switch set by the experiment script ("lr" | "mlp")
GRIDS = {"lr": (0.003, 0.01, 0.03, 0.1, 0.3, 1.0), "mlp": (0.03, 0.1, 0.3, 1.0, 3.0)}

from .data import ClinicalEncoder, mask_extended


# --------------------------------------------------------------------------- heads
@dataclass
class Head:
    """Logistic-regression head on [standardized image features | selected clinical cols]."""
    use_img: bool
    clin_cols: np.ndarray
    C: float = 0.1
    n_pc: int = 256
    pca: PCA | None = None
    sd: np.ndarray | None = None
    lr: LogisticRegression | None = None

    def _X(self, Ximg, Cl):
        parts = []
        if self.use_img:
            parts.append(self.pca.transform(Ximg) / self.sd)
        if len(self.clin_cols):
            parts.append(Cl[:, self.clin_cols])
        return np.concatenate(parts, 1)

    def fit(self, Ximg, Cl, y, w=None):
        if self.use_img:
            self.pca = PCA(self.n_pc, random_state=0).fit(Ximg)
            self.sd = self.pca.transform(Ximg).std(0) + 1e-6
        if HEAD_KIND["kind"] == "mlp":  # C is used as the L2 penalty alpha for the MLP
            self.lr = MLPClassifier((128,), alpha=self.C, max_iter=300, early_stopping=False,
                                    learning_rate_init=1e-3, random_state=0)
        else:
            self.lr = LogisticRegression(C=self.C, max_iter=3000)
        self.lr.fit(self._X(Ximg, Cl), y, sample_weight=w)
        return self

    def logit(self, Ximg, Cl):
        X = self._X(Ximg, Cl)
        if HEAD_KIND["kind"] == "mlp":
            return _lgt(np.clip(self.lr.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7))
        return self.lr.decision_function(X)

    def proba(self, Ximg, Cl):
        return expit(self.logit(Ximg, Cl))


def dda_augment(Ximg, Cl, y, enc: ClinicalEncoder):
    """Documentation-decorrelating augmentation (exact expected-risk form).

    Each documented record i of class y is split into a documented copy with weight
    (1 - a_y) and a masked copy with weight a_y, with a_y chosen so that the weighted
    P(documented | y) is equal across classes (= the smaller natural rate).
    """
    doc = Cl[:, enc.groups["doc"][0]] > 0.5
    f = np.array([doc[y == k].mean() for k in (0, 1)])
    q = f.min()
    a = 1 - q / np.maximum(f, 1e-9)
    w = np.ones(len(y))
    w[doc] = 1 - a[y[doc]]
    Cm = mask_extended(Cl[doc], enc)
    Xa = np.concatenate([Ximg, Ximg[doc]])
    Ca = np.concatenate([Cl, Cm])
    ya = np.concatenate([y, y[doc]])
    wa = np.concatenate([w, a[y[doc]]])
    keep = wa > 0
    return Xa[keep], Ca[keep], ya[keep], wa[keep]


def fit_head(spec, Ximg, Cl, y, groups, enc, Cgrid=None, seed=0):
    """Tune C by inner patient-grouped CV (log loss), return fitted head + inner OOF logits."""
    use_img, cols, dda = spec
    Cgrid = Cgrid or GRIDS[HEAD_KIND["kind"]]
    inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Cl, y, groups))
    best, best_oof = None, None
    for Creg in Cgrid:
        oof = np.zeros(len(y))
        for tr, va in inner:
            Xt, Ct, yt, wt = Ximg[tr], Cl[tr], y[tr], None
            if dda:
                Xt, Ct, yt, wt = dda_augment(Xt, Ct, yt, enc)
            h = Head(use_img, cols, Creg).fit(Xt, Ct, yt, wt)
            oof[va] = h.logit(Ximg[va], Cl[va])
        ll = log_loss(y, expit(oof))
        if best is None or ll < best[0]:
            best, best_oof = (ll, Creg), oof
    Xt, Ct, yt, wt = (dda_augment(Ximg, Cl, y, enc) if dda else (Ximg, Cl, y, None))
    head = Head(use_img, cols, best[1]).fit(Xt, Ct, yt, wt)
    return head, best_oof, inner


def threshold_at_sensitivity(y, score, target=0.90):
    """Largest threshold whose sensitivity >= target (chosen on training-fold OOF)."""
    s = np.sort(score[y == 1])
    k = int(np.floor((1 - target) * len(s)))
    return s[k] - 1e-9


# --------------------------------------------------------------------------- cues
@dataclass
class Cue:
    """A documentation cue: a set of encoded columns whose *presence* is a process signal.

    cols      : encoded columns removed by the 'undocumented' intervention
    match     : columns used to match hot-deck donors (never the cue itself, never label/image)
    """
    name: str
    cols: np.ndarray
    match: np.ndarray

    def documented(self, Cl):
        return np.abs(Cl[:, self.cols]).sum(1) > 0

    def mask(self, Cl):
        Cl = Cl.copy()
        Cl[:, self.cols] = 0.0
        return Cl


def cue_A(enc: ClinicalEncoder):
    return Cue("A_intake_block", np.concatenate([enc.groups["ext"], enc.groups["doc"]]),
               enc.groups["core"])


def cue_B(enc: ClinicalEncoder):
    core = enc.groups["core"]
    return Cue("B_symptom_history", enc.groups["cue_b"], np.setdiff1d(core, enc.groups["cue_b"]))


class DonorPool:
    """Hot-deck donors: TRAINING patients documented for this cue, matched on cue.match."""

    def __init__(self, Cl_train, cue: Cue, K=10):
        self.cue, self.K = cue, K
        self.pool = Cl_train[cue.documented(Cl_train)]
        self.nn = NearestNeighbors(n_neighbors=K).fit(self.pool[:, cue.match])

    def complete(self, Cl):
        """[K, N, P] counterfactual 'documented' versions of each row (donor values for cue cols)."""
        idx = self.nn.kneighbors(Cl[:, self.cue.match], return_distance=False)
        out = np.repeat(Cl[None], self.K, 0)
        for k in range(self.K):
            out[k][:, self.cue.cols] = self.pool[idx[:, k]][:, self.cue.cols]
        return out


# --------------------------------------------------------------------------- CDA
def cf_states(Cl, donors: DonorPool):
    """Counterfactual documentation states relative to the observed state."""
    cue = donors.cue
    doc = cue.documented(Cl)
    undoc_version = cue.mask(Cl)                                       # [N,P]
    completed = donors.complete(Cl)                                    # [K,N,P]
    doc_versions = np.where(doc[None, :, None], Cl[None], completed)   # real values if documented
    cf = np.where(doc[None, :, None], undoc_version[None], completed)  # the *other* state
    return cf, doc_versions, undoc_version


def cda_scores(head: Head, Ximg, Cl, donors: DonorPool, t_logit, rho=0.5):
    """DRD (flip fraction + continuous margin-normalized version) and DSP."""
    z_obs = head.logit(Ximg, Cl)
    cf, docv, undocv = cf_states(Cl, donors)
    z_cf = np.stack([head.logit(Ximg, c) for c in cf])                # [K,N]
    flip = (np.sign(z_cf - t_logit) != np.sign(z_obs - t_logit)[None]).mean(0)
    eff = np.abs(z_cf - z_obs[None]).mean(0)
    margin = np.abs(z_obs - t_logit) + 1e-3
    drd = eff / margin
    # directional: only movement TOWARD the other side of the decision threshold counts
    toward = np.maximum(-np.sign(z_obs - t_logit)[None] * (z_cf - z_obs[None]), 0).mean(0)
    drd_dir = toward / margin
    p_doc = expit(np.stack([head.logit(Ximg, c) for c in docv])).mean(0)
    p_und = head.proba(Ximg, undocv)
    dsp = rho * p_doc + (1 - rho) * p_und
    return dict(drd_flip=flip, drd=drd, drd_dir=drd_dir, doc_effect=eff, dsp=dsp, p_doc=p_doc, p_und=p_und)


# --------------------------------------------------------------------------- baselines
def baseline_scores(head, Ximg_views, Cl, img_head, ens_heads, t_logit, rng, n_drop=20, p_drop=0.3,
                    field_slices=None):
    """Higher = more suspicious.  Ximg_views: [N, V, D] (view 0 = identity)."""
    X0 = Ximg_views[:, 0]
    z = head.logit(X0, Cl)
    p = expit(z)
    out = {}
    out["neg_conf"] = -np.abs(z - t_logit)                     # MSP / margin (binary)
    out["entropy"] = -(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12))
    zt = np.stack([head.logit(Ximg_views[:, v], Cl) for v in range(Ximg_views.shape[1])])
    out["tta_var"] = zt.var(0)
    out["tta_flip"] = (np.sign(zt - t_logit) != np.sign(z - t_logit)[None]).mean(0)
    if ens_heads:
        ze = np.stack([h.logit(X0, Cl) for h in ens_heads])
        out["ens_var"] = ze.var(0)
    if img_head is not None:
        out["img_disagree"] = np.abs(p - img_head.proba(X0, Cl))
    # untargeted intervention: random field dropout on ALL clinical fields
    if field_slices is not None:
        diffs = []
        for _ in range(n_drop):
            Cd = Cl.copy()
            for sl in field_slices:
                drop = rng.random(len(Cl)) < p_drop
                Cd[np.ix_(drop, sl)] = 0.0
            diffs.append(np.abs(head.logit(X0, Cd) - z))
        out["rand_drop"] = np.mean(diffs, 0)
    return out


def field_slices(enc: ClinicalEncoder):
    """Group encoded columns by source field (for untargeted field dropout)."""
    import re
    fields = {}
    for j, nm in enumerate(enc.names):
        base = re.split(r"[=]", nm)[0]
        if base.startswith("region"):
            base = "region"
        fields.setdefault(base, []).append(j)
    return [np.array(v) for k, v in fields.items() if k != "age"]


# --------------------------------------------------------------------------- metrics
def selective_metrics(score, err, fn, coverages=(0.7, 0.8, 0.9)):
    """score: higher = abstain first. err: 0/1 errors. fn: 0/1 false negatives."""
    order = np.argsort(score, kind="stable")  # accept low-score cases first
    e = err[order]
    n = len(e)
    risk = np.cumsum(e) / np.arange(1, n + 1)
    out = {"aurc": risk.mean()}
    for c in coverages:
        k = int(round(c * n))
        acc = order[:k]
        out[f"risk@{c}"] = err[acc].mean()
        out[f"fn_captured@{c}"] = 1 - fn[acc].sum() / max(fn.sum(), 1)  # share of FNs abstained
        out[f"err_captured@{c}"] = 1 - err[acc].sum() / max(err.sum(), 1)
    return out
