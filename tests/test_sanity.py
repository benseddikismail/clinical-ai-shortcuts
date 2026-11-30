"""Sanity tests required by the design: grouping, valid interventions, sham, label isolation.
run: .venv/bin/python -m pytest -q tests/   (or: .venv/bin/python tests/test_sanity.py)"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cda.data import load_metadata, ClinicalEncoder, patient_folds
from src.cda.core import Head, DonorPool, cue_A, cue_B, cda_scores, cf_states

d = load_metadata()
enc = ClinicalEncoder().fit(d)
C = enc.transform(d)
rng = np.random.default_rng(0)


def test_patient_grouping():
    for seed in range(3):
        f = patient_folds(d, 5, seed)
        assert (d.assign(f=f).groupby("patient_id").f.nunique() == 1).all()


def test_documentation_cue_matches_raw_missingness():
    assert (cue_A(enc).documented(C) == (d.documented.values == 1)).all()


def test_masking_only_touches_cue_columns():
    for cue in (cue_A(enc), cue_B(enc)):
        M = cue.mask(C)
        other = np.setdiff1d(np.arange(C.shape[1]), cue.cols)
        assert np.array_equal(M[:, other], C[:, other])
        assert not cue.documented(M).any()


def test_counterfactual_keeps_non_cue_content_and_flips_state():
    A = cue_A(enc)
    donors = DonorPool(C[:1500], A, K=5)
    cf, _, _ = cf_states(C[1500:], donors)
    other = np.setdiff1d(np.arange(C.shape[1]), A.cols)
    assert all(np.array_equal(c[:, other], C[1500:][:, other]) for c in cf)
    assert all((A.documented(c) != A.documented(C[1500:])).all() for c in cf)


def test_sham_counterfactual_gives_zero_drd():
    X = rng.normal(size=(len(C), 32)).astype(np.float32)
    A = cue_A(enc)
    h = Head(True, np.arange(C.shape[1]), 0.1, n_pc=16).fit(X[:1500], C[:1500], d.y.values[:1500])

    class Sham(DonorPool):  # counterfactual := observed state
        def complete(self, Cl):
            return np.repeat(Cl[None], self.K, 0)
    s = Sham(C[:1500], A, K=3)
    undoc = ~A.documented(C[1500:])
    out = cda_scores(h, X[1500:], C[1500:], s, 0.0)
    assert np.allclose(out["drd"][undoc], 0) and np.allclose(out["drd_flip"][undoc], 0)


def test_donor_matching_never_uses_label_or_cue():
    A, B = cue_A(enc), cue_B(enc)
    assert not np.intersect1d(A.match, A.cols).size and not np.intersect1d(B.match, B.cols).size
    assert "y" not in enc.names and "biopsed" not in " ".join(enc.names)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("PASS", k)
