"""PAD-UFES-20 loading, clinical-feature encoding, and patient-grouped folds.

Encoding conventions (deliberately mirror common practice on this benchmark):
  * binary fields  -> two columns (is_true, is_false); missing/UNK -> both 0
  * categorical    -> one-hot; missing -> all 0
  * numeric        -> standardized with TRAIN-fold statistics; missing -> 0 (= train mean)
  * DOC indicator  -> 1 if the extended intake block is present (the "missing indicator")

Column groups
  CORE  : always recorded (age, region, 6 symptom fields)
  EXT   : extended intake block, missing jointly for 35% of records
  DOC   : documentation indicator for EXT
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "data/raw/metadata.csv"
CANCER = {"BCC", "SCC", "MEL"}

CORE_BINARY = ["itch", "grew", "hurt", "changed", "bleed", "elevation"]
CUE_B_FIELDS = ["grew", "changed"]  # held-out documentation family
EXT_BINARY = ["smoke", "drink", "pesticide", "skin_cancer_history", "cancer_history",
              "has_piped_water", "has_sewage_system"]
EXT_CATEG = ["gender", "fitspatrick", "background_father", "background_mother"]
EXT_NUM = ["diameter_1", "diameter_2"]
ANCESTRY_KEEP = ["POMERANIA", "GERMANY", "ITALY", "BRAZIL"]  # others -> OTHER, UNK -> missing


def load_metadata() -> pd.DataFrame:
    d = pd.read_csv(META)
    d["y"] = d["diagnostic"].isin(CANCER).astype(int)
    d["documented"] = d["smoke"].notna().astype(int)
    d["img_path"] = None
    return d.reset_index(drop=True)


def _bin(series: pd.Series) -> np.ndarray:
    s = series.astype(object).where(series.notna(), "NA").astype(str)
    return np.stack([(s == "True").values, (s == "False").values], 1).astype(np.float32)


@dataclass
class ClinicalEncoder:
    """Fit on a training fold only (age / diameter standardization)."""
    regions: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    names: list = field(default_factory=list)
    groups: dict = field(default_factory=dict)  # name -> column indices

    def fit(self, d: pd.DataFrame) -> "ClinicalEncoder":
        self.regions = sorted(d["region"].astype(str).unique())
        self.stats["age"] = (d["age"].mean(), d["age"].std())
        for c in EXT_NUM:
            v = d[c].dropna()
            self.stats[c] = (v.mean(), v.std())
        self.transform(d)  # populate names/groups
        return self

    def transform(self, d: pd.DataFrame) -> np.ndarray:
        cols, names, groups = [], [], {"core": [], "cue_b": [], "ext": [], "doc": []}

        def add(block, nm, grp):
            start = sum(c.shape[1] for c in cols)
            cols.append(block)
            names.extend(nm)
            groups[grp].extend(range(start, start + block.shape[1]))
            return start

        m, s = self.stats["age"]
        add(((d["age"].values - m) / s)[:, None].astype(np.float32), ["age"], "core")
        reg = d["region"].astype(str).values
        add(np.stack([(reg == r) for r in self.regions], 1).astype(np.float32),
            [f"region={r}" for r in self.regions], "core")
        for c in CORE_BINARY:
            st = add(_bin(d[c]), [f"{c}=T", f"{c}=F"], "core")
            if c in CUE_B_FIELDS:
                groups["cue_b"].extend([st, st + 1])
        for c in EXT_BINARY:
            add(_bin(d[c]), [f"{c}=T", f"{c}=F"], "ext")
        g = d["gender"].fillna("NA").astype(str).values
        add(np.stack([g == "MALE", g == "FEMALE"], 1).astype(np.float32), ["male", "female"], "ext")
        f = d["fitspatrick"].values
        add(np.stack([f == k for k in range(1, 7)], 1).astype(np.float32),
            [f"fitz={k}" for k in range(1, 7)], "ext")
        for c in ["background_father", "background_mother"]:
            # NB: explicit isna() -- pandas>=3 keeps NaN as missing under astype(str)
            known = (d[c].notna() & (d[c].astype(str) != "UNK")).values
            v = d[c].fillna("UNK").astype(str).values
            oh = [v == a for a in ANCESTRY_KEEP] + [known & ~np.isin(v, ANCESTRY_KEEP)]
            add(np.stack(oh, 1).astype(np.float32), [f"{c}={a}" for a in ANCESTRY_KEEP + ["OTHER"]], "ext")
        for c in EXT_NUM:
            m, s = self.stats[c]
            v = ((d[c].values - m) / s)
            add(np.nan_to_num(v, nan=0.0)[:, None].astype(np.float32), [c], "ext")
        add(d["documented"].values[:, None].astype(np.float32), ["DOC"], "doc")
        self.names, self.groups = names, {k: np.array(v, int) for k, v in groups.items()}
        return np.concatenate(cols, 1)


def mask_extended(C: np.ndarray, enc: ClinicalEncoder) -> np.ndarray:
    """Valid documentation intervention: documented -> undocumented (remove EXT + DOC)."""
    C = C.copy()
    C[:, enc.groups["ext"]] = 0.0
    C[:, enc.groups["doc"]] = 0.0
    return C


def mask_cue_b(C: np.ndarray, enc: ClinicalEncoder) -> np.ndarray:
    """Valid intervention (held-out family): 'grew'/'changed' recorded as UNK."""
    C = C.copy()
    C[:, enc.groups["cue_b"]] = 0.0
    return C


def patient_folds(d: pd.DataFrame, n_splits=5, seed=0) -> np.ndarray:
    """Outer fold id per image; all images of a patient share a fold."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(d), -1)
    for k, (_, te) in enumerate(sgkf.split(d, d["y"], groups=d["patient_id"])):
        fold[te] = k
    return fold
