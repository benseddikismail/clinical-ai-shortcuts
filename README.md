# Confident for the Wrong Reasons

**Detecting and neutralising care-process shortcuts in multimodal clinical AI with Counterfactual Documentation Auditing (CDA)**

> **Status:** preliminary results on PAD-UFES-20. All numbers in this README are computed from saved per-patient outputs in [`results/`](results/) and can be reproduced with the commands in [Reproducing the results](#reproducing-the-results).

---

## TL;DR

* **A shortcut in a standard benchmark.** PAD-UFES-20 is the reference benchmark for fusing skin-lesion images with clinical metadata. In it, **whether the extended intake form was filled in almost decides the label.** The form is missing for 804 of 2,298 images, and **0 of those 804 are cancer**. When the form is present, 73% are cancer.
* **About 37% of the "metadata gain" is this shortcut.** A standard fused model reproduces the literature's headline gain of **+10.4 balanced-accuracy points** over image-only. Of that, about 3.8 points come only from *whether* the form exists. On patients whose form *was* completed, the extra fields slightly hurt (AUROC −0.013).
* **Deployment breaks it.** In a clinic that does not use the long intake form, the fused model's **cancer sensitivity falls from 0.90 to 0.25**: about 821 missed cancers instead of about 104.
* **The errors are confident.** "Abstain when uncertain" selective prediction, deep ensembles and test-time augmentation do not catch them.
* **What I propose: Counterfactual Documentation Auditing (CDA).** I query the already-trained model on *valid* alternative documentation states of the *same* patient. This gives:
  * **DRD-dir**, a label-free, per-patient flag for decisions that hinge on the paperwork. Under documentation shift it is the best error detector I tested: AUROC **0.90 vs 0.78** for confidence.
  * **DSP**, a documentation-standardized prediction that makes the model **invariant to the documentation workflow without retraining**. Worst-case missed cancers among answered cases fall from **561 to 60**.
* **Limits, reported in full below.** Reliance is not the same as harm when nothing has shifted. Neither tool transfers to a second, held-out cue. DSP has a cost when nothing shifts.

---

## Table of contents

1. [Motivation](#1-motivation)
2. [The data finding](#2-the-data-finding)
3. [Method: Counterfactual Documentation Auditing](#3-method-counterfactual-documentation-auditing)
4. [Experimental design](#4-experimental-design)
5. [Results](#5-results)
6. [What is and is not established](#6-what-is-and-is-not-established)
7. [Future work](#7-future-work)
8. [Repository structure](#8-repository-structure)
9. [Reproducing the results](#9-reproducing-the-results)
10. [References](#10-references)

---

## 1. Motivation

The project grew out of a set of open questions in recent work on clinical AI reliability, mostly from the Wiens and Sjoding groups at Michigan.

| Prior work | What it established | What it leaves open |
|---|---|---|
| Jabbour et al., JAMIA 2022: chest X-ray + EHR fusion for acute respiratory failure | Fusing images with the record improves diagnosis on average | Is part of the EHR gain a *care-process* signal rather than patient state? |
| Jabbour et al., MLHC 2020; Wang et al., NeurIPS 2022 (shortcuts) | Image models exploit shortcuts; known shortcuts can be prevented at training time | Shortcuts that live in the *record* modality; post-hoc tools for models that cannot be retrained |
| Jabbour et al., JAMA 2023: systematically biased AI | Biased AI lowers clinician accuracy, and explanations do not rescue them | What signal *would* warn the clinician on a given case? |
| Jabbour et al., arXiv 2025: limits of selective AI prediction | Abstaining when uncertain reduces harm, but it increases missed diagnoses | **What should trigger abstention?** |
| Jabbour et al., ECCV 2024: DEPICT | Global importance from *valid* interventions | Reliance ≠ harm; predicting harm *per case* is open |
| Kamran et al., NEJM AI 2024: Epic Sepsis Model | The model picks up clinician suspicion already written in the record | The same mechanism in multimodal models, and a per-case remedy |

**The gap.** A multimodal model can be **confidently wrong because of how the chart was documented**. Uncertainty-based abstention is structurally blind to this failure mode.

**Why I changed the original plan.** The project started as a proposal (*C-MIR*, [docs/CMIR_Multimodal_Reliability_Proposal.md](docs/CMIR_Multimodal_Reliability_Proposal.md)) to *inject* artificial frames and record tokens as shortcuts. While auditing PAD-UFES-20, the dataset that proposal chose, I found a **real, naturally occurring** shortcut. That is stronger evidence and a finding in its own right. I kept the proposal's rigor:
* patient-grouped cross-fitting;
* the "with vs. without intervention features" ablation;
* a held-out intervention family;
* a sham control;
* explicit statements of what is identified.

The full positioning and design rationale are in [docs/RESEARCH_DESIGN.md](docs/RESEARCH_DESIGN.md). It was written *before* the experiments and left unchanged as a record of the predictions.

---

## 2. The data finding

![Documentation shortcut](results/figures/fig1_documentation_shortcut.png)

| Intake form | Images | Cancer (BCC/SCC/MEL) | Diagnoses present |
|---|---|---|---|
| Missing | 804 | **0 (0%)** | ACK 447, SEK 188, NEV 169 |
| Completed | 1,494 | 1,089 (73%) | all six |

* **The missing fields go missing together:** smoking, drinking, pesticide exposure, sex, skin-cancer history, cancer history, water/sewage, Fitzpatrick type, parents' ancestry, and both lesion diameters.
* **It is a workflow property.** Missingness is constant within a patient, so it reflects the visit, not the photo. The most plausible mechanism is that lesions sent for biopsy received the full workup.
* **`biopsed` is a perfect leak.** Every cancer was biopsied, so this field is excluded from every model.
* **A second, weaker cue.** "grew"/"changed" recorded as UNK is 88% cancer, vs 67% otherwise. I hold it out to test transfer.
* **No acquisition confound.** Image resolution does not predict the label (AUROC 0.50).

**Why this matters for the literature.** Recent PAD-UFES-20 fusion papers encode missing metadata as all-zero blocks. They report metadata gains of +8 to +15 balanced-accuracy points, e.g. 67.0 → 77.2 and 0.673 → 0.821. The comparable gain on ISIC-2019 is about +2. None of the papers I checked analyses missingness against the label. My search was not exhaustive, so I describe the finding as *apparently unreported*.

The data source and checksums are documented in [docs/DATA.md](docs/DATA.md).

---

## 3. Method: Counterfactual Documentation Auditing

**Setup.** A trained model `f(x, c, r)` sees an image `x`, clinical values `c`, and, implicitly, a documentation state `r`: which parts of the chart were filled in. I assume the model **cannot be retrained** (think of a vendor model), but it can be queried.

**Core idea: intervene on the paperwork, not on the patient.** For each patient I ask the model: *"What would you say if this same patient, with the same photo and the same symptoms, had been documented differently?"*

Two kinds of counterfactual are used:

1. **Remove what was recorded** (documented → undocumented). **Always valid**, because information is only deleted. This is exactly what a clinic without the long form would see. A unit test checks that a masked record is identical to a naturally undocumented one.
2. **Fill in what was not recorded** (undocumented → documented). **Approximately valid.** The whole intake block is copied from one of the 10 most similar **training** patients, matched only on always-recorded fields (age, body site, symptoms). This is classic *hot-deck* imputation. Donor blocks are real, internally coherent records. The test patient's label and image are never used.

From these queries I compute three things.

### DRD-dir: Decision Reliance on Documentation (directional)

```
DRD-dir = mean movement of the logit TOWARD the other side of the decision threshold
          ----------------------------------------------------------------------------
                         current distance of the logit to the threshold
```

A value above 1 means "a different documentation state would flip this decision."

*Intuition.* A cancer patient seen without the intake form gets a confident "benign". Confidence calls this safe. DRD-dir asks: *"had the form been filled in, would you still say benign?"* The answer is no, so the case is flagged. A confident call that rests on the **image** survives every documentation state and gets DRD-dir ≈ 0.

### DSP: Documentation-Standardized Prediction

```
DSP = ρ · f(patient, documented) + (1 − ρ) · f(patient, undocumented),   ρ = 0.5
```

This is the model's answer *as if every patient went through the same documentation process*: a do-intervention on the documentation process.
* It is invariant to the observed documentation state by construction.
* It still uses real intake values when they exist.
* It needs **no retraining**.
* The choice of ρ barely matters: AUROC is 0.911–0.912 for every ρ in {0, 0.25, 0.5, 0.75, 1}.

### CDA features for a learned reliability model

A small gradient-boosted classifier predicts "will the model be wrong here?" Its inputs are:
* confidence;
* TTA variance;
* image–fusion disagreement;
* random-dropout sensitivity;
* **± the CDA features** (this is the ablation).

It is trained on training-fold, cross-fitted data, in two versions:
* on retrospective data only;
* with an added *simulated* documentation shift, built from training data by valid masking.

### Sham control

A counterfactual identical to the observed state must give DRD = 0. This is verified in [`tests/test_sanity.py`](tests/test_sanity.py).

---

## 4. Experimental design

| Component | Choice |
|---|---|
| Endpoint | Cancer (BCC/SCC/MEL) vs not (ACK/NEV/SEK) |
| Operating point | Threshold fixed on training-fold out-of-fold predictions at **sensitivity 0.90** (a pre-specified screening threshold) |
| Image representation | Frozen **DINOv2 ViT-B/14**, 6 diagnosis-preserving views (flips and rotations) passed through the encoder |
| Heads | L2 logistic regression, with PCA-256 on image features fit inside each training fold. MLP head as a robustness check |
| Splits | 5 outer folds **grouped by patient** × 3 split seeds. All tuning, thresholds, donor pools and error models are fit inside training folds |
| Statistics | **Patient-cluster bootstrap** (1,000 resamples) for paired differences |
| Sanity tests | Patient grouping; masking touches only cue columns; sham ⇒ DRD = 0; donors never see labels |

**Models compared.**

| Model | Inputs | Notes |
|---|---|---|
| `IMG` | image | unimodal comparator |
| `CORE_TAB` / `FULL_TAB` | always-recorded fields / all fields + missing indicator | tabular comparators |
| `FUSE_CORE` | image + always-recorded fields | retrained, "process-blind" |
| **`FUSE_NAIVE`** | image + all fields + missing indicator | standard practice |
| `FUSE_NAIVE+DSP` | `FUSE_NAIVE` queried under the reference documentation policy | **no retraining** |
| `FUSE_DDA` | as naive, retrained with documentation-decorrelating reweighting | requires knowing the cue |

**Deployment environments.** These are built on test folds only, by *valid* masking.

| Environment | Description |
|---|---|
| `ENV0` | as collected |
| `RAND50` | half of the forms randomly not filled in |
| `REV` | reversed process: cancers more often skip the form |
| `MIN` | minimal-intake clinic: nobody gets the long form |
| `CUEB` | held-out cue: "grew"/"changed" unknown for everyone |
| `MIN+CUEB` | both |

**Failure-detection baselines:**
* maximum-probability confidence and entropy;
* 10-member patient-bootstrap ensemble variance;
* TTA variance;
* image–fusion disagreement;
* untargeted random field dropout;
* learned error models with and without CDA features.

---

## 5. Results

### 5.1 How much of the metadata gain is real?

| Paired comparison (patient bootstrap) | ΔAUROC [95% CI] | ΔBalanced accuracy [95% CI] |
|---|---|---|
| Standard fusion − image only, as collected | +0.077 [+0.065, +0.089] | **+0.104** [+0.087, +0.121] |
| Core-fields fusion − image only (genuine clinical value) | +0.053 [+0.045, +0.063] | +0.067 [+0.052, +0.082] |
| Standard − core-fields fusion, as collected | +0.023 [+0.017, +0.030] | +0.038 [+0.026, +0.051] |
| Standard − core-fields fusion, **documented patients only** | **−0.013** [−0.022, −0.005] | −0.016 [−0.035, +0.003] |
| Standard fusion − image only, **minimal-intake clinic** | +0.034 [+0.022, +0.045] | **−0.168** [−0.189, −0.146] |

**How to read this table.**
* Clinical data genuinely help: age, body site and symptoms add about 6.7 points.
* The extra intake block adds about 3.8 points only through its **presence**. Among patients who actually have it, it adds nothing.
* **About 37% of the headline gain is a documentation artifact.**

As with clinician-suspicion leakage in sepsis models, the shortcut "works" in the original clinic only because a clinician had *already decided* to work the lesion up. An AI that echoes that decision adds no information at the moment it is needed.

### 5.2 Deploying under a different documentation workflow

![Environments](results/figures/fig2_environments.png)
*Mean over 3 seeds. In the left panel, the image-only, core-fusion and DSP lines coincide at sensitivity 0.90.*

| Model | Sens. as collected | Sens. minimal-intake | Missed cancers (of 1,089), minimal-intake | Bal. acc. as collected | Bal. acc. minimal-intake | Bal. acc. reversed |
|---|---|---|---|---|---|---|
| Image only | 0.90 | 0.90 | 112 | 0.784 | 0.784 | 0.784 |
| `FUSE_CORE` (retrained, process-blind) | 0.90 | 0.90 | 112 | 0.852 | 0.852 | 0.852 |
| **`FUSE_NAIVE`** (standard) | 0.90 | **0.25** | **821** | **0.888** | 0.619 | 0.636 |
| **`FUSE_NAIVE + DSP`** (no retraining) | 0.90 | **0.90** | **110** | 0.822 | **0.820** | **0.822** |
| `FUSE_DDA` (retrained, reweighting) | 0.89 | 0.94 | 70 | 0.830 | 0.830 | 0.844 |

* **DSP vs naive, paired bootstrap:**

  | Environment | ΔSensitivity [95% CI] | ΔBalanced accuracy [95% CI] |
  |---|---|---|
  | Minimal-intake | **+0.645** [+0.615, +0.675] | **+0.197** [+0.178, +0.217] |
  | Reversed process | +0.509 | +0.178 |
  | Random documentation | +0.310 | +0.060 |

* **Costs.**
  * As collected, DSP is −0.069 balanced accuracy below the *shortcut-inflated* naive model.
  * Under shift, it is −0.038 below the retrained process-blind model.

  DSP recovers about 85% of the gap without retraining. **If retraining is possible, dropping the process-dependent block is best. CDA is the tool for when it is not**, or for auditing which fields are process-dependent in the first place.

### 5.3 Can selective prediction catch the harmful errors?

![Risk-coverage](results/figures/fig3_risk_coverage.png)

The table gives error-detection AUROC for the standard fused model: how well each score ranks the model's own errors first. Values are means of 3 seeds.

| Score | As collected | Minimal-intake | Reversed | Random-doc | Held-out cue B | Min + B |
|---|---|---|---|---|---|---|
| Confidence (MSP) | **0.844** | 0.781 | 0.738 | 0.782 | 0.795 | 0.727 |
| Deep-ensemble variance | 0.548 | 0.457 | 0.469 | 0.482 | 0.548 | 0.465 |
| TTA variance | 0.551 | 0.468 | 0.479 | 0.491 | 0.530 | 0.486 |
| Image–fusion disagreement | 0.602 | 0.781 | 0.780 | 0.762 | 0.662 | 0.780 |
| Random field dropout (untargeted) | 0.535 | 0.274 | 0.300 | 0.292 | 0.606 | 0.427 |
| Learned, retrospective, no CDA | 0.840 | 0.659 | 0.601 | 0.635 | **0.803** | 0.641 |
| **DRD-dir** (label-free) | 0.539 | **0.901** | **0.888** | 0.775 | 0.652 | **0.849** |
| **DRD-dir ∨ confidence** (label-free) | 0.833 | 0.804 | 0.781 | 0.796 | 0.796 | 0.759 |
| Learned, simulated shift, no CDA | 0.780 | 0.844 | 0.827 | 0.851 | 0.611 | 0.776 |
| **Learned, simulated shift, + CDA** | 0.769 | **0.901** | 0.864 | **0.879** | 0.555 | 0.845 |

**Takeaways.**

1. **Uncertainty-based abstention is blind to documentation-shortcut errors.**
   * Among *confident* predictions, confidence ranks errors below correct cases (confident-error AUROC 0.32–0.36).
   * Ensembles and TTA sit at or below chance, because all members share the shortcut.
   * At 80% coverage under minimal intake, confidence-based abstention lets through **561 missed cancers**.
2. **Targeted beats untargeted.** Randomly dropping clinical fields is *worse than chance*. What matters is intervening on the specific process variable.
3. **DRD-dir is the strongest detector under documentation shift.**

   | Environment | vs confidence [95% CI] | vs image–fusion disagreement [95% CI] |
   |---|---|---|
   | Minimal-intake | +0.120 [+0.099, +0.140] | +0.122 [+0.102, +0.142] |
   | Reversed process | +0.153 [+0.131, +0.175] | +0.107 [+0.085, +0.131] |

4. **Reliance ≠ harm.** With no shift, DRD-dir is poor (0.539). The model relies on documentation, but documentation is still informative, so the reliance is harmless. **Harm = reliance × process shift.** DRD measures only the first factor.
5. **The label-free combination (DRD-dir ∨ confidence) is a safe compromise.**
   * It is significantly better than confidence under every documentation shift: +0.022 to +0.043.
   * It ties on cue B.
   * It costs a little with no shift: −0.012 [−0.020, −0.004].
6. **Intervention features add information, but only for the shift they were trained on.**
   * Adding CDA features to the shift-trained estimator helps under every documentation shift (+0.025 to +0.075, all CIs exclude 0).
   * It is neutral with no shift.
   * It **hurts on the held-out cue**: −0.054 [−0.070, −0.036].
7. **Shortcut failures cannot be learned from data in which the shortcut works.** Retrospectively trained error models collapse under shift (0.60–0.66). This is a warning for "learn-to-defer" approaches in clinical AI.

![CDA ablation](results/figures/fig4_cda_ablation.png)

### 5.4 Deployment pipelines: worst-case missed cancers

The table gives missed cancers among answered cases at 80% coverage (1,089 cancers in total; mean of 3 seeds).

| Pipeline | As collected | Random-doc | Reversed | Minimal-intake | **Worst case** |
|---|---|---|---|---|---|
| Naive + confidence abstention (status quo) | **25** | 281 | 487 | 561 | 561 |
| Naive + DRD-dir abstention | 104 | 234 | 362 | 416 | 416 |
| Naive + learned (shift-A, +CDA) abstention | 14 | 125 | 256 | 409 | 409 |
| **DSP + confidence abstention** (training-free) | 57 | 58 | 60 | 59 | **60** |

DSP makes the model's behaviour **the same under every documentation workflow** for this cue. That is a 9-fold reduction in worst-case missed cancers, at the price of 32 extra misses when nothing shifts.

### 5.5 Robustness: nonlinear (MLP) head

I replaced every logistic-regression head with a one-hidden-layer MLP (seed 0). **Every qualitative finding replicates:**

* **Shortcut collapse.** Naive sensitivity is 0.91 as collected and 0.31 under minimal intake.
* **DSP invariance.** Sensitivity is 0.91–0.92 in every documentation environment.
* **Error detection.**

  | Score | Minimal-intake | Reversed | As collected |
  |---|---|---|---|
  | DRD-dir | **0.891** | **0.885** | 0.556 |
  | Confidence | 0.778 | 0.743 | — |

* **Worst-case missed cancers at 80% coverage.** Naive + confidence: 510. DSP + confidence: **55**.

The full tables are in [`results/tables/mlp/`](results/tables/mlp/).

---

## 6. What is and is not established

**Established on this dataset.**
1. A near-deterministic documentation shortcut exists in the reference multimodal dermatology benchmark and explains about 37% of the standard metadata gain.
2. A documentation-workflow shift breaks standard fused models in a confident, hard-to-detect way that uncertainty-based abstention, ensembles and TTA do not catch.
3. Valid documentation interventions detect these failures (DRD-dir) and neutralise them without retraining (DSP).

**Limitations.**
* **Single dataset, single centre.** Shifts are *simulated* by valid masking. They are realistic workflows, not observed new sites.
* **Reliance ≠ harm.** DRD-dir cannot tell whether the documentation process has changed, so it should not be used alone as an abstention trigger when nothing has shifted.
* **Held-out cue.** Neither DRD-A nor the learned estimator transfers to cue B. Cue B is also weak: it barely hurts the naive model.
* **DSP is fragile to the other cue.** Under the cue-B shift, DSP drops to 0.724 balanced accuracy. The reason: donors are matched on core fields that include the shifted fields, so the shift propagates through donor selection.
* **Hot-deck completion is an approximation.** Donor values are plausible, not the patient's truth.
* **Frozen encoder; linear and shallow heads.** With a linear head, DRD-dir's advantage over confidence comes mostly from *direction*. Fine-tuned, end-to-end models are untested.
* **Label process.** Labels mix biopsy-proven and consensus diagnoses. No claims are made about clinician behaviour or patient outcomes.

**A bug, on record.** pandas ≥ 3 keeps NaN as missing under `astype(str)`. In the first run, undocumented patients' ancestry was therefore encoded as "OTHER", so masked and naturally undocumented records differed slightly. A sanity test caught it, and all results above use the corrected encoding. The correction made the shortcut effect *stronger*: minimal-intake sensitivity went from 0.38 to 0.25.

---

## 7. Future work

1. **Replicate on chest X-ray + EHR (MIMIC-CXR + MIMIC-IV).** There, "documentation" means *which labs and vitals were ordered before the X-ray*: the clinician-suspicion signal behind the sepsis result. CDA applies unchanged (mask ordered tests; complete by hot-deck from similar patients). This requires PhysioNet credentialing and is the most valuable next step.
2. **Natural rather than simulated shift.** Use SLICE-3D / ISIC-2024, or a second dermatology site with a different intake process.
3. **Close the reliance × shift loop.**
   * Estimate documentation-process shift at the deployment site *without labels*, from documentation rates, and use it to weight DRD.
   * State an excess-risk bound: under a reference documentation policy, the naive model's excess risk is controlled by reliance × the change in the documentation–outcome association.
4. **Nonlinear and fine-tuned models.** Fine-tune the image encoder end-to-end, where DRD can capture interactions that confidence cannot. Make donor matching robust to secondary cues, e.g. match on image embeddings or on fields that do not depend on documentation.
5. **Clinician study.** Use a randomized vignette design to test whether a *reason-bearing* abstention ("this AI call depends on how the chart was filled in") avoids the false-negative increase that plain abstention causes.
6. **Paper.** The audit plus the method suit CHIL / MLHC / ML4H. With the chest X-ray replication and a clinician study, it would suit npj Digital Medicine or JAMIA.

---

## 8. Repository structure

```
├── README.md                     this file
├── docs/
│   ├── REPORT.md                 full technical report (method explained step by step, all tables)
│   ├── RESEARCH_DESIGN.md        literature positioning + pre-experiment design memo
│   ├── CMIR_Multimodal_Reliability_Proposal.md   original proposal (kept for reference)
│   └── DATA.md                   data source, licence, checksums, excluded fields
├── src/cda/
│   ├── data.py                   field groups, encoding, valid masking, patient-grouped folds
│   └── core.py                   heads, reweighting, cues, hot-deck donors, DRD / DSP, baselines, metrics
├── scripts/
│   ├── 01_extract_features.py    frozen DINOv2 features (6 views per image)
│   ├── 02_run_experiments.py     cross-fitted models, environments, scores -> results/raw/
│   ├── 03_analyze.py             tables + patient-cluster bootstrap -> results/tables/
│   └── 04_figures.py             figures -> results/figures/
├── tests/test_sanity.py          grouping, valid interventions, sham control, label isolation
└── results/
    ├── raw/                      every per-patient prediction and score (parquet)
    ├── tables/{lr,mlp}/          performance, failure detection, pipelines, bootstrap CIs
    └── figures/                  fig1–fig4
```

**Key result tables.**

| Table | Contents |
|---|---|
| [`performance_by_env.csv`](results/tables/lr/performance_by_env.csv) | AUROC, AUPRC, Brier, sensitivity, specificity, balanced accuracy and missed cancers, for every model × environment |
| [`performance_documented_subpop.csv`](results/tables/lr/performance_documented_subpop.csv) | The same, restricted to documented patients |
| [`failure_detection.csv`](results/tables/lr/failure_detection.csv) | Error-detection AUROC, AURC, risk and FN capture at 70/80/90% coverage |
| [`pipelines.csv`](results/tables/lr/pipelines.csv) | Deployment pipelines at 80% coverage |
| [`bootstrap_models.csv`](results/tables/lr/bootstrap_models.csv), [`bootstrap_failure_detection.csv`](results/tables/lr/bootstrap_failure_detection.csv) | Paired 95% CIs |

---

## 9. Reproducing the results

**Hardware.** Everything runs on a laptop: feature extraction takes ~3 min on an Apple M1 Max (MPS), and the LR experiments take ~1 min per seed.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Download PAD-UFES-20 (CC BY 4.0) into `data/raw/`: `metadata.csv` and `hf/all_images/imgs_part_{1,2,3}/*.png`. See [docs/DATA.md](docs/DATA.md).

```bash
.venv/bin/python tests/test_sanity.py
```

```bash
.venv/bin/python scripts/01_extract_features.py
```

```bash
.venv/bin/python scripts/02_run_experiments.py --seeds 0 1 2 --head lr
```

```bash
.venv/bin/python scripts/03_analyze.py --head lr --boot 1000
```

```bash
.venv/bin/python scripts/04_figures.py --head lr
```

Optional robustness check with the MLP head (~8 min per seed):

```bash
.venv/bin/python scripts/02_run_experiments.py --seeds 0 --head mlp && .venv/bin/python scripts/03_analyze.py --head mlp
```

---

## 10. References

* Jabbour S, Fouhey D, Kazerooni E, Wiens J, Sjoding MW. *Combining chest X-rays and EHR data using machine learning to diagnose acute respiratory failure.* JAMIA, 2022.
* Jabbour S, Fouhey D, Kazerooni E, Sjoding MW, Wiens J. *Deep learning applied to chest X-rays: exploiting and preventing shortcuts.* MLHC, 2020.
* Wang J, Jabbour S, Makar M, Sjoding MW, Wiens J. *Learning concept credible models for mitigating shortcuts.* NeurIPS, 2022.
* Jabbour S, et al. *Measuring the impact of AI in the diagnosis of hospitalized patients: a randomized clinical vignette survey study.* JAMA, 2023.
* Jabbour S, et al. *DEPICT: Diffusion-enabled permutation importance for image classification tasks.* ECCV, 2024.
* Jabbour S, et al. *On the limits of selective AI prediction: a case study in clinical decision making.* arXiv:2508.07617, 2025.
* Kamran F, et al. *Evaluation of sepsis prediction models before onset of treatment.* NEJM AI, 2024.
* Pacheco AGC, et al. *PAD-UFES-20: a skin lesion dataset composed of patient data and clinical images collected from smartphones.* Data in Brief, 2020.
* Pacheco AGC, Krohling RA. *An attention-based mechanism to combine images and metadata in deep learning models applied to skin cancer classification* (MetaBlock). IEEE JBHI, 2021.
* Groenwold RHH. *Informative missingness in electronic health record systems: the curse of knowing.* Diagnostic and Prognostic Research, 2020.
* Agniel D, Kohane IS, Weber GM. *Biases in electronic health record data due to processes within the healthcare system.* BMJ, 2018.
* Subbaswamy A, Saria S. *Counterfactual normalization: proactively addressing dataset shift using causal mechanisms.* UAI, 2018.
* Jones E, Sagawa S, Koh PW, Kumar A, Liang P. *Selective classification can magnify disparities across groups.* ICLR, 2021.
* Oquab M, et al. *DINOv2: learning robust visual features without supervision.* TMLR, 2024.

**Data licence.** PAD-UFES-20 is CC BY 4.0. Images are not redistributed in this repository.
