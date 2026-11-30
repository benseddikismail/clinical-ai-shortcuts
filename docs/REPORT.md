# Confident for the Wrong Reasons
### Care-process shortcuts in multimodal clinical AI, and a training-free way to detect and neutralise them

**Status:** preliminary results (30 Nov 2026). Every number is computed from saved per-patient outputs in `../results/` and is reproducible with four commands (§9).
**Setting:** PAD-UFES-20 (smartphone skin-lesion photos plus a clinical record). Frozen DINOv2 ViT-B/14 image features. Logistic-regression heads. 5-fold **patient-grouped** cross-fitting × 3 split seeds. **Patient-cluster bootstrap** (1,000 resamples) for paired comparisons.

---

## 1. Summary in one paragraph

The standard benchmark for "image + clinical data" fusion in dermatology, PAD-UFES-20, contains a **care-process shortcut**. The extended intake form is missing for 804 of 2,298 images, and **none of those 804 is cancer**; when the form is present, 73% are cancer. A standard fused model reproduces the literature's headline metadata gain: **+10.4 balanced-accuracy points over image-only** (95% CI +8.7 to +12.1). About **37% of that gain is the shortcut**. On patients whose form *was* completed, the extra intake fields slightly *hurt* (AUROC −0.013, CI −0.022 to −0.005). Now deploy the model in a clinic that does not use the long intake form. Its **sensitivity for cancer falls from 0.90 to 0.25**: about 821 missed cancers instead of about 104, which makes it far worse than the image-only model. The misses are **confident**, so "abstain when uncertain" selective prediction, deep ensembles and test-time augmentation do not catch them. We propose **Counterfactual Documentation Auditing (CDA)**. CDA queries the already-trained model on *valid* alternative documentation states of the *same* patient, and gives:
- **(i) DRD-dir:** a label-free, per-patient score that is the best detector of these shortcut errors among everything we tested. Error-detection AUROC is 0.90 vs 0.78 for confidence under minimal intake, and 0.89 vs 0.74 under a reversed process.
- **(ii) DSP:** a documentation-standardized prediction that makes the deployed model **invariant to the documentation workflow without retraining**. Sensitivity stays at 0.90 in every documentation environment, and the worst-case number of missed cancers among answered cases falls from 561 to 60.

Both have clear limits, which we report: reliance ≠ harm without a shift, a held-out cue, and a cost when nothing shifts.

---

## 2. Why this project, and why not the original C-MIR proposal

**Professor Jabbour's work raises a sharp open question.**

| Her paper | Finding | What it leaves open |
|---|---|---|
| JAMIA 2022: CXR + EHR fusion | Fusion improves diagnosis on average | Is part of the EHR gain care-process signal rather than patient state? |
| MLHC 2020; NeurIPS 2022 (shortcuts) | Models exploit shortcuts; known shortcuts can be prevented in training | Shortcuts living in the *record* modality; *post-hoc* tools for models you cannot retrain |
| JAMA 2023: biased AI and clinicians | Systematically biased AI lowers clinician accuracy; explanations do not help | What signal *would* warn the clinician on a given case? |
| arXiv 2025: limits of selective AI prediction | Abstaining when uncertain reduces harm but increases missed diagnoses | **What should trigger abstention?** |
| ECCV 2024: DEPICT | Global importance via *valid* interventions | Reliance ≠ harm; per-case harm prediction is open |

Wiens' lab, where Jabbour trained, also showed that the Epic Sepsis Model "cribs" clinician suspicion encoded in the record (Kamran et al., NEJM AI 2024). That is a care-process shortcut in EHR data.

**Our project sits exactly at this intersection.** A multimodal model can be confidently wrong *because of how the chart was documented*. Confidence-based abstention is structurally blind to this.

**Why we did not implement C-MIR as written.** C-MIR's central experiment *injected* artificial frames and record tokens as shortcuts. Reviewers would call this "true by construction", and the proposal itself conceded as much. While auditing the very dataset C-MIR selected, we found a **real, naturally occurring** shortcut. It is a stronger test bed and a finding in its own right. We kept C-MIR's rigor:
- patient-grouped cross-fitting;
- the "with vs. without intervention features" ablation;
- a held-out intervention family;
- a sham control;
- explicit statements of what is and is not identified.

The full reasoning and literature positioning are in [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md).

---

## 3. The data finding

![fig1](../results/figures/fig1_documentation_shortcut.png)

| Intake form | Images | Cancer (BCC/SCC/MEL) | Diagnoses present |
|---|---|---|---|
| Missing | 804 | **0 (0%)** | ACK 447, SEK 188, NEV 169 |
| Completed | 1,494 | 1,089 (73%) | all six |

* The missing fields go missing **together**: smoking, drinking, pesticide exposure, sex, skin-cancer history, cancer history, water/sewage, Fitzpatrick type, parents' ancestry, and both lesion diameters.
* Missingness is constant within a patient, so it reflects the *visit workflow*. The plausible mechanism: lesions sent for biopsy received the full workup. The `biopsed` field is itself a perfect cancer leak (every cancer was biopsied), so we exclude it everywhere.
* A **second, weaker** cue is "grew"/"changed" recorded as UNK: 88% cancer vs 67% otherwise. We hold it out to test transfer.
* **No acquisition confound:** image resolution does not predict the label (AUROC 0.50).

**Literature check.** Recent PAD-UFES-20 fusion papers encode missing metadata as all-zero blocks and report metadata gains of +8 to +15 balanced-accuracy points. Examples: MetaBlock; a 2023 joint-individual fusion study (67.0 → 77.2); an Oct 2026 arXiv paper (0.673 → 0.821). On ISIC-2019 the comparable gain is about +2. None of the papers we checked analyses missingness against the label. Our search was not exhaustive, so we say *apparently unreported*, not "first".

---

## 4. The method, in plain words

**Setup.** A trained model f takes an image x, clinical values c, and, implicitly, the documentation state r: which parts of the chart were filled in. We assume we **cannot retrain** f (think of a vendor model), but we can query it.

**Key idea: intervene on the paperwork, not the patient.** For each patient we ask the model: "What would you say if this same patient, with the same photo and the same symptoms, had been documented differently?" Two kinds of counterfactuals exist:

1. **Remove what was recorded** (documented → undocumented). This is always valid: we only delete information. It is exactly what a clinic without the long form would see. A unit test checks that a masked record is byte-identical to a naturally undocumented one.
2. **Fill in what was not recorded** (undocumented → documented). This is only *approximately* valid. We copy the whole intake block from one of the 10 most similar **training** patients, matched only on always-recorded fields (age, body site, symptoms). This is classic *hot-deck* imputation. Donor blocks are real, internally coherent records; the test patient's label and image are never used.

From these queries we compute:

* **DRD-dir: Decision Reliance on Documentation, directional.**
  `DRD-dir = (average movement of the logit TOWARD the other side of the decision threshold) / (current distance to the threshold)`
  A value above 1 means "a different documentation state would flip this decision."
  *Intuition:* a cancer patient seen without the intake form gets a confident "benign". Confidence says this is safe. DRD-dir asks, "had the form been filled in, would you still say benign?" The answer is no, so the case is flagged. A confident call that rests on the *image* survives every documentation state and gets DRD-dir ≈ 0.

* **DSP: Documentation-Standardized Prediction.**
  `DSP = ρ · f(patient, documented) + (1−ρ) · f(patient, undocumented)`, with ρ = 0.5.
  This is the model's answer "as if every patient went through the same documentation process": a do-intervention on the documentation process. It is invariant to the observed documentation state by construction, and it uses real intake values when they exist. **No retraining.** The choice of ρ hardly matters: AUROC is 0.911–0.912 for every ρ in {0, 0.25, 0.5, 0.75, 1}.

* **CDA features for a learned reliability model** (the C-MIR idea). A small gradient-boosted classifier predicts "will the model be wrong here?" from:
  * confidence;
  * TTA variance;
  * image–fusion disagreement;
  * random-dropout sensitivity;
  * **± the CDA features**.

  It is trained on training-fold, cross-fitted data. One version uses retrospective data only. The other adds a simulated documentation shift, built from training data by valid masking.

* **Sham control.** A counterfactual identical to the observed state must give DRD = 0. This is checked in `tests/test_sanity.py`.

---

## 5. Experimental design

* **Endpoint:** cancer (BCC/SCC/MEL) vs. not (ACK/NEV/SEK). The operating threshold is fixed on training-fold out-of-fold predictions so that sensitivity is 0.90, mimicking a pre-specified screening threshold.
* **Splits:** 5 outer folds grouped by **patient**, × 3 split seeds. Everything learned (regularisation, thresholds, donor pools, error predictors) is fit inside the training fold only. Test labels are used *only* for scoring. The tests verify grouping, valid masking, the sham control, and that donors never see labels.
* **Models:**

  | Model | Inputs | Training |
  |---|---|---|
  | IMG | image | — |
  | CORE_TAB | always-recorded fields | — |
  | FULL_TAB | all fields + missing indicator | — |
  | FUSE_CORE | image + always-recorded fields | retrained, "process-blind" |
  | **FUSE_NAIVE** | image + all fields + missing indicator | standard practice |
  | FUSE_NAIVE+DSP | ours | **no retraining** |
  | FUSE_DDA | as FUSE_NAIVE | retrained with documentation-decorrelating reweighting (needs knowledge of the cue) |

* **Deployment environments** (test folds only; built by *valid* masking):
  * `ENV0`: as collected.
  * `RAND50`: half of the forms randomly not filled in.
  * `REV`: reversed process; cancers more often skip the form.
  * `MIN`: a minimal-intake clinic, where no one gets the long form.
  * `CUEB`: held-out cue; "grew"/"changed" unknown for everyone.
  * `MIN+CUEB`.
* **Failure-detection baselines:**
  * max-probability confidence and entropy;
  * 10-member patient-bootstrap ensemble variance;
  * TTA variance over 6 flips and rotations, passed through the encoder;
  * image–fusion disagreement;
  * **untargeted** random field dropout;
  * learned error models with and without CDA features.

---

## 6. Results

### 6.1 How much of the "metadata gain" is real? (Benchmark audit)

| Paired comparison (patient bootstrap, seed 0) | ΔAUROC [95% CI] | ΔBalanced accuracy [95% CI] |
|---|---|---|
| Standard fusion − image only, as collected | +0.077 [+0.065, +0.089] | **+0.104** [+0.087, +0.121] |
| Core-fields fusion − image only (genuine clinical value) | +0.053 [+0.045, +0.063] | +0.067 [+0.052, +0.082] |
| Standard − core-fields fusion, as collected | +0.023 [+0.017, +0.030] | +0.038 [+0.026, +0.051] |
| Standard − core-fields fusion, **documented patients only** | **−0.013** [−0.022, −0.005] | −0.016 [−0.035, +0.003] |
| Standard fusion − image only, **minimal-intake clinic** | +0.034 [+0.022, +0.045] | **−0.168** [−0.189, −0.146] |

**Reading.** Clinical data genuinely help: age, body site and symptoms add about 6.7 points. The *extra* intake block adds about 3.8 points only through its **presence**. Among patients who actually have it, it adds nothing and slightly hurts. **About 37% of the headline metadata gain is a documentation artifact.**

There is also a conceptual point, the same one made by Wiens' lab about sepsis. In the clinic where the data were collected, the shortcut "works". But it works only because the *clinician had already decided* to work the lesion up. An AI that echoes that decision adds no information at the moment it is needed.

### 6.2 Deploying under a different documentation workflow

![fig2](../results/figures/fig2_environments.png)
*Mean over 3 seeds. In the left panel, the image-only, core-fusion and DSP lines all coincide at sensitivity 0.90.*

| Model (mean of 3 seeds) | Sens. as collected | Sens. minimal-intake | Missed cancers (of 1,089), minimal-intake | Bal. acc. as collected | Bal. acc. minimal-intake | Bal. acc. reversed |
|---|---|---|---|---|---|---|
| Image only | 0.90 | 0.90 | 112 | 0.784 | 0.784 | 0.784 |
| FUSE_CORE (retrained, process-blind) | 0.90 | 0.90 | 112 | 0.852 | 0.852 | 0.852 |
| **FUSE_NAIVE (standard)** | 0.90 | **0.25** | **821** | **0.888** | 0.619 | 0.636 |
| **FUSE_NAIVE + DSP (ours, no retraining)** | 0.90 | **0.90** | **110** | 0.822 | **0.820** | **0.822** |
| FUSE_DDA (retrained, reweighting) | 0.89 | 0.94 | 70 | 0.830 | 0.830 | 0.844 |

* **DSP vs naive, paired bootstrap:**

  | Environment | ΔSensitivity [95% CI] | ΔBalanced accuracy [95% CI] |
  |---|---|---|
  | Minimal-intake | **+0.645** [+0.615, +0.675] | **+0.197** [+0.178, +0.217] |
  | Reversed process | +0.509 | +0.178 |
  | Random documentation | +0.310 | +0.060 |

* **Honest costs.**
  * As collected, DSP is −0.069 balanced accuracy [−0.080, −0.059] *below the shortcut-inflated* naive model.
  * Under shift it is −0.038 [−0.049, −0.027] below the retrained process-blind model.

  DSP therefore recovers about 85% of the gap between the broken model and retraining, without retraining. **If you can retrain, simply dropping the process-dependent block (FUSE_CORE) is best. CDA is the tool for when you cannot**, or when you do not yet know which fields are process-dependent and need to audit first.

### 6.3 Can selective prediction catch the harmful errors? (H1)

![fig3](../results/figures/fig3_risk_coverage.png)

Error-detection AUROC for the standard fused model (mean of 3 seeds; higher = better at ranking its own errors first):

| Score | As collected | Minimal-intake | Reversed | Random-doc | Held-out cue B | Min + B |
|---|---|---|---|---|---|---|
| Confidence (MSP) | **0.844** | 0.781 | 0.738 | 0.782 | 0.795 | 0.727 |
| Deep-ensemble variance | 0.548 | 0.457 | 0.469 | 0.482 | 0.548 | 0.465 |
| TTA variance | 0.551 | 0.468 | 0.479 | 0.491 | 0.530 | 0.486 |
| Image–fusion disagreement | 0.602 | 0.781 | 0.780 | 0.762 | 0.662 | 0.780 |
| Random field dropout (untargeted) | 0.535 | 0.274 | 0.300 | 0.292 | 0.606 | 0.427 |
| Learned, retrospective, no CDA | 0.840 | 0.659 | 0.601 | 0.635 | **0.803** | 0.641 |
| **DRD-dir (ours, label-free)** | 0.539 | **0.901** | **0.888** | 0.775 | 0.652 | **0.849** |
| **DRD-dir ∨ confidence (ours, label-free)** | 0.833 | 0.804 | 0.781 | 0.796 | 0.796 | 0.759 |
| Learned, simulated shift, no CDA | 0.780 | 0.844 | 0.827 | 0.851 | 0.611 | 0.776 |
| **Learned, simulated shift, + CDA** | 0.769 | **0.901** | 0.864 | **0.879** | 0.555 | 0.845 |

**What this shows.**

1. **Uncertainty-based abstention is blind to documentation-shortcut errors.**
   * Among *confident* predictions, confidence ranks errors *below* correct cases (confident-error AUROC 0.32–0.36).
   * Ensembles and TTA are at or below chance (0.46–0.55), because all members agree on the shortcut.
   * At 80% coverage under minimal intake, confidence-based abstention lets through **561 missed cancers**; sensitivity among answered cases is 0.15.
2. **Targeted beats untargeted.** Randomly dropping clinical fields is *worse than chance* (0.27–0.30). What matters is intervening on the *specific* process variable, not perturbation per se.
3. **DRD-dir is the strongest detector under documentation shift.**
   * Minimal-intake: +0.120 AUROC over confidence [+0.099, +0.140] and +0.122 over image–fusion disagreement [+0.102, +0.142].
   * Reversed process: +0.153 [+0.131, +0.175] and +0.107 [+0.085, +0.131].
   * With random documentation it ties confidence (+0.009 [−0.016, +0.034]).
4. **Reliance ≠ harm (H2), shown empirically.** With *no* shift, DRD-dir is poor (0.539). The model relies on documentation, but documentation is still informative, so the reliance is not harmful. The same holds under the cue-B shift (0.652), which DRD-A is not designed for. **Harm = reliance × process shift.** DRD measures the first factor; it cannot know the second.
5. **The label-free combination (DRD-dir ∨ confidence) is a modest, safe compromise.**
   * It is significantly better than confidence in every documentation-shift environment: +0.022 [+0.018, +0.026] minimal-intake; +0.043 [+0.038, +0.049] reversed; +0.033 [+0.029, +0.039] minimal + cue B.
   * It ties on cue B: +0.001 [−0.005, +0.007].
   * It costs a little with no shift: −0.012 [−0.020, −0.004].
6. **The C-MIR hypothesis (intervention features add information) is *partially* supported** (Fig. 4).
   * Adding CDA features to the shift-trained reliability estimator helps under every documentation shift:

     | Environment | ΔAUROC [95% CI] |
     |---|---|
     | Minimal-intake | +0.061 [+0.052, +0.072] |
     | Reversed process | +0.035 [+0.025, +0.045] |
     | Random documentation | +0.025 [+0.017, +0.034] |
     | Minimal + cue B | +0.075 [+0.061, +0.090] |

   * It is neutral with no shift: −0.011 [−0.030, +0.008].
   * It **hurts on the held-out cue family**: −0.054 [−0.070, −0.036]. The estimator learns "undocumented ⇒ likely wrong" from the simulated shift and does not transfer to a different cue. **Learned reliability estimators inherit the shift they were trained on.**
7. **You cannot learn to detect shortcut failures from data in which the shortcut works.** Retrospectively trained error models collapse under shift (0.60–0.66). This is a methodological warning for "learn-to-defer" approaches in clinical AI.

![fig4](../results/figures/fig4_cda_ablation.png)

### 6.4 Deployment pipelines: worst-case missed cancers

Missed cancers among answered cases at 80% coverage (the AI answers 80% of cases; mean of 3 seeds; 1,089 cancers in total):

| Pipeline | As collected | Random-doc | Reversed | Minimal-intake | **Worst case** |
|---|---|---|---|---|---|
| Naive + confidence abstention (status quo) | **25** | 281 | 487 | 561 | 561 |
| Naive + DRD-dir abstention | 104 | 234 | 362 | 416 | 416 |
| Naive + learned (shift-A, +CDA) abstention | 14 | 125 | 256 | 409 | 409 |
| **DSP + confidence abstention (ours, training-free)** | 57 | 58 | 60 | 59 | **60** |

DSP turns a model whose safety depends on an unobserved workflow into one whose behaviour is **the same under every documentation workflow** on this cue. That is a 9-fold reduction in worst-case missed cancers. The price is 32 extra misses when nothing shifts.

### 6.5 Robustness: a nonlinear (MLP) head

We replaced every logistic-regression head with a 1-hidden-layer MLP (128 units, L2 tuned by inner CV). This is seed 0 only (~8 min/seed). Tables are in `../results/tables/mlp/`. **Every qualitative finding replicates:**

* **Shortcut collapse.** Naive fusion sensitivity is 0.91 as collected, 0.31 under minimal intake and 0.43 under the reversed process. Balanced accuracy goes 0.889 → 0.646.
* **DSP invariance.** Sensitivity is 0.91–0.92 and balanced accuracy 0.81 in every documentation environment. The retrained process-blind model reaches 0.847.
* **Error-detection AUROC:**

  | Score | Minimal-intake | Reversed | As collected | Held-out cue B |
  |---|---|---|---|---|
  | DRD-dir | **0.891** | **0.885** | 0.556 (reliance ≠ harm, again) | 0.652 |
  | Confidence | 0.778 | 0.743 | — | — |
  | Image–fusion disagreement | 0.789 | 0.787 | — | — |
  | Ensemble variance | 0.535 | — | — | — |
  | TTA variance | 0.571 | — | — | — |

* **CDA features in the shift-trained estimator** help under shift (minimal-intake 0.825 → 0.893) and hurt on cue B (0.622 → 0.542).
* **Worst-case missed cancers among answered cases at 80% coverage:**
  * naive + confidence: 510;
  * naive + DRD-dir: 359;
  * **DSP + confidence: 55**.

**Caveat.** sklearn's MLP is still a shallow nonlinearity on frozen features. The real test of DRD's added value over confidence is a fine-tuned end-to-end model.

---

## 7. What is and is not established

**Established on this dataset.**
1. A near-deterministic documentation shortcut exists in the reference multimodal dermatology benchmark and explains about 37% of the standard metadata gain.
2. Documentation-workflow shift breaks standard fused models in exactly the confident, hard-to-detect way that Jabbour et al. (2025) worried about. Uncertainty-based abstention, ensembles and TTA do not catch it.
3. Valid documentation interventions (CDA) detect these failures (DRD-dir) and neutralise them without retraining (DSP).

**Not established, and the honest caveats.**
* **Single dataset, single centre.** Shifts are *simulated* by valid masking. They are realistic workflows, not observed new sites.
* **Reliance ≠ harm.** DRD-dir cannot tell whether the documentation process has changed. On its own, it should not be used as an abstention trigger when there is no shift. A label-free monitor of documentation rates at the deployment site is the natural complement (future work).
* **Held-out cue family.** Neither DRD-A nor the learned estimator transfers to cue B. Cue B is also weak: it barely hurts the naive model (balanced accuracy 0.888 → 0.872).
* **DSP is fragile to the other cue.** Under the cue-B shift, DSP drops to 0.724 balanced accuracy vs 0.872 for the naive model. *Mechanism:* donors are matched on core fields that include the shifted "grew/changed" fields, so the shift propagates through donor selection. *Fix to test:* match donors only on fields that are robust to documentation, or on image embeddings.
* **Hot-deck completion is an approximation.** Donor values are plausible, not the patient's truth.
* **Linear heads.** With a logistic-regression head, documentation shifts every patient's logit by a similar amount. DRD-dir's advantage over confidence then comes mostly from *direction*: only decisions on the "wrong side" of the shortcut are at risk. An MLP head (§6.5) reproduces all findings; fine-tuned encoders are untested.
* **FUSE_DDA** (retraining with reweighting) is robust, but it needs to know the cue in advance and to be able to retrain.
* **Label process.** Labels mix biopsy-proven and consensus diagnoses. We make no claims about clinician behaviour or patient outcomes.

---

## 8. Path to a strong publication

1. **Jabbour's own domain: MIMIC-CXR + MIMIC-IV.** "Documentation" there means *which labs and vitals were ordered before the X-ray*, the clinician-suspicion signal behind the sepsis result. CDA applies unchanged. This needs PhysioNet credentialing; it is the single most valuable next step.
2. **Natural, not simulated, shift.** Use SLICE-3D / ISIC-2024 or a second dermatology site with a different intake process.
3. **Close the reliance × shift loop.** Add a label-free estimate of documentation-process shift at the deployment site, and use it to weight DRD. This is where a proper excess-risk bound can be stated: under a reference documentation policy, the naive model's excess risk is controlled by reliance × the change in the documentation–outcome association.
4. **Nonlinear and fine-tuned models**, and donor matching that is robust to secondary cues.
5. **Clinician study in Jabbour's vignette paradigm.** Does a *reason-bearing* abstention ("this AI call depends on how the chart was filled in") avoid the increase in false negatives that plain abstention caused in Jabbour et al. 2025?

**Candidate venues.** CHIL / MLHC / ML4H for the audit plus method. With the chest X-ray replication and a clinician study: npj Digital Medicine or JAMIA.

---

## 9. Reproduce

```bash
uv venv --python python3.11 --system-site-packages .venv && uv pip install --python .venv/bin/python torch timm huggingface_hub scikit-learn pandas pyarrow statsmodels lightgbm matplotlib
# data: PAD-UFES-20 (CC BY 4.0) -> data/raw/  (see docs/DATA.md)
.venv/bin/python tests/test_sanity.py                          # grouping, valid masking, sham, label isolation
.venv/bin/python scripts/01_extract_features.py                # ~3 min on M1 Max (MPS)
.venv/bin/python scripts/02_run_experiments.py --seeds 0 1 2   # ~1 min/seed (LR heads); --head mlp ~8 min/seed
.venv/bin/python scripts/03_analyze.py --head lr --boot 1000   # tables + bootstrap CIs -> results/tables/lr/
.venv/bin/python scripts/04_figures.py --head lr               # -> results/figures/
```

**Code map.**
* `src/cda/data.py`: field groups, encoding, valid masking interventions, patient folds.
* `src/cda/core.py`: heads, documentation-decorrelating reweighting, documentation cues, hot-deck donors, **DRD / DSP**, baselines, selective-prediction metrics.
* `scripts/`: the pipeline.
* `../results/raw/*.parquet`: every per-patient prediction and score.

**A bug found and fixed during this work, kept on record.** pandas ≥ 3 keeps NaN as missing under `astype(str)`. Our first run therefore encoded undocumented patients' ancestry as "OTHER", so masked and naturally undocumented records differed slightly. A sanity test caught it. All results above are from the corrected encoding. The correction made the shortcut effect *stronger*: minimal-intake sensitivity went from 0.38 to 0.25.
