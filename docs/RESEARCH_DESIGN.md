# Confident for the Wrong Reasons
## Counterfactual Documentation Auditing of care-process shortcuts in multimodal clinical AI

*Research design and decision memo, 30 Nov 2026. It replaces the primary design of `CMIR_Multimodal_Reliability_Proposal.md` and keeps that proposal's rigor requirements.*

> This document was written **before** the experiments and has been left unchanged, as a record of what we predicted. Results are in [REPORT.md](REPORT.md). Some predictions held: shortcut collapse, DRD beating confidence under shift, and the value of DSP. Others did not:
> * DRD is *not* cheap without a shift; this is the reliance ≠ harm effect.
> * Neither DRD nor the learned estimator transfers to the held-out cue B.

---

## 0. TL;DR

* **Decision.** We do **not** implement the C-MIR proposal as written. We keep its strongest parts: patient-grouped cross-fitting, the paired excess-loss target, the ablation that removes only the intervention features, honest identifiability statements, and held-out intervention families. We **replace its central weakness**, which was artificial frames and injected record tokens used as the shortcut.
* **What changed our mind.** While auditing PAD-UFES-20, the dataset the proposal itself chose, we found that the shortcut does not need to be injected. It is already in the data. **804 of 2,298 records (35%) have no extended intake form, and 0 of those 804 are cancer.** When the form is present, 73% of records are cancer. In other words, *whether a clinician filled in the form* almost perfectly encodes the diagnosis. This is a **care-process shortcut**. It is the dermatology counterpart of the "clinician suspicion leakage" that Wiens' lab (Jabbour's PhD lab) documented for the Epic Sepsis Model (Kamran et al., NEJM AI 2024).
* **Why this matters for the literature.** PAD-UFES-20 is *the* standard benchmark for image + clinical-metadata fusion in dermatology. Papers routinely report +8 to +15 points of balanced accuracy from adding metadata: MetaBlock; the 2023 joint-individual fusion study at 67.0 → 77.2; an Oct 2026 arXiv paper at 0.673 → 0.821. On ISIC-2019 the gain is only about +2 points. The most recent of these papers encodes missing metadata as all-zero blocks and never analyses missingness against the label. So the headline gain may be partly an artifact. This is a direct, testable claim.
* **The scientific gap, linked to Jabbour's own work.**
  * JAMA 2023 (Jabbour et al.): *systematically biased* models mislead clinicians, and explanations do not rescue them.
  * arXiv 2025 (Jabbour et al., *On the limits of selective AI prediction*): letting the AI **abstain when uncertain** reduces harm, but it increases false negatives.
  * **The gap:** shortcut-driven errors are made *confidently*. Confidence-based abstention therefore cannot catch the very failure mode the JAMA study is about. Nobody has a label-free, per-patient way to flag "this prediction is confident *because of how the chart was documented*, not because of the patient."
* **Our method: Counterfactual Documentation Auditing (CDA).** It treats a trained, possibly black-box multimodal model as fixed and queries it under *valid counterfactual documentation states* of the same patient. The image and the recorded clinical content stay fixed; only *whether* information was documented changes. CDA produces two things:
  1. **DRD (Decision Reliance on Documentation):** the probability that the model's decision would flip under plausible alternative documentation. It is a per-case, label-free flag for selective prediction.
  2. **DSP (Documentation-Standardized Prediction):** the model's prediction averaged over a fixed, label-independent reference documentation policy. It is a *training-free* correction that applies to vendor models a hospital cannot retrain.
* **Falsifiable headline hypothesis (H1).** Under a realistic documentation-workflow shift, DRD identifies the fused model's harmful errors (confident false negatives) much better than confidence, ensembles, test-time augmentation, modality disagreement, generic perturbation sensitivity, and a learned error predictor trained on retrospective data. On unshifted data it costs little.

---

## 1. What Jabbour's work establishes, and what it leaves open

| Work | What it established | Open limitation we target |
|---|---|---|
| Jabbour et al., *Combining CXR and EHR … acute respiratory failure*, JAMIA 2022 | Fusing images with EHR data improves diagnosis on average. | Whether fusion helps *this patient*, and whether part of the EHR gain comes from care-process signals rather than patient state. |
| Jabbour et al., *Deep learning applied to CXR: exploiting and preventing shortcuts*, MLHC 2020; Wang, Jabbour et al., *Concept credible models*, NeurIPS 2022 | Image models exploit shortcuts; methods to prevent them at *training* time when the shortcut is known. | Multimodal shortcuts that live in the **record** modality; *post-hoc, per-case* detection for models that cannot be retrained. |
| Jabbour et al., *Measuring the impact of AI in diagnosis*, JAMA 2023 | Systematically biased AI reduces clinician accuracy by about 11 points; explanations do not fix this. | A signal *other than explanations* that tells the clinician the AI is biased on this case. |
| Jabbour et al., DEPICT, ECCV 2024 | Permutation importance via generated interventions; stresses checking that interventions are *valid*. | DEPICT measures *global* reliance. Reliance is not harm. We need *per-case* harm prediction from valid interventions, in a second modality. |
| Jabbour et al., *On the limits of selective AI prediction*, arXiv 2025 | Abstaining on uncertain cases lowers automation-bias harm (56% → 64% accuracy) but raises missed diagnoses (+18%) and missed treatments (+35%). | Confidence-based abstention is blind to confident shortcut errors. **What should trigger abstention?** |

Closely related non-Jabbour work we must position against:

* **Care-process signals.** Agniel et al. (BMJ 2018) showed that lab *ordering* patterns predict outcomes better than lab values. Groenwold (2020) described informative missingness as "the curse of knowing." Kamran, …, Wiens (NEJM AI 2024) showed the Epic Sepsis Model cribs clinician suspicion. Jeanselme et al. study clinical-presence shift.
* **Missingness and process shift.** Subbaswamy & Saria (UAI 2018, *counterfactual normalization*; AISTATS 2019, *models that transport*) remove shift-unstable pathways such as test-ordering policy, at **training** time, given a causal graph. There is also work on domain adaptation under missingness shift (Zhou et al. 2023) and robust prediction under missingness shifts (2024).
  **CDA differs:** it is post-hoc, needs only query access to an already-trained model, works per case, and targets the multimodal setting where the image carries the genuine signal.
* **Selective classification under spurious correlation.** Jones et al. (ICLR 2021) showed that selective classification can *magnify* group disparities, because confident predictions are often shortcut predictions. Jaeger et al. (ICLR 2023) found that failure detectors rarely beat max-softmax-probability. This is exactly why the H1 comparison is non-trivial.
* **Multimodal reliance and interaction analysis**, i.e. global or explanatory tools that do not predict per-case harm: EMAP (Hessel & Lee 2020), DIME (Lyu 2022), MultiViz (Liang 2023), and dynamic or quality-aware fusion such as QMF (Zhang et al. ICML 2023).

**Novelty statement (honest).** None of the ingredients is new by itself: counterfactual queries, hot-deck imputation, selective prediction, and reweighting against spurious correlation all exist. The candidate contributions are:

* **(i)** the empirical finding that the reference multimodal dermatology benchmark contains a near-deterministic documentation shortcut, and how much of the published fusion gain it explains;
* **(ii)** a per-case, label-free, *decision-level* reliance score built from **valid documentation interventions**, together with the demonstration that it catches the confident errors that confidence-based selective prediction structurally misses;
* **(iii)** a training-free standardization of deployed black-box models.

We make no claim of a new theorem.

---

## 2. Why not the original C-MIR design?

1. **The injected-frame shortcut is circular.** You inject a cue, the model learns it, and perturbing that cue then predicts errors. Reviewers will call this "true by construction." The proposal itself concedes that "artificial frames alone are not sufficient."
2. **The excess-loss target Δᵢ is very noisy per case.** Per-case regression of a Brier difference on ~2k samples is weak, and gating fused vs. unimodal models is heavily occupied territory (QMF, dynamic fusion, context-aware reliability).
3. **The natural shortcut we found is strictly better evidence.** It is real, it was not created by us, it affects a benchmark used by dozens of papers, and its mechanism (clinical workflow) is exactly the mechanism Jabbour's lab has studied in EHR data.

**What we keep from C-MIR.** We keep patient-grouped outer folds, out-of-fold training of anything that is learned, the paired excess-loss view as a secondary analysis, the "intervention features vs. no intervention features" ablation, a **held-out intervention family**, a sham control, honest identifiability, and the patient-cluster bootstrap. Injected cues are demoted to an optional positive control.

---

## 3. Data: PAD-UFES-20

* **Source.** 2,298 smartphone clinical photographs, 1,641 lesions, 1,373 patients, CC BY 4.0. The original release is on Mendeley (zr7vgbcyr2). The Mendeley API returned 502, so we used a CC BY Hugging Face mirror (`SalmaneExploring/pad-ufes-20`) with the same 2,298 images and metadata rows. We have not checked it byte-for-byte against Mendeley. The `metadata.csv` SHA-256 is recorded in `docs/DATA.md`.
* **Endpoint.** Cancer = BCC, SCC or MEL (1,089 images), against ACK, NEV or SEK (1,209 images).
* **Field groups. This split is the core of the study.**
  * **Core fields, always recorded:** age, anatomical region, itch, grew, hurt, changed, bleed, elevation.
  * **Extended intake block, missing as a block in 35% of records:** smoke, drink, pesticide, gender, skin-cancer history, cancer history, piped water, sewage, Fitzpatrick type, father's/mother's ancestry, lesion diameters 1 and 2.
  * **Excluded from every model:** `biopsed` (all cancers are biopsied, so it is a pure label-process leak), `diagnostic`, and all IDs.
* **Documentation cue A (primary).** `documented = extended block present`. P(cancer | undocumented) = 0/804. P(cancer | documented) = 1089/1494 = 0.73.
* **Documentation cue B (held-out family).** Within documented records, `grew` or `changed` is "UNK": 88% cancer, against 67% when known. This cue is weaker and more ambiguous. "The patient does not know whether the lesion grew" could be partly genuine clinical information.

---

## 4. What a *valid* documentation intervention is

We intervene on the **recording process, R**, not on the patient.

* **Masking: documented → undocumented. Always valid.** We remove information that exists. The image, the core fields and the label are unchanged. This simulates "the same patient seen in a clinic that does not use the extended intake form."
* **Completion: undocumented → documented. Only approximately valid.** The values were never measured, so we draw them by **hot-deck imputation**: the *whole* extended block of one of the K nearest *training-fold* documented patients, matched on core fields only. Donor blocks are real, internally coherent records, which answers the proposal's coherence concern. They are plausible values, *not* the patient's truth. We report masking-only results separately wherever it matters.
* **No label access.** Donor matching never uses the label, the image, or the test patient's diagnosis.

**What this identifies.** It identifies the effect of a change in *documentation state* on the model's output for that case. It does **not** identify any effect on the patient.

---

## 5. The method: Counterfactual Documentation Auditing (CDA)

Let f(x, c, r) be any trained fused model. Here x is the image, c the clinical values and r the documentation state. For case i we build a set of counterfactual documentation states {r⁽¹⁾…r⁽ᴷ⁾} from a **reference policy** π_ref. Under π_ref, the extended block is documented with probability ρ, independently of everything else.

1. **DRD, Decision Reliance on Documentation.**
   DRDᵢ = P_{r'~π_ref}[ 1{f(xᵢ,cᵢ,r') ≥ t} ≠ 1{f(xᵢ,cᵢ,rᵢ) ≥ t} ]
   This is the fraction of plausible documentation states under which the *decision* would differ, where t is the operating threshold. We also report the continuous version: the mean absolute logit change.
2. **DSP, Documentation-Standardized Prediction.**
   DSPᵢ = E_{r'~π_ref}[ f(xᵢ,cᵢ,r') ]
   This is the model's prediction "as if the documentation process were the reference process for everyone." It is invariant to the observed documentation state by construction. For documented patients the real values enter whenever r' = documented.
3. **Selective rule.** Abstain, or route to review, when DRDᵢ > τ. τ is set on calibration data at a fixed coverage. We compare it with, and combine it with, confidence.

**Why DRD should beat confidence (mechanism).** Suppose the model has learned "undocumented ⇒ benign" with a large weight. A cancer patient seen without the intake form then receives a *very* confident benign prediction, so confidence rates it as safe. DRD asks, "would the decision change if this patient had been documented?" The answer is yes, so the case is flagged. Confident correct predictions that rest on the image survive every documentation state, so they get DRD ≈ 0. **Reliance on the cue is only flagged when it is decision-relevant.**

---

## 6. Experiments

**Image representation.** Frozen DINOv2 ViT-B/14 features. This is a strong general-purpose encoder and keeps the run fast on an M1 Max. Fine-tuning is a later extension.

**Heads.** L2-regularized logistic regression, with C tuned by inner grouped CV. A small MLP is the robustness check. We use a bootstrap ensemble of 10 for ensemble-uncertainty baselines.

**Models.**

| Name | Inputs | Role |
|---|---|---|
| IMG | image | unimodal comparator |
| CORE-TAB / FULL-TAB | core / core + extended clinical fields | unimodal comparators |
| **FUSE-NAIVE** | image + core + extended, with missing values as zero plus an indicator. Standard practice. | the model people deploy and publish |
| FUSE-CORE | image + core | process-blind: drops genuinely useful extended values |
| FUSE-DDA | as FUSE-NAIVE, trained with *documentation-decorrelating augmentation*: documented records are duplicated as masked copies with class-specific weights so that P(documented \| y) is equal | "oracle-knowledge" retraining fix |
| FUSE-NAIVE + DSP | FUSE-NAIVE queried under π_ref | training-free fix (ours) |

**Evaluation environments.** Test folds only; every shift is built by valid masking.

* **ENV-0, as collected.** The retrospective benchmark.
* **ENV-MIN, minimal-intake clinic.** The extended block is masked for every patient. Documentation becomes uninformative.
* **ENV-RAND(ρ).** Within documented patients, the block is masked at random with probability ρ, independently of the label.
* **ENV-REV, reversed process.** Within documented patients, cancers are masked more often (e.g. obvious cancers fast-tracked to surgery, skipping intake). This is the worst-case shift.
* **ENV-B, held-out family.** Cue-B shift: `grew` and `changed` are set to UNK at random. DRD and any learned component are *specified and tuned on cue-A only*.

**Primary analysis (H1).** Base model: FUSE-NAIVE in ENV-MIN.
* **Failure-detection scores compared:**
  * max-probability confidence
  * bootstrap-ensemble variance
  * test-time-augmentation variance (image flips and rotations, passed through the encoder)
  * image–fusion disagreement |p_fuse − p_img|
  * generic tabular perturbation sensitivity (random field dropout; an *untargeted* intervention)
  * a learned error predictor (gradient boosting on all of the above, cross-fitted on *retrospective* out-of-fold data, as in the C-MIR reliability model)
  * **DRD**
* **Metrics:**
  * AUROC for detecting errors, and for detecting *confident* errors
  * AURC (area under the risk–coverage curve)
  * the false-negative rate among accepted cases at a fixed 80% coverage, which ties directly to Jabbour 2025's false-negative concern
  * the fraction of harmful errors captured
* **Statistics:** patient-cluster bootstrap (2,000 resamples) for paired differences, plus 3 repetitions of the 5-fold split.

**Secondary analyses.**
* **H2, reliance ≠ harm.** Image–fusion disagreement flags cases where the clinical record *legitimately* helps; DRD should not. We compare the cost of each score on ENV-0, where no harm exists, as the accuracy lost when abstaining at matched coverage.
* **H3, retained complementary information.** DSP and DDA vs. FUSE-CORE on the documented subpopulation: do we keep the genuine value of the diameters, skin-cancer history and Fitzpatrick type?
* **Benchmark audit.** The fusion gain over IMG in ENV-0 vs. ENV-MIN vs. documented-only. The question is how much of the "metadata gain" survives.
* **Sham control.** A "counterfactual" that re-draws documentation identical to the observed state must yield DRD = 0.

**What would falsify us.**
* If confidence or ensembles match DRD under ENV-MIN, CDA adds nothing.
* If DRD flags just as many correct cases on ENV-0, it does not separate reliance from harm.
* If DRD fails on ENV-B, it is specific to one cue. We report that honestly.

---

## 7. Identifiability and limitations

* Masking shifts are valid interventions on documentation. They are *simulated workflows*, not observed new sites.
* Completion via hot-deck is an approximation.
* PAD-UFES-20 comes from a single center, and its labels mix biopsy-proven and consensus diagnoses (verification bias).
* No clinician data: links to clinician behaviour are hypotheses for a user study (the natural follow-up with Jabbour's vignette paradigm).
* The external transport test (ISIC/SLICE-3D, or MIMIC-CXR + MIMIC-IV, where ordered labs are the documentation cue) is future work.
