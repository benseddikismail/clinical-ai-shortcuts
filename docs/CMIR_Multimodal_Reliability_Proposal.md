# C-MIR research proposal

**Working title:** When Clinical Fusion Hurts: Validating Intervention-Based Reliability in Multimodal Medical AI

**C-MIR:** Conditional Multimodal Intervention Reliability. This is a working project label, not a claim that an acronym denotes a new method.

**Prepared:** November 30, 2026. Proposal only: no experiments have been run and no performance improvements are claimed.

## Recommendation

Choose this focused project over the earlier behavioral-bounds proposal for a rapid application portfolio. It involves developing and evaluating actual image-plus-clinical-data models and connects naturally to Jabbour's multimodal diagnosis, shortcut learning, and DEPICT work. It avoids requiring new clinician interaction data.

Do not pitch the broad claims “detecting modality conflict,” “conditional permutation,” “new fusion gating,” or “robustness to dependence shift” as original. Each has substantial existing literature. The candidate contribution is a carefully validated answer to a more specific question:

> Do case-conditioned interventions on nonclinical input cues provide information about the excess error caused by multimodal fusion, beyond confidence, disagreement, input quality, and ordinary interaction explanations—and does that information transfer to intervention families and clinical datasets not used to fit the reliability estimator?

This is a research bet with a concrete falsification test. A new publication claim requires a positive answer, or a sufficiently general and informative negative result. A small classifier study with extra perturbation plots would be incremental.

## 1. Scientific rationale and closest prior work

Jabbour et al.'s 2022 JAMIA study combines chest X-rays with structured EHR data to predict respiratory-failure causes. It establishes predictive value from combining modalities in its cohorts, while leaving the reliability of fusion on an individual case unresolved [1]. DEPICT changes image concepts through text-conditioned generation and measures changes in classifier performance; it explicitly requires effective generation and independently altered concepts. Its medical experiment notes possible changes in nontarget findings [2].

The research opportunity lies between these questions: learning that a model relies on an input cue does not establish whether that reliance worsens its predictions. Conversely, disagreement between modalities can reflect useful complementary information. These are methodological distinctions motivating this project, not additional findings attributed to Jabbour.

| Closest work | Established contribution | Consequence for C-MIR |
| --- | --- | --- |
| [1] Jabbour, Fouhey, Kazerooni, Wiens, Sjoding. *Combining chest X-rays and electronic health record (EHR) data using machine learning to diagnose acute respiratory failure*. JAMIA, 2022. [Source](https://arxiv.org/abs/2108.12530) | Multimodal prediction with internal and external cohort evaluation. | Reproduce the distinction between unimodal and fused models; do not claim that multimodal diagnosis itself is new. The original physician-reviewed internal labels should not be assumed openly downloadable. |
| [2] Jabbour, Kondas, Kazerooni, Sjoding, Fouhey, Wiens. *DEPICT: Diffusion-Enabled Permutation Importance for Image Classification Tasks*. ECCV, 2024. [Full text](https://arxiv.org/html/2407.14509v1) | Concept-based global importance using generated image permutations, including validation of intervention assumptions. | Extending the name or adding an extra modality is insufficient. C-MIR must connect a valid intervention signature with observed excess prediction loss. |
| [3] Chamma, Engemann, Thirion. *Statistically Valid Variable Importance Assessment through Conditional Permutations*. NeurIPS, 2023. [Proceedings](https://papers.neurips.cc/paper_files/paper/2023/hash/d60e14c19cd6e0fc38556ad29ac8fbc9-Abstract-Conference.html) | Conditional permutation importance addresses correlations and provides statistical variable-importance analysis. | Conditional permutation and its statistical motivation are established. No new conditional-randomization guarantee is claimed. |
| [4] Hessel, Lee. *Does my multimodal model learn cross-modal interactions? It's harder to tell than you might think!* EMNLP, 2020. [Proceedings](https://aclanthology.org/2020.emnlp-main.62/) | EMAP removes nonadditive interactions to assess their contribution to performance. | Interaction decomposition and testing against additive models are established. Include an additive model and EMAP as comparators. |
| [5] Lyu et al. *DIME: Fine-grained Interpretations of Multimodal Models via Disentangled Local Explanations*. AIES, 2022. [Author code](https://github.com/lvyiwei1/DIME) | Separates unimodal contributions and multimodal interactions for explanations. | A mixed finite-difference score is an audit component, not a standalone novelty claim. |
| [6] Liang et al. *MultiViz: Towards Visualizing and Understanding Multimodal Models*. ICLR, 2023. [Author code](https://github.com/pliang279/MultiViz) | Analyzes modality importance, interactions, representations, and predictions. | Representation visualization does not by itself identify harmful reliance; compare predictive value of the diagnostics. |
| [7] Makino, Wang, Geras, Cho. *Detecting incidental correlation in multimodal learning via latent variable modeling*. TMLR, 2023. [Author record](https://taromakino.github.io/publications/), [paper](https://openreview.net/pdf?id=QoRo9QmOAr) | Studies small-sample incidental correlations and modality underutilization using latent-variable modeling. | Multimodal shortcut detection is not an unoccupied topic. The indexed primary abstract was available; full OpenReview access was blocked. |
| [8] Tenali, Sidheekh, Mathur, Blasch, Kersting, Natarajan. *Context-specific Credibility-aware Multimodal Fusion with Conditional Probabilistic Circuits*. 2026 preprint, v2. [Full text](https://arxiv.org/html/2603.26629v2) | Models context-dependent source reliability and evaluates class-specific modality conflict. | “Learn which modality to trust in context” is already addressed. A reliability gate must be compared with context/quality/confidence baselines. |
| [9] Wu, Chan, Wang, Yin, Yu. *Cross-Modal Alignment via Variational Copula Modelling*. ICML, 2025. [Proceedings](https://proceedings.mlr.press/v267/wu25d.html) | Models cross-modal joint dependence and evaluates on MIMIC tasks. | Modeling dependencies, or using a copula, is not new. This is a possible stronger fusion comparator for the later chest study. |
| [10] Zhang, Huang, Wang, Kuruoglu. *Stable Spectral Copula Alignment for Robust Multimodal Learning*. ICML, 2026. [Proceedings](https://proceedings.mlr.press/v306/zhang26bo.html) | Studies robust alignment under a specified marginal-distortion regime with dependence diagnostics. | Do not claim a general new theory of multimodal dependence or deployment robustness. Its shift assumptions differ from arbitrary acquisition-cue changes. |
| [11] Buckley et al. *Multimodal foundation models exploit text to make medical image predictions*. Nature Communications, 2026. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13408344/) | Studies modality contributions and misleading textual context in medical image questions. | Demonstrating that misleading text can hurt predictions is already established. C-MIR needs prediction of excess loss under valid interventions, not another fabricated-vignette test. |
| [12] Yang et al. *Sensing Which Modality Matters: Evidence-Gated Regularization for Robust VLA Policies*. 2026 preprint. [Source](https://arxiv.org/abs/2609.03142) | Uses task-relevance signals to gate invariance/sufficiency regularization in robotics. | Evidence-gated nuisance invariance also exists outside medicine. A generic consistency penalty is not the proposed scientific contribution. |

Two additional overlap alerts were located: Raposo's 2026 *Modality-Aware Reliability: Test-Time Reliability Gating for Multimodal Clinical Decision Support under Modality Failure* [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6987420), whose indexed primary abstract describes clinical reliability gating but whose full PDF was blocked; and an indexed 2027 submission titled *Provably Robust Multimodal Fusion under Conditional Dependence Shift*, whose primary text was not verified. These prevent a broad novelty claim about reliability weighting or fixed-marginal dependence-shift bounds. Neither is used here as evidence of an uninspected theorem or as a reproducible baseline with verified available code.

## 2. Research question and falsifiable hypotheses

For a clinical photograph or radiograph and its associated structured clinical record, predict whether a frozen fused model has greater expected loss than a feasible, prespecified simpler model. Ask whether intervention measurements add information after conditioning on ordinary uncertainty and input quality.

**H1: Incremental information.** On held-out patients and a held-out intervention family, a reliability model given intervention features will rank positive excess-fusion-loss cases better than an otherwise identical model given unimodal/fused probabilities, disagreement, and quality features alone. Primary paired comparison: difference in excess-loss prediction error and benefit of the resulting decision rule; harmful-case AUROC/AUPRC are secondary. A prespecified target is at least 10% lower positive excess-loss burden at a matched fallback rate. This is a target, not an expected result.

**H2: Reliance is not harm.** A raw prediction-instability score or generic interaction magnitude will be less effective for predicting excess loss than the context-conditioned estimator, especially across strata where clinical metadata is genuinely helpful. Include all strata, rather than selecting only incorrect fused predictions.

**H3: Retain complementary information.** On an untouched evaluation set where ordinary fusion measurably improves on a prespecified simpler comparator, the intervention-informed decision rule will retain at least 90% of that measured gain while reducing loss under the prespecified shifts. If ordinary fusion has no gain, this retention hypothesis is not evaluable; do not claim retained synergy.

If H1 fails against a well-tuned nonintervention risk estimator, abandon the claim that the intervention machinery is useful. A publication-oriented negative result would need replication beyond one small dataset and a clear explanation of the failure.

## 3. Immediate data and task

**Core dataset: PAD-UFES-20.** The original [Mendeley release](https://data.mendeley.com/datasets/zr7vgbcyr2/1) is publicly downloadable under CC BY 4.0. It documents 2,298 clinical smartphone photographs, 1,641 lesions, 1,373 patients, clinical metadata, six diagnostic classes, and patient/lesion identifiers. These are clinical photographs, not dermoscopy images. Cancer diagnoses are biopsy-proven; some other diagnoses are clinical consensus [13].

Start with a binary cancer-reference endpoint: BCC/SCC/MEL versus the remaining reference classes. The latter include actinic keratosis; this is not a validated “safe to reassure” clinical group. Keep the six-class task as a secondary endpoint if class counts support meaningful evaluation.

Use clinically available fields after auditing the actual metadata: age, sex, lesion site and dimensions, symptoms, and relevant histories. Fit preprocessing within training folds. Exclude patient/lesion/image IDs, diagnosis fields, biopsy-confirmation status, filenames, and downstream information from model inputs. Use identifiers for grouping only. The full CSV/image join and counts remain to be validated during implementation; this review verified release documentation and the author's repository, not the complete image archive.

The biopsy indicator is particularly dangerous because the reference process differs by diagnostic class. A pathology-only sensitivity analysis is useful but changes the selected population; it is not automatically an unbiased gold-standard test.

**External extension without MIMIC:** SLICE-3D/ISIC 2024 supplies skin lesion crops, cancer labels and patient metadata, including patient IDs, age, sex, anatomic site and size [14]. Use only a harmonized set of clinically available fields for transport experiments. Report severe class imbalance, acquisition differences and label-process differences. Do not combine these datasets by randomly pooling photographs.

The official [ISIC data page](https://challenge.isic-archive.com/data/) lists the release and its terms. The full release has noncommercial/per-image licensing considerations; the [SLICE-3D Permissive subset](https://doi.org/10.34970/2024-slice-3d-permissive) is separately described as CC BY. Pin the exact chosen release and inspect its class/site coverage before promising an institution-held-out analysis. Exclude source attribution, precise diagnosis, biopsy/pathology details, algorithmic lesion-confidence fields and derived image-analysis features from the primary clinical-metadata branch. Analyze the latter separately if used.

**Chest extension:** MIMIC-CXR plus MIMIC-IV is the closer domain match to Jabbour, but both require approved PhysioNet access, training and a DUA [15,16]. If access is already approved, the chest task can replace the skin pilot as the main dataset. Otherwise it should not block the first experiment. Use a version-compatible join on subject/study/encounter identifiers and strictly pre-image clinical measurements. A report-derived radiographic-finding label is not a physician-adjudicated cause of respiratory failure. Do not claim replication of the original clinical endpoint using ICD codes or report labels.

## 4. Method: measure whether fusion hurts, not merely whether it changes

Train three models under the same patient splits: an image encoder with a classification head, a clinical-record model, and a compact fusion model. Start with a pretrained ResNet-18 or similar economical image encoder, a small clinical MLP plus a boosted-tree clinical baseline, and both late fusion and feature-concatenation fusion. Fine-tune the image encoder after the initial frozen-feature experiment. No large language model or diffusion training is required.

Let \(f_F(I,E)\) be the fused probability and \(f_U\) the best eligible simpler comparator selected on validation data. The comparator may be image-only or clinical-only, but it is fixed before test evaluation. Also compare a calibrated probability average. Never select the best model separately for each test patient using that patient's outcome.

For a binary endpoint, use Brier loss \(\ell(p,y)=(p-y)^2\) as the primary proper scoring loss. Define observed paired excess loss:

\[
\Delta_i=\ell(f_F(I_i,E_i),Y_i)-\ell(f_U(I_i,E_i),Y_i).
\]

Positive values mean fusion was worse on that labeled example. This paired loss is observable; the latent causal role of a natural feature is not. The decision target is conditional expected excess loss, not a guarantee that one individual case would be classified correctly.

### Intervention validity comes before the reliability score

Use a prespecified hierarchy:

1. **Exactly controlled nonclinical cues.** Add a source-style frame on a fixed canvas outside the original image, together with an explicitly simulated record-origin token appended to the metadata. Change these cues individually and jointly while leaving the original image pixels, clinical fields and reference label intact. All frame conditions use the same geometry and image scale. Include single-modality and cross-modal cue configurations, changing their association with the training labels. Source tokens are experimental additions, not observed hospital identifiers.
2. **Information degradation.** Blur, reduced resolution or dropped clinical measurements can remove genuine evidence. Evaluate these as robustness tests; do not call sensitivity to them a shortcut. The original diagnosis may stay fixed while the information available to the model changes.
3. **Natural shifts.** Evaluate original data from a second acquisition source or dataset, with no engineered nuisance labels. Claims here are predictive generalization claims. They do not establish which natural feature caused the failure.

Do not independently shuffle age, sex, symptoms, disease findings, or arbitrary patient records and declare the resulting examples valid counterfactuals. These can be genuine clinical information, and matching on a diagnostic class does not guarantee that a cross-patient combination is clinically coherent. Demographic variables are not automatically nuisances.

“Conditional” in the initial experiment means conditioning on the same underlying clinical case while changing explicitly known recording cues. It does not mean that the unobserved full clinical state has been recovered or that a conditional generator is known to be correct.

### Build an intervention profile

For each case, measure changes in predictions when valid image cues, record cues and both are altered. For two cue settings in each modality, compute a mixed contrast such as

\[
\Gamma_i=z_{11}-z_{10}-z_{01}+z_{00},
\]

where \(z_{ab}\) is a fused logit under the two cue settings with the actual clinical content fixed. Include main-effect changes, quantiles across prespecified cue draws, and sham/no-change measurements. A zero mixed contrast does not rule out main-effect shortcuts or guarantee invariant classification risk. The contrast is not a causal effect of disease and is not claimed as a new interaction formula.

Fit a small, cross-fitted reliability model

\[
\widehat\mu(v_i)\approx\mathbb E[\Delta_i\mid v_i],
\]

where \(v_i\) contains the intervention profile, ordinary confidence/disagreement, availability and quality features. The principal ablation removes only the intervention profile while leaving model capacity and all other features unchanged. Compare regularized linear models and a small boosted tree so results are not an artifact of a weak baseline.

Fit reliability targets on held-out/out-of-fold predictions from the underlying classifiers, not their training predictions. All reference labels used to fit or calibrate this model belong to training/calibration partitions. Computing a test-case profile must not use its diagnosis label or the true identity of its shortcut.

Use fusion when predicted excess loss is favorable; otherwise select the prespecified comparator. Tune this rule at fixed fallback rates on calibration data. This is automatic model selection, not clinician deferral. Generic gating is an evaluation vehicle, not the main novelty claim.

Only after the audit shows useful signals, consider fine-tuning the fusion representation with consistency under known nuisance interventions. Compare against ordinary augmentation using the exact same transformed samples and compute. The regularizer is a secondary engineering extension; generic invariance training is established prior work.

## 5. Experimental design

**Splits:** group by patient, keeping all lesions and repeated photographs together. Use five prespecified outer patient folds; preserve a separate calibration partition within each training fold. Use nested out-of-fold predictions for the reliability model. Give unpooled fold and class counts. Report uncertainty at patient level and, as a sensitivity analysis, lesion level.

**Intervention separation:** define the available transformations before evaluation. Fit the reliability model on some nuisance families and evaluate on a different family and correlation strength; separately hold out a classifier checkpoint or fusion architecture. Use fresh random assignments for each dataset partition. The risk estimator may know the allowed transformation procedure but must not receive experimental shortcut assignments or corruption labels as privileged test features.

**Controls:** include no injected cue, one-modality cue, two-modality cue, changed cue correlation, no-change sham, and irrelevant-source-token removal. An oracle that removes known injected cues is a diagnostic ceiling. If simply deleting an exposed source field solves the entire problem, do not claim that a sophisticated detector is clinically necessary. Native data and external results determine whether the contribution extends beyond the injection demonstration.

**Strong baselines:** image-only; clinical-only MLP and boosted trees; probability averaging; ordinary early/late fusion; confidence/entropy; ensemble variance where compute permits; unimodal disagreement; image quality/metadata availability; masking or modality dropout; unconditional permutation; conditional permutation where its assumptions and sampling procedure are specified; EMAP/DIME-style interaction diagnostics; context-aware reliability weighting; ordinary augmentation and consistency using identical edits. Give every diagnostic the same base model outputs and calibration budget. Do not call a casual reimplementation an exact reproduction of a method with a different task contract.

**Metrics:** primary excess Brier loss and Brier loss of the final model-selection rule; positive excess-loss burden at matched fallback rate; primary-task AUROC/AUPRC; cancer sensitivity at validation-selected specificity; calibration intercept/slope and Brier score; clean-data gain retained; worst environment; runtime and number of forward passes. An event such as “fusion wrong and comparator correct” is useful for interpretation but does not replace a proper scoring objective. ECE is secondary and depends on binning.

**Statistics:** paired patient-cluster bootstrap intervals for final differences; repeated random seeds describe optimization variability and do not create new independent patients. Prespecify one primary detector comparison and one primary operating point. Report all held-out nuisance families and architectures, including failed ones. No claim of conformal or distribution-free protection under an arbitrary unseen shift is made.

**Representation evidence:** report incremental fused performance over the calibrated additive baseline; perform EMAP-style removal of interactions; inspect whether nuisance information is decodable while distinguishing representation encoding from actual model reliance. Do not infer harmful clinical mechanisms from a linear probe alone.

## 6. What is identifiable and what is not

Randomizing an added source cue while retaining a case identifies the effect of that software-input manipulation on the model's output or loss for the sampled cases. This does not identify the effect of changing sex, aging, a medication, disease severity, or clinical workflow on a patient.

On untouched or external images, outcome labels allow direct evaluation of excess predictive loss and calibration. Their presence improves on a purely simulated clinician-response study, but label noise, verification bias and acquisition shift remain. No data here establish effects on clinician decisions, treatment or patient outcomes.

Known cue interventions establish a controlled failure mechanism, not the prevalence of that mechanism in real hospitals. A detector that works only on the cues used to construct it is a benchmark-specific detector. A natural shift can change case mix as well as acquisition; its effects should not be attributed solely to shortcuts.

## 7. Immediate implementation plan

| Time | Concrete work | Reviewable output |
| --- | --- | --- |
| First half-day | Obtain the original PAD release, inspect metadata/labels/IDs, audit duplicates and postdiagnostic fields, create patient-grouped folds. | Data card, class/patient counts, frozen split manifest. |
| Day 1–2 | Extract pretrained image features; fit image-only, clinical-only and simple fusion models with grouped validation. | Reproduced baseline table and error-overlap plot. |
| Day 3–4 | Implement the fixed-canvas and appended-record-cue factorial controls and sham conditions. | Prediction/loss changes with the clinical content held fixed. |
| Day 5–7 | Cross-fit the reliability model and its matched no-intervention ablation; test an unused intervention family. | First decisive result on whether intervention features add information. |
| Week 2 | Fine-tune the encoder, add stronger quality/ensemble/interaction baselines, inspect failed strata, repeat seeds. | An application-ready technical report with claims and limitations. |
| Weeks 3–6+ | Independent dataset/site validation, more mechanisms, and a chest X-ray/EHR replication if access permits. | Evidence supporting a substantially stronger paper submission. |

The timeline depends on download speed, GPU access, sample counts and debugging. The first frozen-feature baseline is feasible on modest hardware; fine-tuning and the full perturbation matrix benefit from one GPU. Do not download or train a diffusion model for the first result. Cache valid feature computations; pixel interventions must actually be evaluated through the image encoder rather than applied only after encoding.

Suggested package layout: `data_audit`, `splits`, `models`, `interventions`, `profiles`, `risk_estimation`, `evaluation`, and `configs`. Version the source data and dependencies, preserve patient partitions, record seeds/checksums, and produce figures from saved numerical outputs. Test grouping, unchanged core pixels/clinical fields, correct sham behavior, preprocessing fit isolation, and the absence of test-label access in profile construction.

## 8. Decision rules and publication path

Continue the intervention-based method if it provides useful held-out information beyond confidence/quality/disagreement, retains clinically useful context, and survives at least one genuinely different data source or acquisition condition. Abandon or substantially revise the central method if its apparent gain disappears with proper grouping, a strong risk-estimation baseline, held-out intervention families, or exclusion of postdiagnostic fields.

The application deliverable should be described as a preliminary multimodal reliability study, with honest observed results. A stronger journal paper would require a reproducible measurement contribution, substantial comparison with established diagnostics and fusion methods, adequate statistical precision, independent clinical-task validation, and a useful explanation of where the method fails. Artificial frames alone are not sufficient for a high-impact medical AI paper.

Potential journal fit, conditional on the eventual contribution, includes Medical Image Analysis or IEEE Transactions on Medical Imaging for substantive general methodology, and JAMIA or npj Digital Medicine for clinically grounded external validation. Journal quartiles depend on index, category and year; no current Q1 ranking or publication probability is asserted here. A top clinical-outcomes claim would require evidence beyond this project.

**Novelty assessment:** I did not verify an exact prior implementation of the complete proposed validation protocol and conditional excess-loss target. That is not proof of originality. Individual components are established; the scientific contribution must be demonstrated through the new question, rigorous controls, and transfer results. A claim of a new theorem, first-ever conditional reliability method, or first multimodal shortcut detector is not supported by this review.

## Data references

[13] Pacheco et al. *PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones*. Data in Brief, 2020. [Original data and license](https://data.mendeley.com/datasets/zr7vgbcyr2/1); [author repository](https://github.com/labcin-ufes/PAD-UFES-20); [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7479321/).

[14] *The SLICE-3D dataset: 400,000 skin lesion image crops extracted from 3D TBP for skin cancer detection*. Scientific Data, 2024. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11324883/); [official release index](https://challenge.isic-archive.com/data/); [permissive subset](https://doi.org/10.34970/2024-slice-3d-permissive).

[15] Johnson et al. [MIMIC-CXR v2.1.0](https://physionet.org/content/mimic-cxr/2.1.0/). PhysioNet, 2024.

[16] Johnson et al. [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/). PhysioNet, 2024.
