# Capstone experiment and presentation checklist

Updated 3 December 2026. Compute: Kaggle T4; Jetson work follows the main study.
This is the tracking plan for the mentor feedback and the decisions made since
that review: keep the adaptive-pooling CNN, evaluate native 128/224 images, add
MobileNetV3 Small and a small ViT, and demonstrate classification.

Check an experiment after its required methods finish and record its evidence
level. Normally this requires the acceptance checks below. The Blood remainder
is an explicit **CSV-only exception**: checked items record reported completion
and checked summary values, not raw-artifact verification. An unchecked item is
remaining work. Reuse matching completed results and record their source paths.

Priority: **P0** = primary study; **P1** = requested extensions/demo; **P2** =
additional evidence if time remains. One-seed extensions are exploratory.

## At a glance

| Batch | Dataset(s) | Resolution | Methods | Initial seeds | Track below |
| --- | --- | --- | --- | --- | --- |
| E1 ablation | Blood | 128 | FedAvg, FedBN, SCAFFOLD, FedBNS | 42/43/44 | Section 3 |
| E1O follow-up ablation | OrganA | 128 | Add FedBN/SCAFFOLD; reuse E2 FedAvg/FedBNS | 42/43/44 | Section 3 |
| E2 main non-IID | Blood + OrganA | 128 | Centralized, FedAvg, FedBNS | 42/43/44 | Section 3 |
| E3 local-only | Blood + OrganA | 128 | Four isolated clients versus E2 | 42 | Section 3 |
| E4 resolution | Blood + OrganA | 224 | Centralized, FedAvg, FedBNS | 42 | Section 4 |
| E5 MobileNetV3 Small | Blood + OrganA | 224 | Centralized, FedAvg, FedBNS | 42 | Section 4 |
| E6 small ViT | Blood + OrganA | 224 | Centralized, FedAvg, SCAFFOLD | 42 | Section 4 |

E2 tests alpha 0.1/0.3/1.0; E1/E3/E4/E5/E6 use alpha 0.1. Extend the one-seed
batches to 43/44 for repeatability claims. The initial resolution comparison is
on CNN; it is not a full 128/224 sweep for all three backbones. E5/E6 also require
implementation before training. Blood and OrganA denote separate task federations.

## 1. Current position

- [x] Native MedMNIST+ 128/224 loading and memory-mapped cache are implemented.
- [x] CNN adaptive pooling is implemented; convolution and BN blocks remain.
- [x] Centralized and four-method FL experiment paths are implemented for CNN.
- [x] Classification, fairness, convergence, timing and payload reporting exist.
- [x] Sample-weighted control correction is implemented for SCAFFOLD/FedBNS.
- [x] Corrected BloodMNIST-128 seed-45 four-method diagnostic was run and audited:
  [findings](../results/high_resolution/seed45_weight_fix_analysis/findings.md).
- [x] CLI prediction and a dashboard **Predict Image** page exist for CNN.
- [x] BloodMNIST-128, alpha 0.1, seeds 42/43/44 have accepted four-method results
  under the corrected protocol.
- [x] OrganAMNIST-128 E2: all 21 raw runs verified (18 FL, three centralized).
- [x] BloodMNIST E2 remainder: all 15 expected CSV rows received and analyzed.
- [x] Record the Blood remainder as CSV-only: the user confirmed its raw artifacts
  were lost when the combined-dataset session exceeded the 12-hour limit. Raw
  verification is unavailable; repeating 15 jobs solely to recover files is not a priority.
- [ ] Diagnose the Organ centralized seed-43 final collapse before treating the
  centralized reference as reliable. Keep its completed original result visible.
- [ ] MobileNetV3 Small is supported throughout training, export and prediction.
- [ ] A small ViT is supported throughout training, export and prediction.
- [ ] Desktop prediction has been rehearsed with the actual final artifacts.

The seed-45 correction is active, but the final-round drop remains a stability
finding. It does not establish consistent superiority. Keep seed 45 as a
diagnostic; use the previously planned seeds 42/43/44 for the primary tables.

E1 was accepted on 2 December: 12/12 complete runs. FedBNS final accuracy is
84.79 +/- 2.04% versus FedAvg 83.35 +/- 5.96% (mean +/- sample SD, three seeds).
FedBNS wins two of three paired seeds, with 2.33 times the payload and substantial
late-round fluctuations. See the [audit and figures](../results/high_resolution/cnn_ablation_seeds42_44_analysis/findings.md).

E2 review on 3 December: FedBNS accuracy gains on Organ are +12.00 / +3.59 /
+0.69 percentage points at alpha 0.1 / 0.3 / 1.0, with wins on all three seeds
in each setting. Blood gains are +1.44 / -1.90 / -1.43 pp (last two summary-only).
Organ centralized seed 43 ends at 23.64%, with a simultaneous validation collapse.
See the [E2 audit and plots](../results/high_resolution/e2_cnn128_analysis/findings.md).

## 2. Freeze the protocol before bulk training — P0

- [ ] Record code commit, dependency versions, Kaggle GPU/VRAM and CUDA version.
- [ ] Fix primary seeds to **42, 43, 44**; retain unsuccessful completed seeds.
- [ ] Use four clients and full participation for the primary study.
- [ ] CNN: 30 rounds, one local epoch, batch 32, SGD, LR 0.01, no momentum or
  weight decay, fixed LR, no augmentation or early stopping, matching current config.
- [ ] Record dataset, native resolution, label map, train/validation/test sizes,
  alpha, actual per-client class counts and training sample counts.
- [ ] Reuse identical partition membership and initial weights across methods
  within each dataset/resolution/seed comparison. Compare partition contents
  across resolutions/backbones when isolating those effects.
- [ ] Keep official train/validation/test boundaries. Do not tune on test curves.
- [ ] Use `control_aggregation: sample_weighted` for SCAFFOLD and FedBNS; label
  SCAFFOLD as the **sample-weighted adaptation**, not an exact paper reproduction.
- [ ] Keep legacy control-protocol results separate from corrected main results.
  Old FedAvg/FedBN runs can be reused only after checking all relevant settings,
  partitions, initialization and code provenance; an old summary CSV is insufficient.
- [ ] Use the final scheduled FL round and final centralized epoch as the primary
  endpoint. Treat BTA/BMCTA and best-test checkpoints as supplementary only.
- [ ] Keep the existing prespecified 90% target for convergence reporting;
  mark failures to reach it as not reached. Do not alter it to improve test results.
- [ ] Fix one validation-based pilot policy for each new backbone, then freeze
  its settings before main runs. Do not assume CNN's LR suits pretrained models.
- [ ] Record pretraining and preprocessing. Use the same pretrained initialization,
  augmentation policy and tuning budget across methods within a backbone.
- [ ] Record equal per-sample training passes for centralized versus FL. This
  does not imply equal optimizer steps, wall time or compute cost.
- [ ] Inspect tiny/skewed clients and class support; do not replace an unfavorable
  partition after seeing its test accuracy.
- [ ] Set a GPU-hour budget and reserve time for analysis, demo and presentation.

Current FL reporting does not implement validation-based checkpoint selection.
Retain the fixed-final-round protocol unless a new validation procedure is
implemented and applied consistently to every affected comparison.

## 3. Primary CNN experiments — P0

### E1. Four-method ablation: BloodMNIST, 128, alpha 0.1

Each checkbox requires **FedAvg + FedBN + SCAFFOLD + FedBNS**. These identify
neither component, local BN only, control variates only, and both components.

- [x] E1-42: seed 42; accepted `bloodmnist_128_seed42` in the archive below.
- [x] E1-43: seed 43; accepted `bloodmnist_128_seed43` in the archive below.
- [x] E1-44: seed 44; accepted `bloodmnist_128_seed44` in the archive below.

Accepted [campaign archive](../results/high_resolution/cnn_ablation_weighted_v1_seeds42_44/results/high_resolution/cnn_ablation_weighted_v1_seeds42_44/)
contains the original manifest, all 12 runs and summaries. Its extra nesting
comes from the export; the original manifest still contains Kaggle paths.

This is 12 FL jobs as a standalone stage. Its six FedAvg/FedBNS jobs overlap E2:
count them once in the final dataset. If reusing E1 in E2, retain the original paths.

### E1O. OrganAMNIST follow-up ablation: 128, alpha 0.1 — P1

Added after reviewing E2 on 3 December. The strong Organ result needs a matched
ablation to distinguish local BN alone from the combined method's contribution.
Keep the full E2 grid in the report and label this as a targeted follow-up.

- [x] Reuse the six verified E2 Organ alpha-0.1 FedAvg/FedBNS runs.
- [ ] E1O-42: add FedBN + sample-weighted SCAFFOLD; folder: __________
- [ ] E1O-43: add FedBN + sample-weighted SCAFFOLD; folder: __________
- [ ] E1O-44: add FedBN + sample-weighted SCAFFOLD; folder: __________
- [ ] Verify actual partition hashes and initialization evidence against E2,
  with unchanged settings and final-round endpoints, before combining methods.
- [ ] Report whether FedBNS improves on FedBN, not only on FedAvg. If FedBN
  accounts for the gain, state that limitation of the combined-method contribution.

Only **six new jobs** are needed. Use the
[focused Organ ablation config](../configs/cnn_organ128_ablation_remaining.yaml).

### E2. Non-IID study: CNN, 128, both datasets

Each checkbox requires **FedAvg + FedBNS**. A centralized model is listed
separately because it has no client partition/alpha and is trained once per seed.

| Dataset | Alpha | Seed 42 | Seed 43 | Seed 44 |
| --- | --- | --- | --- | --- |
| BloodMNIST | 0.1 | E2-B01-42 | E2-B01-43 | E2-B01-44 |
| BloodMNIST | 0.3 | E2-B03-42 | E2-B03-43 | E2-B03-44 |
| BloodMNIST | 1.0 | E2-B10-42 | E2-B10-43 | E2-B10-44 |
| OrganAMNIST | 0.1 | E2-O01-42 | E2-O01-43 | E2-O01-44 |
| OrganAMNIST | 0.3 | E2-O03-42 | E2-O03-43 | E2-O03-44 |
| OrganAMNIST | 1.0 | E2-O10-42 | E2-O10-43 | E2-O10-44 |

- [x] E2-B01-42 — reuse the verified FedAvg/FedBNS runs from accepted E1-42.
- [x] E2-B01-43 — reuse the verified FedAvg/FedBNS runs from accepted E1-43.
- [x] E2-B01-44 — reuse the verified FedAvg/FedBNS runs from accepted E1-44.
- [x] E2-B03-42 — reported complete; CSV-only, raw artifacts lost.
- [x] E2-B03-43 — reported complete; CSV-only, raw artifacts lost.
- [x] E2-B03-44 — reported complete; CSV-only, raw artifacts lost.
- [x] E2-B10-42 — reported complete; CSV-only, raw artifacts lost.
- [x] E2-B10-43 — reported complete; CSV-only, raw artifacts lost.
- [x] E2-B10-44 — reported complete; CSV-only, raw artifacts lost.
- [x] E2-O01-42 — verified in accepted Organ archive below.
- [x] E2-O01-43 — verified in accepted Organ archive below.
- [x] E2-O01-44 — verified in accepted Organ archive below.
- [x] E2-O03-42 — verified in accepted Organ archive below.
- [x] E2-O03-43 — verified in accepted Organ archive below.
- [x] E2-O03-44 — verified in accepted Organ archive below.
- [x] E2-O10-42 — verified in accepted Organ archive below.
- [x] E2-O10-43 — verified in accepted Organ archive below.
- [x] E2-O10-44 — verified in accepted Organ archive below.
- [x] E2-C-B42 — centralized Blood; reported complete, CSV-only/raw artifacts lost.
- [x] E2-C-B43 — centralized Blood; reported complete, CSV-only/raw artifacts lost.
- [x] E2-C-B44 — centralized Blood; reported complete, CSV-only/raw artifacts lost.
- [x] E2-C-O42 — centralized Organ; verified completed final endpoint.
- [x] E2-C-O43 — centralized Organ; verified completed; final 23.64%, diagnostic open.
- [x] E2-C-O44 — centralized Organ; verified completed final endpoint.

Accepted [Organ archive](../results/high_resolution/cnn_organ128_core_weighted_v1/results/high_resolution/cnn_organ128_core_weighted_v1/)
and [Blood remainder summary](../results/high_resolution/cnn_blood128_remaining.csv).
The nine Blood remainder groups are tracked as completed at summary level with
an archival limitation. They have not passed the raw checks applied to Organ.
Use their available aggregate metrics; per-round/per-class reconstruction and
checkpoint inference are unavailable for these lost runs. E1 Blood and Organ
archives remain available for those analyses and the demo.

E2 contains 36 FL + 6 centralized jobs. E1 + E2 together require **48 unique
training jobs**, after accounting for the six shared E1/E2 runs. Alpha 1.0 is
less skewed than 0.1; it is not an IID partition.

After E1 there were 36 E2 jobs: Blood remainder (15) and Organ core (21).
All 36 are now reported in the supplied results. Organ is raw-verified; Blood
remains summary-only. No additional primary E2 training is requested at present.
Document the loss in the report's reproducibility limitations rather than
implying that the missing logs/checkpoints were verified.

### E3. Collaboration versus training alone — P1

Use CNN-128, alpha 0.1, initially seed 42, both datasets. Train one local-only
model per client using only its training indices: four independent models per
dataset. Keep the full dataset label head, initialization and per-sample training
budget matched to the federated comparison. E2 supplies the federated baselines.

- [ ] Implement/verify a partition-aware local-only runner and metric export.
  The current high-resolution campaign does not schedule this baseline.
- [ ] E3-B42: local-only clients 0/1/2/3 all finished; folder: __________
- [ ] E3-O42: local-only clients 0/1/2/3 all finished; folder: __________
- [ ] Evaluate local-only and federated models on identical held-out test samples
  per comparison. For FedBNS, fix each site's BN context in advance.
- [ ] Report local-site performance and a common-test evaluation separately.
- [ ] For an absent-class claim, evaluate classes absent from that client's
  training set on the common test set, with supports and per-class recall/F1.
  Its own skewed local test set may not contain those classes.
- [ ] State that a complete FedBNS client checkpoint contains shared federated
  weights; it is not the independently trained local-only baseline.
- [ ] P2: extend E3-B to seeds 43/44 before claiming repeatable collaboration gains.
- [ ] P2: extend E3-O to seeds 43/44 before claiming repeatable collaboration gains.

Initial E3 cost: **8 local training jobs**. One seed supports a case study, not
a general conclusion across partitions/seeds.

## 4. Resolution and backbone extensions — P1

Pilot seed 42 first. Extend to 43/44 when measured GPU time allows; complete
three seeds before claiming repeatable improvements for that extension. Do not
use E4/E5/E6 single-seed pilots as three-seed main results.

### E4. CNN, native 224, alpha 0.1

Each checkbox requires **centralized + FedAvg + FedBNS** for that dataset/seed.

- [ ] E4-B42 — required initial resolution comparison; folder: __________
- [ ] E4-O42 — required initial resolution comparison; folder: __________
- [ ] E4-B43 — three-seed extension; folder: __________
- [ ] E4-B44 — three-seed extension; folder: __________
- [ ] E4-O43 — three-seed extension; folder: __________
- [ ] E4-O44 — three-seed extension; folder: __________
- [ ] Compare 128 versus 224 at matched method, seed, partition and settings;
  report accuracy/F1, time, memory and payload. Higher resolution need not win.
- [ ] State that these are resized medical benchmark images, not a clinical
  validation study or proof of hospital readiness.

Initial cost: 6 jobs; complete three-seed cost: 18. The current `core` config
runs three alphas; create a focused alpha-0.1 config before launching this subset.

### E5. MobileNetV3 Small, native 224, alpha 0.1

- [ ] Add architecture support to model factory, entry points and campaign runner.
- [ ] Add architecture/pretraining/normalization metadata and checkpoint loading.
- [ ] Verify all BN layers are identified, kept local and excluded from controls
  under FedBNS; check the full model, not only the original CNN's BN names.
- [ ] Verify memory, runtime, finite controls, complete checkpoints and prediction
  with short synthetic/smoke checks before full training.
- [ ] Freeze the initialization, fine-tuning scope and validation-piloted settings.

Each experiment checkbox requires **centralized + FedAvg + FedBNS**.

- [ ] E5-B42 — initial pilot; folder: __________
- [ ] E5-O42 — initial pilot; folder: __________
- [ ] E5-B43 — three-seed extension; folder: __________
- [ ] E5-B44 — three-seed extension; folder: __________
- [ ] E5-O43 — three-seed extension; folder: __________
- [ ] E5-O44 — three-seed extension; folder: __________
- [ ] Compare FL methods within MobileNet, then compare backbone accuracy/cost
  separately. Do not credit pretraining improvements to FedBNS.

Initial cost: 6 jobs; three-seed cost: 18. MobileNet's BatchNorm permits the full
four-method ablation; extending that ablation is listed under P2.

### E6. Small standard ViT, native 224, alpha 0.1

- [ ] Choose and record a small architecture, e.g. DeiT-Tiny, pretrained weights,
  patch size, parameter count, input preprocessing and fine-tuning scope.
- [ ] Add architecture, entry-point, runner, metadata and prediction support.
- [ ] Verify the selected architecture's normalization layers. Standard ViT uses
  LayerNorm; it has no local BatchNorm component to test.
- [ ] Keep FedBN/FedBNS unavailable for BN-free models, or explicitly label a
  mathematically identical reduction; do not report duplicate methods as ablations.
- [ ] Freeze validation-piloted settings and complete memory/runtime smoke checks.

Each experiment checkbox requires **centralized + FedAvg + SCAFFOLD**.

- [ ] E6-B42 — initial pilot; folder: __________
- [ ] E6-O42 — initial pilot; folder: __________
- [ ] E6-B43 — three-seed extension; folder: __________
- [ ] E6-B44 — three-seed extension; folder: __________
- [ ] E6-O43 — three-seed extension; folder: __________
- [ ] E6-O44 — three-seed extension; folder: __________
- [ ] Present ViT as a BN-free backbone reference. Under otherwise identical
  aggregation, FedBN reduces to FedAvg and FedBNS reduces to SCAFFOLD when no BN
  exists. A new transformer-specific improvement would be additional research.

Initial cost: 6 jobs; three-seed cost: 18. Do not add arbitrary BN layers merely
to retain the FedBNS label. A ViT at 128 would also require an explicit pretrained
positional-embedding/input-size policy; it is not part of the initial extension.

## 5. Acceptance checks and metrics — repeat for every experiment group

- [ ] All required methods and seeds have complete logs and final artifacts;
  for FL, every scheduled round has the expected fit/evaluation clients and no
  unresolved failures. Download failures and two-round smoke tests are not results.
- [ ] Configurations, partition JSON, hashes, metadata and code version match
  the intended comparison; verify actual class counts, not alpha alone.
- [ ] Final checkpoints and metadata are saved, load successfully and have the
  intended shared weights/site BN context. Predictions are finite and correctly labelled.
- [ ] Export final pooled accuracy, macro precision, macro recall and macro F1;
  retain weighted F1, balanced accuracy and per-class support as supporting metrics.
- [ ] Derive pooled F1 from summed confusion matrices, not average client F1.
- [ ] Export equal-client mean, worst-client accuracy, client standard deviation
  and best-minus-worst gap. Inspect supports and the documented absent-class policy.
- [ ] Export rounds/epochs, total training/evaluation time and per-client training
  durations. State the centralized-versus-FL timing boundaries.
- [ ] Export cumulative parameter payload in bytes/MB/GB with units defined,
  including control-variate tensors and evaluation broadcasts as measured.
  Label it parameter payload; it excludes transport overhead and is not total wire traffic.
- [ ] Export rounds/time/payload to the prespecified target and number of seeds
  reaching it. Never substitute zero for an unreached target.
- [ ] Record CPU/RAM/GPU/VRAM where available. The code/hardware metadata alone
  does not establish peak-memory or energy measurements.
- [ ] Keep logs and any non-BN trainable-weight drift diagnostics; do not treat
  BN buffers or appended control deltas as ordinary model updates.
- [ ] Run the campaign summarizer; reconcile verified-run counts and missing runs.
- [ ] Copy the full result folder out of Kaggle, not only the summary CSV.
- [ ] For future long campaigns, split by dataset/seed into unique output folders
  and persist/download each finished batch with a buffer before the session limit.
  Save completed runs before starting the next batch; a zip only in the same
  temporary session does not by itself ensure an external copy exists.
- [ ] Add the accepted result path to this tracker and to one canonical run index.

Per-run metadata/config should expose dataset, resolution, backbone, pretraining,
normalization, partition, alpha, seed, client count, rounds/local epochs, optimizer,
LR/schedule, batch size, augmentation, protocol, hardware and package versions.
Do not report centralized site fairness without evaluating its model on the
corresponding site test subsets; the current centralized workflow leaves it blank.

## 6. Mandatory analysis and final tables — P0

- [ ] Create one canonical index with a unique row per accepted experiment;
  deduplicate E1/E2 overlaps and exact repeats. Keep source paths and protocol IDs.
- [ ] Table: CNN final accuracy/precision/recall/F1 across alpha and both datasets.
- [ ] Table: four-method ablation with the three primary seeds.
- [ ] Table: local-only versus federated collaboration case study.
- [ ] Table: matched 128/224 comparison, with the actual seed count stated.
- [ ] Table: MobileNet and ViT references, with pretraining and seed counts stated.
- [ ] Table: fairness, runtime, parameter payload and target-reached counts.
- [ ] Report per-seed values, mean and sample SD for three-seed comparisons;
  report paired differences versus FedAvg and, for the ablation, versus FedBN.
- [ ] Do not mix across backbone, size, alpha, client count or control protocol
  in one mean. A repeated seed is not an additional independent seed.
- [ ] Plot final-test trajectories versus rounds and elapsed time as descriptive
  curves. Do not select checkpoints or tune settings from these test curves.
- [ ] Plot class distributions, per-client performance and final confusion matrices.
- [ ] Inspect minority/absent classes and a fixed selection of correct/incorrect
  held-out examples. Explain the main confusions with class support.
- [ ] Include the seed-45 late-round drop and client/class breakdown as a
  stability/error-analysis case. Separate measured facts from BN/drift hypotheses.
- [ ] Compare gains against additional runtime/payload. Report regressions too.
- [ ] Keep BTA/BMCTA separate from the primary final-round results.
- [ ] Write a bounded conclusion: observed improvements under stated settings;
  three seeds do not establish equivalence, non-inferiority or clinical validity.

## 7. Prediction demo and deployment explanation — P1

- [ ] Host two task-specific model choices: BloodMNIST (8 blood-cell classes) and
  OrganAMNIST (11 organ classes). These are separate federations/classifiers.
- [ ] Make dataset, backbone, input resolution, checkpoint round and site context
  visible in the demo, with correct class names.
- [ ] For FedBN/FedBNS, load final shared non-BN weights plus the same round's
  declared site's BN state; a complete client final checkpoint supplies both.
- [ ] Confirm incomplete server-only FedBN/FedBNS checkpoints are rejected.
- [ ] Rehearse loading each showcased backbone's checkpoint and adjacent metadata,
  selecting a held-out image, predicting one image and displaying all class scores.
- [ ] Keep preprocessing identical to training/evaluation and use evaluation mode.
- [ ] Fix the site context before seeing the true label or prediction. Do not pick
  the site/checkpoint giving the best test result for each image.
- [ ] Label scores as uncalibrated; describe blood-cell/organ classification,
  not general disease diagnosis or clinical decision support.
- [ ] Show representative success and failure examples, with ground truth kept
  separate from model output. Keep aggregate benchmark results visible too.
- [ ] Prepare a short recorded demo and offline sample images/checkpoints.
- [ ] Explain: server-hosted inference is possible; personalized normalization
  is part of the deployed model, and a new hospital needs a separately evaluated policy.

Do not mix two BloodMNIST clients with two OrganAMNIST clients in the current
single-head federation. Label spaces and head shapes differ. A shared encoder
with task-specific heads and aggregation would be a separate multitask project.

## 8. Optional experiments — P2, only after the main deliverables

- [ ] True IID reference at CNN-128, both datasets, seeds 42/43/44, FedAvg/FedBNS:
  12 FL jobs. Do not relabel alpha 1.0 as IID.
- [ ] Complete missing seeds 43/44 in E3/E4/E5/E6 before broadening the grid.
- [ ] CNN-224 at alpha 0.3 and 1.0, both datasets, three seeds, FedAvg/FedBNS:
  24 extra FL jobs after E4; reuse the same centralized models.
- [ ] MobileNet four-method ablation, alpha 0.1: add FedBN/SCAFFOLD to the matched
  existing FedAvg/FedBNS cells. Start with BloodMNIST; expand only if budget permits.
- [ ] MobileNet/ViT at 128 if a full two-resolution study for every backbone is
  required. Define pretrained ViT positional-embedding handling first; keep the
  methods, partitions and pretraining policy matched to each 224 comparison.
- [ ] Matched 28-pixel reruns if making a causal resolution-improvement claim
  against 28. Historical runs with other settings provide background only.
- [ ] One exact seed-45 repeat to investigate remaining reproducibility, if needed;
  retain both outcomes and do not count it as a new independent seed.
- [ ] Client-count study (3/5/10 clients), if needed after the fixed-four study.
- [ ] Predefined synthetic acquisition-shift study, if time permits. Dirichlet
  label skew alone does not establish scanner/domain-shift robustness.
- [ ] Jetson/PC deployment and matched hardware profiling, after the main work.
- [ ] If claiming system-heterogeneity improvement, define compute constraints,
  measure waiting/stragglers and matched wall time on the actual devices. Report
  energy only with an explicit measurement method and scope.

One serialized T4 simulation does not demonstrate cross-device energy savings
or straggler mitigation. Statistical heterogeneity is the primary claim this week;
there is no need to prove both heterogeneity categories for the mentor's request.

## 9. Workload and one-week order

These are training-job counts, not GPU-hour estimates. Jobs have different costs;
local-only jobs use less data. Counts exclude short smokes, tuning and seed-45 work.

| Family | Initial planned jobs | With three seeds throughout |
| --- | ---: | ---: |
| E2 CNN-128 main grid | 42 | 42 |
| E1 ablation, additional after E2 reuse | 6 | 6 |
| E1O Organ follow-up ablation, additional after E2 reuse | 6 | 6 |
| E3 local-only, four clients per dataset | 8 | 24 |
| E4 CNN-224, alpha 0.1 | 6 | 18 |
| E5 MobileNet-224, alpha 0.1 | 6 | 18 |
| E6 small ViT-224, alpha 0.1 | 6 | 18 |
| **Total unique jobs** | **80** | **132** |

The 3 December E1O follow-up adds six jobs to the previous 74/126 inventory.
E1+E2 now account for 48 reported unique jobs (33 raw-verified, 15 summary-only).
The initial inventory therefore has 32 planned new jobs left, excluding smokes,
diagnostics, tuning and any justified reruns. This is not a request to repeat E2.

This is a prioritized scope, not a promise that 80 jobs fit the remaining quota.
Before scheduling, estimate each family's cost from its own measured pilot
runtime and leave a buffer. Do not multiply one BloodMNIST CNN runtime by every
architecture/dataset. If quota is insufficient, reduce and document scope before
launching; preserve complete comparisons and required ablation/error analysis.

| Work window | Training | Code, analysis and demo |
| --- | --- | --- |
| Day 1 | E1 corrected CNN ablation | Freeze protocol; add MobileNet support |
| Day 2 | E2 CNN-128; pilot OrganAMNIST first | Add local-only export; audit completed runs |
| Day 3 | Finish E2; E3 local-only | Validate MobileNet; prepare focused configs |
| Day 4 | E4 resolution and E5 MobileNet pilots | Add/validate small ViT support |
| Day 5 | E6 pilots; highest-priority missing seeds | Freeze accepted run index; start final figures |
| Day 6 | Only essential recovery jobs | Final tables, error analysis, actual-checkpoint UI rehearsal |
| Day 7 | No new research scope | Report/slides, limitations, backup demo, presentation rehearsal |

If no repeatable FedBNS advantage appears, report that result and its conditions.
Do not keep adding seeds or changing the endpoint until a favorable result appears.

## 10. Immediate commands that work with the current CNN runner

Run from the repository root. In a Kaggle notebook, prefix terminal commands
with `!`, or use `subprocess.run([sys.executable, ...], check=True)` to keep the
same Python environment. Check dependencies/GPU before executing.

```bash
# E1: writes the manifest/configs; no training or downloads.
python -m experiments.run_high_resolution --config configs/high_resolution.yaml --stage ablation --seeds 42 43 44 --control_aggregation sample_weighted --output_dir results/high_resolution/cnn_ablation_weighted_v1_seeds42_44

# E1: execute the 12-job ablation in that fresh directory.
python -m experiments.run_high_resolution --config configs/high_resolution.yaml --stage ablation --seeds 42 43 44 --control_aggregation sample_weighted --output_dir results/high_resolution/cnn_ablation_weighted_v1_seeds42_44 --execute

# Summarize only after training succeeds.
python -m experiments.summarize_high_resolution results/high_resolution/cnn_ablation_weighted_v1_seeds42_44
```

E2 at 128 is available with `--stage core --image_sizes 128 --seeds 42 43 44`
and the general config. That unmodified stage is self-contained: it schedules
42 jobs, including six FedAvg/FedBNS jobs already present in E1. Reuse matching
results through a deliberate reduced config/canonical index if avoiding duplicate
training; `--resume` does not search other output directories automatically.

### Next batches after the accepted E1 results

Run the OrganAMNIST smoke first. These commands retain seeds 42/43/44 and the
corrected protocol. The smoke is excluded from final research tables. Execute
full batches sequentially in a single-GPU notebook and summarize each after it
finishes. No training was launched when this checklist was updated.

```bash
# Short OrganAMNIST pipeline/memory check: three jobs, two rounds/epochs each.
python -m experiments.run_high_resolution --config configs/high_resolution.yaml --stage smoke --datasets organamnist --image_sizes 128 --seeds 42 --output_dir results/high_resolution/organ128_smoke_weighted_v1 --execute

# Remaining BloodMNIST E2 cells: 15 jobs; accepted alpha-0.1 FL runs are reused in analysis.
python -m experiments.run_high_resolution --config configs/cnn_blood128_remaining.yaml --stage core --output_dir results/high_resolution/cnn_blood128_remaining_weighted_v1 --execute
python -m experiments.summarize_high_resolution results/high_resolution/cnn_blood128_remaining_weighted_v1

# OrganAMNIST E2: 21 jobs at alpha 0.1/0.3/1.0, including centralized models.
python -m experiments.run_high_resolution --config configs/high_resolution.yaml --stage core --datasets organamnist --image_sizes 128 --seeds 42 43 44 --output_dir results/high_resolution/cnn_organ128_core_weighted_v1 --execute
python -m experiments.summarize_high_resolution results/high_resolution/cnn_organ128_core_weighted_v1
```

The [focused BloodMNIST config](../configs/cnn_blood128_remaining.yaml) matches
E1's base training settings and schedules only missing E2 work. Review its prepared
manifest by omitting `--execute` if needed. Across folders, retain one canonical
analysis index containing the reused E1 cells and these new cells.

### Next after the E2 review on 3 December

Use the six-job Organ ablation while the centralized collapse is diagnosed and
MobileNet support is prepared. Existing E2 FedAvg/FedBNS results are reused during
analysis. Verify new partition hashes against E2 before combining the four methods.

```bash
python -m experiments.run_high_resolution --config configs/cnn_organ128_ablation_remaining.yaml --stage ablation --output_dir results/high_resolution/cnn_organ128_ablation_remaining_weighted_v1 --execute
python -m experiments.summarize_high_resolution results/high_resolution/cnn_organ128_ablation_remaining_weighted_v1
```

Retain the original centralized final result, and assess its validation-selected
checkpoint separately. Do not replace a failed final endpoint by a favorable test
round. A BN-statistics diagnostic needs training data only for calibration and a
declared evaluation policy; it is a separately labelled follow-up, not an invisible fix.

E3 needs a local-only workflow. Focused E4 needs its own stage config; E5/E6 need
backbone support first. The current CLI has no `--partitions` or `--model` override
for this campaign, so do not assume those subsets/backbones can be selected by
adding an unsupported flag.

Use fresh output directories when settings/code protocols change. Use `--resume`
only to skip verified completed jobs with matching configuration; it does not
resume partial training. Do not override the seed/dataset in
`configs/diagnostic_seed45.yaml`: it pins the specific archived partition hash.

The summarizer writes `capstone_summary.csv`, `capstone_mean_std.csv` and
`top_confusions.csv`; inspect `incomplete_runs.csv` when present. Preserve full
folders, including manifests, configs, partition JSON, logs and checkpoints.

## Supporting references

- [Current CNN experiment and BN-inference guide](high_resolution_experiments.md)
- [Control-weighting fix and corrected protocol](control_weighting_fix.md)
- [Current campaign configuration](../configs/high_resolution.yaml)
- [Earlier review plan](../../Final/FedBNS_One_Week_Plan.md) is background. Its
  ResNet proposal was replaced by the user's CNN/MobileNet/ViT decisions; its
  proposed validation-selected FL export is not the current fixed-final protocol.
- [Official MedMNIST data/class definitions](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py)
- [Official MobileNetV3 source: BatchNorm](https://docs.pytorch.org/vision/stable/_modules/torchvision/models/mobilenetv3.html)
- [Official standard ViT source: LayerNorm](https://docs.pytorch.org/vision/stable/_modules/torchvision/models/vision_transformer.html)

## Final handoff

- [ ] Every reported number links back to an accepted run and protocol.
- [ ] All primary tables identify actual seed counts and omitted experiments.
- [ ] Report explains dataset task, statistical-heterogeneity scope, pooling,
  control-weighting adaptation, personalization and test-selection limitations.
- [ ] Dataset/backbone comparisons and algorithm comparisons are distinguished.
- [ ] Code, full results, report/slides and demo artifacts are backed up together.
- [ ] Teammates can reproduce one accepted run and perform the offline demo.
