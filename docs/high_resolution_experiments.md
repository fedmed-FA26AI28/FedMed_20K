# High-resolution CNN experiments and BatchNorm inference

This workflow implements the testing requirements in the original capstone
specification: centralized / FedAvg / improvement comparisons, Dirichlet alpha,
classification and efficiency metrics, fairness, ablations, error analysis, and
reproducible configurations. It prepares experiments; it does not assert that
FedBNS will outperform any baseline. The current CNN remains the backbone.

## Data and model

- BloodMNIST: 8 classes, RGB. OrganAMNIST: 11 classes, grayscale replicated to
  three channels. Original train / validation / test boundaries remain separate.
- `image_size: 128` and `224` select the actual corresponding MedMNIST+ NPZ
  archive. Training does not enlarge the 28-pixel images. The official API also
  supports 28 and 64; existing entry points retain the 28-pixel default.
- High-resolution NPZ members are streamed into `.npy` files under
  `<data_root>/npy_cache/`, then opened read-only with NumPy memory mapping.
  Workers share file-backed pages instead of each decoding a full image array.
  A file lock protects preparation. The extracted cache needs disk space in
  addition to the downloaded archives. Keep `num_workers: 0` initially.
- The architecture is Conv32 + BN + ReLU + max-pool, Conv64 + BN + ReLU +
  max-pool, **adaptive average pool to 4 x 4**, FC500, FC(classes).
  Both convolutions remain 5 x 5, as before. All new baselines use the same
  `baseline_bn` backbone and pooling, including centralized training.
- Pooling adds no learned parameters. The classifier still receives 1,024
  features, keeping about 570,000 parameters for BloodMNIST at either
  resolution, instead of approximately 90 million with a direct 224-pixel
  flatten. Existing 28-pixel state-dict keys and shapes remain compatible.
- To isolate the effect of resolution against old 28-pixel results, repeat the
  28-pixel runs with these same optimizer, partition and augmentation settings.
  Do not attribute differences between unmatched historical runs to resolution.

Official reference: [MedMNIST](https://medmnist.com/) documents native size
variants. These are medical research benchmarks, not hospital deployment data.

## Matched comparisons and endpoints

The prepared default protocol uses four clients, full participation, 30 rounds,
one local epoch, batch size 32, SGD with learning rate 0.01, zero momentum and
weight decay, a fixed learning rate, and no augmentation. These are starting
settings to pilot, not a claim of optimal hyperparameters. Disable early
stopping in all fixed-budget comparisons. The main grid contains both datasets,
both resolutions, alpha 0.1 / 0.3 / 1.0, and seeds 42 / 43 / 44.

Each dataset / resolution / seed / client-count / partition combination has a
saved partition JSON reused by every strategy. The report records its SHA-256.
Training and test allocations are exhaustive and disjoint within each split.
The local test proportions follow the Dirichlet training proportions; no test
labels enter optimization. The IID reference uses balanced stratified splits;
alpha 1.0 is **not** called IID.

Primary results use the **last scheduled FL round** and the **last centralized
epoch**. Centralized epochs equal rounds times local epochs: this matches
per-sample passes through the training data, not wall time or optimizer steps.
The centralized model pools all training examples, making it an empirical
reference. FL is not required to beat it to demonstrate value.

Centralized `best_model.pth` is selected using validation data, even when test
curves are recorded. FL legacy `best_model.pth`, BTA and BMCTA remain
best-observed **test** artifacts. They are supplementary descriptive metrics;
use `final_model.pth` for the primary table. Do not tune alpha, stopping,
thresholds or hyperparameters using test curves. A future validation-based FL
selection protocol would need separate client validation splits.

## Metrics written by a federated run

Find these beside each server `fl_results.json`:

| Artifact | Contents |
| --- | --- |
| `experiment_metrics.json` | Protocol/hardware metadata, final round, convergence, communication, all confusion matrices |
| `classification_round_metrics.csv` | Accuracy, macro precision/recall/F1, weighted F1, balanced accuracy, client fairness, timing and payload per round |
| `classification_client_metrics.csv` | Each client's test sample count, loss and classification scores per round |
| `per_class_metrics.csv` | Precision, recall, F1 and support for every class, for clients and pooled evaluation |
| `communication_metrics.csv` | Actual serialized parameter payloads sent and received at the strategy boundary |
| Existing recorder outputs | BTA/BMCTA, client/epoch runtime, resource records, parameter updates and client drift |

Definitions:

1. Confusion matrices always use the dataset's full 8- or 11-class label map.
   Rows are true classes and columns are predictions. Undefined class precision
   and recall are zero. Macro precision/recall/F1 include all dataset classes,
   including classes absent from a particular client's test set. Consequently,
   client macro F1 may be small for clients assigned few labels; inspect support.
2. Pooled metrics are computed after **summing confusion matrices**, not by
   averaging client F1. Pooled accuracy is also sample weighted. Balanced
   accuracy averages recall only over classes with positive true support.
3. Fairness includes equal-client mean accuracy, worst/best accuracy, population
   variance/std and best-minus-worst gap over nonempty evaluated clients.
   Lower spread is useful only together with good mean/worst accuracy. These
   are client performance disparities, not demographic fairness measures.
   Centralized client fairness is left unreported: this workflow does not yet
   evaluate its pooled model separately on each simulated site's test subset.
4. Convergence is first observed test accuracy >= `target_accuracy` (default
   0.90). FL reports rounds, elapsed seconds and cumulative payload to target;
   centralized reports epochs and seconds. Unreached targets remain null,
   never zero. Set a justified target before the final runs. These test
   trajectories describe results and do not select checkpoints.
5. Communication counts the serialized Flower parameter tensors actually
   dispatched and returned: model weights, all transmitted BN tensors, control
   variates/deltas, and evaluation broadcasts. It includes NPY headers but
   excludes metric/config messages, gRPC framing, initialization RPCs, and
   network-level retransmission. Evaluation retries requested by the server
   count as additional downlink. This is **parameter payload**, not total
   on-wire network traffic. Local BN is excluded from aggregation, but the
   current client protocol still uploads it; no communication saving is assumed.
6. Runtime includes per-client training duration, total client training seconds,
   fit-phase wall time and elapsed time through each round's client evaluation.
   Centralized training time includes its per-epoch validation/test evaluation.
   Plot/export time is outside those durations. First-round setup and simulation
   lock waiting can affect timing; report the single-T4 simulation protocol.
7. Drift calculations compare shared **trainable non-BN weights**, excluding
   BN state and nontrainable buffers consistently across methods. Appended
   SCAFFOLD/FedBNS control deltas are not interpreted as model weights. Drift
   remains a diagnostic, not evidence by itself of better generalization.

Hardware, Python/package/CUDA versions, dataset, size, model, pooling, seed,
alpha, client count and key training settings are saved in the metadata and
per-job configuration. Keep configs, partition files, logs and checkpoints with
the results. The simulation protocol does not measure Jetson energy or establish
real hardware heterogeneity/straggler improvements.

## Running on Kaggle

Use a writable repository checkout, enable a T4 and Internet for initial data
downloads, and run commands from the repository root. Install the training
dependencies if the notebook image lacks them:

In a Kaggle notebook, install and launch with the same interpreter. Run this
Python cell once per fresh session:

```python
import subprocess
import sys

subprocess.run([
    sys.executable, "-m", "pip", "install",
    "medmnist>=3.0.0", "flwr>=1.15.0", "filelock",
    "numpy", "pandas", "scikit-learn", "matplotlib", "seaborn", "psutil", "PyYAML",
], check=True)
```

For a terminal, use `python -m pip install` with that terminal's experiment
interpreter. A standalone `pip` command can target a different environment.
The runner uses its own `sys.executable` for training workers and checks missing
training packages before launching them with `--execute`. This presence check
does not validate package versions or CUDA binary compatibility.

PyTorch/torchvision must match the notebook's CUDA environment. No GUI is needed.
The `experiments.simulation_client` wrapper serializes GPU train/evaluate work
with a file lock. Idle workers still consume RAM and some CUDA context memory.

Prepare the first run (writes configs and a manifest; no downloads/training):

```bash
python -m experiments.run_high_resolution --stage smoke
```

Run centralized + FedAvg + FedBNS for two rounds on BloodMNIST-128:

```bash
python -m experiments.run_high_resolution --stage smoke --execute
python -m experiments.summarize_high_resolution results/high_resolution/smoke
```

The notebook equivalent runs the summary only after successful training:

```python
from pathlib import Path
import subprocess
import sys

repo = Path("/kaggle/working/FedMed_20K")
subprocess.run([sys.executable, "-m", "experiments.run_high_resolution",
                "--stage", "smoke", "--execute"], cwd=repo, check=True)
subprocess.run([sys.executable, "-m", "experiments.summarize_high_resolution",
                "results/high_resolution/smoke"], cwd=repo, check=True)
```

If an earlier attempt failed immediately with `ModuleNotFoundError: medmnist`,
install it into the interpreter named in the traceback and rerun the same smoke
command. That import failure produced no trained results, so the prepared
manifest/configuration directories can be reused. A summary of zero verified
runs is the expected consequence of that failure, not an accuracy result.

Keep the smoke results out of the final research table. Check loss, confusion
counts, client participation, RAM/VRAM, runtime and checkpoint inference. Use a
**new output directory** after changing any setting. `--resume` skips only
verified completed jobs with the same configuration; it is not mid-round
recovery. Partial or failed comparisons stop the campaign and must be investigated.

Pilot one real main comparison before committing to the full workload:

```bash
python -m experiments.run_high_resolution --stage core --datasets bloodmnist --image_sizes 128 --seeds 42 --output_dir results/high_resolution/pilot --execute
```

This runs centralized and FedAvg/FedBNS at all three alphas. Then use the
measured time to budget the remaining stages:

| Stage | FL runs | Centralized runs | Purpose |
| --- | ---: | ---: | --- |
| `smoke` | 2 | 1 | Pipeline and memory check; two rounds |
| `core` | 72 | 12 | Two datasets x two resolutions x three alphas x three seeds; FedAvg vs FedBNS |
| `ablation` | 12 | 0 | BloodMNIST-128, alpha 0.1: FedAvg / FedBN / SCAFFOLD / FedBNS |
| `iid` | 12 | 0 | Both datasets at 128: true IID comparison |
| `clients` | 18 | 0 | BloodMNIST-128, alpha 0.1: 3 / 5 / 10 clients |

Some ablation cells repeat the core grid deliberately so each stage is
self-contained. Reuse an already completed matching core cell in the final
analysis instead of counting it as an extra independent seed. Ten processes
are a larger RAM/CUDA-context test; do that stage after smaller runs succeed.

```bash
python -m experiments.run_high_resolution --stage core --execute
python -m experiments.run_high_resolution --stage ablation --execute
python -m experiments.run_high_resolution --stage iid --execute
python -m experiments.run_high_resolution --stage clients --execute
python -m experiments.summarize_high_resolution results/high_resolution/core
```

The full grid is not guaranteed to fit one week of Kaggle quota. Prioritize
complete matched comparisons and mandatory ablations over a partially completed
large grid. Keep three seeds for the primary claim when feasible. If time forces
fewer settings, record which cells were omitted and limit the claim accordingly.
Do not present one seed as mean +/- std.

The summarizer writes `capstone_summary.csv`, `capstone_mean_std.csv`,
`top_confusions.csv`, and `incomplete_runs.csv` when applicable. It uses verified
complete results only. Seed std uses the sample formula; a single run has no
std. Convergence means include reached runs only, with their counts exposed;
report those counts rather than hiding failed-to-reach runs.

## What the BatchNorm problem actually is

BatchNorm stores learned scale/offset and running activation mean/variance.
FedBN and FedBNS keep that state local to each client, while aggregating the
remaining weights. Therefore the deployable classifier for site i is:

```text
shared final non-BN weights + site i's trained BN state
```

The saved server state contains the initial BN state, which these methods do
not train or aggregate. Loading that file by itself does not reproduce the
personalized classifiers evaluated during FL. That is a real checkpoint and
deployment issue. It does **not** prevent image classification.

The existing client evaluation already installs the shared non-BN weights while
preserving its BN, then evaluates that complete model. The client final checkpoint
after evaluation contains both pieces from the same round. Each checkpoint now
has a `.metadata.json` sidecar identifying dataset, resolution, pooling, site,
BN policy, and whether it is complete. Server FedBN/FedBNS files are explicitly
marked incomplete for direct prediction. Never combine weights and BN from
different rounds or sites without defining and evaluating that procedure.

Use a site's **final** checkpoint to demonstrate classification:

```bash
python -m experiments.predict --checkpoint <run>/clients/client_0/final_model.pth --image sample.png
```

Locate the actual client subdirectory in the generated run; legacy runner output
adds dataset / partition / strategy directories. Prediction reads the sidecar,
uses the correct normalization and class names, calls `model.eval()` and
`torch.inference_mode()`, and returns JSON with class scores. Grayscale organ
images use the same three-channel preprocessing as training. Complete
centralized/FedAvg/SCAFFOLD checkpoints are supported too.

In evaluation mode, these BN layers use saved running statistics and a single
image is supported. SCAFFOLD's control variates are training state, not an
inference requirement. See [PyTorch BatchNorm2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html).

### Dashboard prediction

On a local desktop, start `python run_dashboard.py` (or `run_dashboard.bat` on
Windows) and select **Predict Image** in the sidebar. This screen does not need
an active FL server or a new training run.

The desktop Python installation needs working Tcl/Tk libraries as well as
CustomTkinter. If startup reports `Cannot find a usable init.tcl`, repair that
Python installation's Tcl/Tk support or use an environment with working Tk;
installing `customtkinter` alone does not provide Tcl/Tk. The CLI prediction
command above does not require Tk.

1. Copy a completed checkpoint and its adjacent `.metadata.json` from Kaggle.
   For FedBNS/FedBN, use a site's `final_model.pth`, saved after final evaluation.
2. Select **Browse model**, then **Browse image** to choose an image from the
   matching benchmark dataset. The page displays the dataset, resolution,
   class count, checkpoint round and site context, with an image preview.
3. Select **Predict image**. The dashboard uses CPU inference in the Python
   environment selected in Settings, keeping the UI responsive. It shows the
   predicted class and scores for every dataset class. These probabilities are
   uncalibrated. Incomplete server checkpoints are rejected with an explanation.

The computer hosting inference can be the server PC. For FedBNS, the deployed
model still needs the selected site's BN state: call this **shared federated
weights with site-specific normalization**. A client final checkpoint includes
the shared classifier learned across clients; it is not a local-only baseline.
Every dataset class has an output even when that class is absent from the site's
training partition. Good accuracy on absent classes is possible but must be
measured, preferably against a model trained only on that client's data.

A new, unknown hospital has no trained local BN; evaluating a new-site
adaptation or BN-calibration policy would be a separate experiment. Do not
silently average BN or choose the site with the best test accuracy.

## Results and error analysis for the report

For every dataset / size / alpha / client-count cell, compare final accuracy,
macro F1, precision/recall, worst-client accuracy, client std, runtime and payload
across seeds. Report percentage-point differences from matched FedAvg seeds.
Use FedBN and SCAFFOLD ablations to establish which component helps: neither
component, BN only, control variates only, and both. If FedBNS is worse on some
settings, report it and restrict the contribution to the settings that support it.

Use final pooled confusion matrices and class support to discuss the most
frequent confusions and minority-class recall/F1. Inspect representative correct
and incorrect benchmark images yourself, explain plausible visual ambiguity,
and avoid clinical conclusions unsupported by the dataset. Numeric confusion
counts are generated; written interpretation and image selection still require
the completed real runs.

## Verification

For the corrected SCAFFOLD/FedBNS sample-weighted control protocol and the
matched seed-45 rerun, see [control_weighting_fix.md](control_weighting_fix.md).
Keep corrected and historical control-aggregation results separate.

```bash
python -m unittest discover -s tests -p test_high_resolution.py -v
python -m unittest discover -s tests -p test_prediction.py -v
python tests/rpc_smoke_high_resolution.py --output_dir results/synthetic_check
```

The unit suite covers fixed class maps, pooled F1, fairness, IID partitions,
native NPZ mapping, constant CNN parameter counts, validation checkpoint
selection, and two-client rounds for all four methods at 128/224. It verifies
serialized payload counts, non-BN drift records, local BN preservation, complete
checkpoint prediction, and rejection of incomplete server checkpoints. The
optional subprocess smoke uses tiny **synthetic** images to exercise centralized
training and actual Flower RPCs for FedAvg/FedBNS. Neither supplies scientific
accuracy results.
