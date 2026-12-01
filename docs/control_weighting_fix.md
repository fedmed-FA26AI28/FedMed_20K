# Seed-45 control-weighting correction

The previous SCAFFOLD and FedBNS implementations averaged model updates by
training-set size but control updates by equal client weight. In the archived
BloodMNIST 128, seed 45, alpha 0.1 experiment, client 1 had 101/11959 training
images (0.8446%) but a 25% control coefficient.

## Corrected protocol

`control_aggregation: sample_weighted` is now the default in both strategies.
For fixed population training counts `n_i`, define `p_i = n_i / sum_j n_j`.
The server maintains `c = sum_i p_i c_i` by updating:

```text
c_new = c_old + sum_{i in responding clients} p_i * delta_c_i
```

Control weights use the full population denominator, including clients absent
from the round. Model updates retain the existing sample-weighted average over
responding clients. The capstone diagnostic uses full participation, where the
two sets of coefficients coincide. Under partial participation, this preserves
the population-control invariant; it does not establish an unbiased estimator
or convergence guarantee for arbitrary client-selection schemes.

Counts come from the training partition, checked against each client's reported
training count. The server uses logical client IDs rather than reconnectable
Flower proxy IDs. Direct Python callers without a partition may establish the
counts in a full first round; a partial first round without population counts
fails. Counts stay fixed thereafter. Corrected aggregation sorts updates by
logical client ID so RPC arrival order does not change accumulation order.

FedBNS still preserves local BN parameters and buffers and zeros their controls.
Its corrected mode removes server-only control clipping: clipping only `c`
would break the invariant above. The archived run never reached the old clipping
threshold. Client training, CNN, optimizer, learning rate and batch size are
unchanged. Malformed/nonfinite corrected-protocol payloads fail before control
updates rather than silently losing an already committed client delta. Restart
such an interrupted experiment in a fresh directory; transactional recovery of
lost client updates is outside this change.

This is a **sample-weighted adaptation of SCAFFOLD**, not an exact reproduction
of the original paper's uniform-client objective. Original SCAFFOLD uniformly
averages both model and control updates. See Algorithm 1 in the
[original paper](https://proceedings.mlr.press/v119/karimireddy20a/karimireddy20a.pdf).

For historical comparisons, choose `control_aggregation: legacy_uniform` or pass
`--control_aggregation legacy_uniform` to the high-resolution runner. This
retains the previous sample-weighted models, `1/N` control increments, and
FedBNS's per-layer norm-5 clipping. It deliberately retains the old inconsistency;
it is not a paper-faithful uniform-client implementation. Legacy mode retains
arrival-order accumulation and has no new bitwise-reproducibility guarantee.

## Fresh Kaggle diagnostic

Update the Kaggle checkout with this code first. From the repository root, run:

```bash
python -m experiments.run_high_resolution --config configs/diagnostic_seed45.yaml --stage ablation --output_dir results/high_resolution/diagnostic_seed45_weighted_v1
```

This prepares **four jobs, without training or downloading**: BloodMNIST 128,
seed 45, alpha 0.1, four clients, 30 rounds, FedAvg/FedBN/SCAFFOLD/FedBNS.
The config pins the archived partition SHA256:

```text
3582cafe192e770109fbf07ecbeffb04ce831dc681e3be3fa1bff475c0bdb2f9
```

To reuse the original partition, supply its actual path in the same command.
For the original Kaggle campaign location:

```bash
python -m experiments.run_high_resolution --config configs/diagnostic_seed45.yaml --stage ablation --output_dir results/high_resolution/diagnostic_seed45_weighted_v1 --partition_file results/high_resolution/diagnostic_seed45/partitions/bloodmnist_128/partition_bloodmnist_dirichlet_0.1_localtest_seed45_clients4.json --execute
```

`--partition_file` verifies dataset, partition mode, seed, client count and the
pinned hash, then copies the JSON into the new campaign's partition directory.
The archived source is preserved. Adjust only the source path if the old folder
is mounted elsewhere or contains an extra `kaggle/working/...` directory.
Without this option, the runner generates a partition using the same settings;
the server aborts before training if its hash differs. Do not remove the hash
check to force through a different partition.

After the four jobs finish:

```bash
python -m experiments.summarize_high_resolution results/high_resolution/diagnostic_seed45_weighted_v1
```

Do not reuse an old completed/partial run directory or client control state.
The runner disables client auto-resume. A configuration signature includes the
control mode, and completion checks require matching report metadata. General
high-resolution configs now also record the mode explicitly.

The report and summary identify `sample_weighted_controls_v1` versus
`legacy_uniform_controls_v0`. Old reports without a control-mode field are
labelled legacy by this repository's summarizer. Mean/std groups include the
protocol so the two versions cannot be silently pooled. Per-round metrics
include `server_c_norm` and `control_population_weight_sum`.

Compare final-round accuracy, macro F1, worst-client accuracy, client std and
the full trajectory against the archived diagnostic. Retain negative results.
This correction does not guarantee that FedBNS beats FedAvg, and stable server
ordering alone does not guarantee identical independent GPU runs. Repeat the
corrected seed-45 campaign once in another fresh directory if checking
repeatability; expand seeds/datasets only after the diagnostic is understood.
Do not select a new learning rate or checkpoint from held-out test accuracy.

## Recovering a Kaggle dataset download timeout

An HTTP 504 inside `prepare_native_cache`/`download_url` happens during dataset
preparation, before training. The final `CalledProcessError` only propagates
that download failure. High-resolution downloads now retry transient transport
errors three times (2 and 4 seconds between attempts). Downloads go to `.part`
and are renamed to the final NPZ only after torchvision verifies the official
MD5, so an interrupted transfer is not mistaken for a complete archive.
Retries do not guarantee availability of the remote host.

First update the checkout, then run this **Python notebook cell**. It checks
the usual previous-download location and attached Kaggle inputs for an official
BloodMNIST 128 archive. An input archive is linked into a writable working
directory; its extracted NPY cache is created there, not in the input mount.
If no local archive is found, download uses the bounded retry behavior. A
persistent failure stops before benchmark training; attach the official
`bloodmnist_128.npz` as a Kaggle input or retry with internet access later.

```python
import os
import subprocess
import sys
from pathlib import Path
from medmnist import INFO
from torchvision.datasets.utils import check_integrity

project = Path("/kaggle/working/FedMed_20K")
os.chdir(project)
sys.path.insert(0, str(project))
data = project / "data/medmnist"
data.mkdir(parents=True, exist_ok=True)
archive = data / "bloodmnist_128.npz"
md5 = INFO["bloodmnist"]["MD5_128"]

if archive.exists():
    if not check_integrity(str(archive), md5):
        raise RuntimeError(f"Existing {archive} fails the official MD5; preserve/replace it before retrying.")
else:
    candidates = [Path.home() / ".medmnist" / archive.name]
    candidates.extend(Path("/kaggle/input").rglob(archive.name))
    source = next((p for p in candidates if p.is_file() and check_integrity(str(p), md5)), None)
    if source:
        archive.symlink_to(source.resolve())
        print("Reusing official archive:", source)

from datasets.native_cache import prepare_native_cache
prepare_native_cache("bloodmnist", 128, data, download=True)

output = "results/high_resolution/diagnostic_seed45_weighted_v1"
subprocess.run([
    sys.executable, "-m", "experiments.run_high_resolution",
    "--config", "configs/diagnostic_seed45.yaml", "--stage", "ablation",
    "--output_dir", output, "--execute", "--resume",
], check=True)
subprocess.run([
    sys.executable, "-m", "experiments.summarize_high_resolution", output,
], check=True)
```

Use the versioned output directory above to preserve the old seed-45 results.
`--resume` skips matching verified complete jobs; it does not resume a partially
trained client or override a changed configuration. A previous attempt stopped
at dataset download has no training to resume. If using an already-running
notebook kernel after updating this code, restart it before this cell so Python
does not reuse an older imported dataset-loader module.

## Offline verification

```bash
python -m unittest discover -s tests -p test_control_weighting.py -v
python -m unittest discover -s tests -p test_high_resolution.py -v
python tests/rpc_smoke_high_resolution.py --output_dir results/control_fix_synthetic --strategies fedavg fedbn scaffold fedbns
```

The analytical tests check unequal-size aggregation, cancellation of the weighted
correction direction, multiple rounds, partial participation, arrival order,
BN preservation, legacy behavior, clipping, invalid input and protocol labels.
The optional smoke uses tiny synthetic NPZs and real Flower RPCs. These checks
provide implementation evidence, not benchmark accuracy results.
