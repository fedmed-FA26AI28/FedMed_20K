# FedMedAI: Execution and Run Guide

This document provides complete instructions for executing the **FedMedAI** system across four primary operational modes:

1. **Centralized Baseline Training on PC**: Train CNN models on the full dataset without federation to establish the empirical upper-bound benchmark.
2. **Distributed FL on Multiple Physical Devices (PC & Jetson Cluster)**: Run Federated Learning across real machines connected over local network (LAN) using TCP/gRPC sockets.
3. **Automated Multi-Strategy Simulation Benchmark**: Run automated multi-client FL simulations locally on a single machine across partition schemes and strategies.
4. **Post-Training Inference & Multi-BN Wrapper Demo**: Load standard checkpoints, single-client checkpoints, or combined Multi-BN Wrapper checkpoints (`FedBN` / `FedBNS`) in the Desktop GUI or Python API.

---

## 0. Prerequisites and Environment Setup

Activate the project Python virtual environment:

- **Windows PowerShell**:

  ```powershell
  .venv\Scripts\Activate.ps1
  ```

- **Linux (Ubuntu PC / Jetson)**:
  
  ```bash
  source .venv/bin/activate
  ```

Verify neural network architectures:

- **Baseline CNN** (~570K parameters, classic 4-layer CNN without BatchNorm matching FedSLD ISBI 2022):

  ```bash
  python -m models.baseline
  ```

- **BaselineBN** (~570K parameters, classic 4-layer CNN with BatchNorm for FedBN / FedBNS experiments):
  
  ```bash
  python -m models.baseline_bn
  ```

- **MobileNetV3-Small** (~1.52M parameters / ~5.94 MB checkpoint, 34 `BatchNorm2d` layers; `mobilenet_v3_small` trained from scratch):

  ```bash
  python -c "from models import get_model; m = get_model('mobilenet_v3_small', num_classes=8, input_size=(64, 64)); print(sum(p.numel() for p in m.parameters()))"
  ```

---

## 1. Centralized Baseline Training on PC

Centralized training optimizes the model on the full training set without partitioning, establishing the empirical upper bound for comparison against federated strategies.

### 1.1. Execution Examples

- **Default Execution** (100 epochs, batch size 256, initial lr 0.01):

  ```bash
  python -m experiments.train_centralized --config configs/experiment.yaml
  ```

- **Custom Hyperparameters** (e.g. 50 epochs on PathMNIST with AdamW optimizer):
  
  ```bash
  python -m experiments.train_centralized --dataset pathmnist --model baseline_bn --optimizer adamw --epochs 50 --batch_size 64 --lr 0.001
  ```

- **MobileNetV3-Small at Higher Resolution** (e.g. `224x224` PathMNIST with `mobilenet_v3_small`):

  ```bash
  python -m experiments.train_centralized --dataset pathmnist --img_size 224 --model mobilenet_v3_small --optimizer sgd --epochs 100 --batch_size 256 --lr 0.01
  ```

- **Sequential Centralized Benchmark Runner (`test_centralized.sh`)** (runs 5 seeds `42..46` sequentially on Linux/VM):

  ```bash
  ./test_centralized.sh -m mobilenet_v3_small -d pathmnist --img_size 224
  ```

- **Linux Background Execution (`nohup`)**:
  
  ```bash
  nohup python3 -m experiments.train_centralized --dataset pathmnist --epochs 100 --batch_size 256 > centralized.log 2>&1 &
  tail -f centralized.log
  ```

### 1.2. Output Artifacts

Artifacts are automatically saved to `results/centralized/<timestamp>/` (or `results/centralized/<name>/` when `--name` is provided):

- `best_model.pth`: Model weights achieving the highest validation accuracy.
- `training_curves.png`: Loss and accuracy curves across training and validation epochs.
- `confusion_matrix.png`: Test set confusion matrix.
- `per_class_metrics.png`: Per-class precision, recall, and F1-score chart.
- `centralized_results.json`: Complete metrics report and hyperparameters.
- `summary_card.png`: Visual executive summary card of the experiment.

### 1.3. CLI Options Reference for `experiments/train_centralized.py`

| Option | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--config` | `str` | `configs/experiment.yaml` | Path to YAML configuration file containing centralized settings (`centralized:` block). |
| `--name`, `-n` | `str` | `None` | Designated run identifier for the output folder name (`results/centralized/<name>/`). |
| `--output_dir`, `--save_dir` | `str` | `None` | Custom output directory to store centralized training artifacts. |
| `--dataset` | `str` | `pathmnist` | Dataset name: `bloodmnist`, `pathmnist`, `organamnist`. |
| `--img_size` | `int` | `28` | MedMNIST image resolution: `28`, `64`, `128`, or `224`. |
| `--model` | `str` | `baseline_bn` | Architecture: `baseline_bn`, `baseline`, or `mobilenet_v3_small`. |
| `--optimizer` | `str` | `sgd` | Optimizer type: `adam`, `sgd`, or `adamw`. |
| `--momentum` | `float` | `0.9` | Momentum factor when using `--optimizer sgd`. |
| `--epochs` | `int` | `100` | Maximum training epochs (early stopping automatically halts when validation loss plateaus). |
| `--batch_size` | `int` | `256` | DataLoader mini-batch size. |
| `--lr`, `--learning_rate` | `float` | `0.01` | Initial learning rate. |
| `--lr_patience` | `int` | `0` *(YAML; fallback `3`)* | Epochs without validation loss improvement before `ReduceLROnPlateau` decays LR (`0` = disabled). |
| `--lr_factor` | `float` | `0.5` | Multiplicative factor of learning rate reduction (`new_lr = lr * factor`). |
| `--min_lr` | `float` | `1e-6` | Lower bound for learning rate. |
| `--early_stop_patience` | `int` | `0` *(YAML; fallback `8`)* | Epochs without validation loss improvement before stopping training early (`0` = disabled). |
| `--augment` / `--no-augment` | `bool` | `False` *(YAML; fallback `True`)* | Toggle training data augmentation (Random Crop and Horizontal Flip). |
| `--random_crop` / `--no-random_crop` | `bool` | `False` *(YAML; fallback `True`)* | Toggle RandomCrop (reflection mode) with dynamic `padding=max(2, img_size // 14)` scaling across image sizes. |
| `--random_flip` / `--no-random_flip` | `bool` | `False` *(YAML; fallback `True`)* | Toggle RandomHorizontalFlip on training images. |
| `--seed` | `int` | `42` | Global random seed for reproducible initialization and data shuffling. |

---

## 2. Distributed FL on Multiple Physical Devices (PC & Jetson Cluster)

This operational mode deploys Federated Learning across multiple physical devices communicating over local network (LAN) via TCP/gRPC sockets.

```ps
       ┌────────────────────────────────────────────────────────┐
       │   FL Server (Central PC / Ubuntu Server)               │
       │   IP Address: 192.168.1.100 : 8080                     │
       └───────────┬────────────────────────────────┬───────────┘
                   │                                │
                   ▼ (LAN TCP/gRPC)                 ▼
      ┌─────────────────────────┐      ┌─────────────────────────┐
      │   Client 0 (PC Node)    │      │   Client 1 (Jetson Orin)│
      │   IP: 192.168.1.101     │      │   IP: 192.168.1.102     │
      └─────────────────────────┘      └─────────────────────────┘
```

### 2.1. Data Partitioning

Generate non-IID partition splits with paired local test sets on the server (or locally on each client machine):

- **Dirichlet Non-IID** ($\alpha = 0.3$, 3 clients):
  
  ```bash
  python -m experiments.run_partition --num_clients 3 --dataset bloodmnist --partition_mode dirichlet_0.3 --seed 42 --local_test
  ```

- **Practical Non-IID** (Simulating institution size disparity, 12 clients):
  
  ```bash
  python -m experiments.run_partition --num_clients 12 --dataset pathmnist --partition_mode practical --seed 42 --local_test
  ```

- **Pathological Non-IID** (Random class assignment, 12 clients):
  
  ```bash
  python -m experiments.run_partition --num_clients 12 --dataset organamnist --partition_mode pathological --seed 42 --local_test
  ```

- **Higher-Resolution MedMNIST Partitioning** (`--img_size` / `--image_size`: `28`, `64`, `128`, `224`):

  ```bash
  python -m experiments.run_partition --num_clients 12 --dataset pathmnist --img_size 224 --partition_mode practical --seed 42 --local_test
  ```

> **Note:** In MedMNIST, sample counts and label ordering are identical across `28`, `64`, `128`, and `224` — only pixel resolution differs. Partition filenames remain resolution-agnostic (`partition_<dataset>_<mode>_...json`) so existing partitions work for any `--img_size`, while `--img_size` downloads/loads the chosen resolution `.npz` and records `"img_size"` in the JSON metadata.

Partition artifacts are saved to `data/partitions/`:

- `partition_<dataset>_<mode>_localtest_seed<seed>_clients<num>.json`: Contains `client_indices` for training and `test_indices` for local client evaluation.

- `data/partitions/plots/dist_<dataset>_<mode>_localtest_seed<seed>_clients<num>.png`: Visual distribution comparison chart.

### 2.2. Server Execution (`server/server.py`)

1. Verify server LAN IP address (e.g. `192.168.1.100` via `ipconfig` on Windows or `hostname -I` on Linux).

2. Launch FL Server using `configs/experiment.yaml`:
  
   ```bash
   python -m server.server --config configs/experiment.yaml
   ```
  
   Or override parameters directly via CLI:
  
   ```bash
   # Launch Proposed Strategy (FedBNS = FedBN + SCAFFOLD) for 12 clients over 40 rounds:
   python -m server.server --strategy fedbns --model baseline_bn --rounds 40 --min_clients 12 --local_test --host 0.0.0.0 --port 8080

   # Launch FedBNS with MobileNetV3-Small at 64x64 resolution:
   python -m server.server --strategy fedbns --model mobilenet_v3_small --dataset pathmnist --img_size 64 --rounds 40 --min_clients 12 --local_test --host 0.0.0.0 --port 8080

   # Launch FedSOL Server (Self-Centered Optimization, rho=0.05, loss_type=kl):
   python -m server.server --strategy fedsol --model baseline_bn --fedsol_rho 0.05 --fedsol_loss_type kl --fedsol_temperature 3.0 --rounds 40 --min_clients 12 --local_test

   # Launch FedSwitch Server (Private Histogram Estimation, coverage=0.9, epsilon=1.0):
   python -m server.server --strategy fedswitch --model baseline_bn --fedswitch_coverage 0.9 --fedswitch_epsilon 1.0 --rounds 40 --min_clients 12 --local_test
   ```

### 2.3. Client Execution (`client/client.py`)

Run client instances on each physical machine pointing to the server address (Replace the `192.168.1.100` with your server ip):

- **Client 0 (PC Node)**:
  
  ```bash
  python -m client.client --config configs/experiment.yaml --client_id 0 --server_address 192.168.1.100:8080 --device_type pc
  ```

- **Client 1 (NVIDIA Jetson Orin)**:
  
  ```bash
  python3 -m client.client --config configs/experiment.yaml --client_id 1 --server_address 192.168.1.100:8080 --device_type jetson_orin
  ```

- **Client 2 (NVIDIA Jetson Nano)**:
  
  ```bash
  python3 -m client.client --config configs/experiment.yaml --client_id 2 --server_address 192.168.1.100:8080 --device_type jetson_nano
  ```

### 2.4. CLI Options Reference for Server & Client

#### Server Options (`server/server.py`)

| Option | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--config` | `str` | `configs/experiment.yaml` | Path to YAML experiment configuration file. |
| `--strategy` | `str` | `fedbns` | Aggregation strategy: `fedavg`, `fedprox`, `fedbn`, `scaffold`, `fedbns`, `proposed`, `fedsld`, `fedsol`, `fedswitch`. |
| `--dataset` | `str` | `pathmnist` | Dataset name: `bloodmnist`, `pathmnist`, `organamnist`. |
| `--img_size` | `int` | `28` | MedMNIST image resolution: `28`, `64`, `128`, or `224`. |
| `--model` | `str` | `baseline_bn` | Model architecture: `baseline_bn`, `baseline`, or `mobilenet_v3_small`. |
| `--partition_mode` | `str` | `practical` | Partition mode (`practical`, `pathological`, `dirichlet_0.3`, etc.). |
| `--partition_path` | `str` | `None` | Path to training partition JSON. If omitted, auto-resolved from dataset and partition mode. |
| `--rounds` | `int` | `40` | Total communication rounds. |
| `--min_clients` | `int` | `12` | Minimum connected clients required before each round starts. |
| `--local_epochs` | `int` | `5` | Local training epochs per client per round. |
| `--lr_mode` | `str` | `fixed` | Learning rate mode: `fixed`, `client_loss`, or `server_decay`. |
| `--learning_rate` | `float` | `0.01` | Initial base learning rate. |
| `--local_test` | `bool` | `True` | Track BMCTA and BTA on client-specific local test sets (required for FedBN and FedBNS). |
| `--server_eval` | `bool` | `False` | Evaluate global model on server test set each round (uses Multi-BN `min_entropy` for FedBN/FedBNS; `--no-server_eval` disables global eval & Multi-BN). |
| `--proximal_mu` | `float` | `0.01` | FedProx proximal penalty coefficient. |
| `--fedsld_epsilon` | `float` | `1e-6` | FedSLD smoothing epsilon for batch loss reweighting. |
| `--fedsld_reduction` | `str` | `mean` | FedSLD batch loss reduction mode (`mean` or `sum`). |
| `--fedsol_rho` | `float` | `2.0` | FedSOL SAM perturbation radius $\rho$. |
| `--fedsol_loss_type` | `str` | `kl` | FedSOL proximal discrepancy loss metric (`kl` or `l2`). |
| `--fedsol_temperature` | `float` | `3.0` | FedSOL softmax temperature $T$ for KL divergence. |
| `--fedsol_adaptive` / `--no-fedsol_adaptive` | `bool` | `False` | FedSOL adaptive perturbation radius. |
| `--switch_round` | `int` | `None` | FedSwitch fixed switching round $R^*$ (`None` to auto-compute via closed-form). |
| `--fedswitch_coverage` | `float` | `0.9` | FedSwitch target client coverage probability $\rho$ for closed-form $R^*$. |
| `--fedswitch_epsilon` | `float` | `1.0` | FedSwitch DP privacy budget $\epsilon$ for label histogram. |
| `--fedswitch_c_bound` | `int` | `50` | FedSwitch sensitivity clipping bound $C$ for DP Laplace noise. |
| `--clip_grad_norm` | `float` | `None` | Max gradient L2 norm for clipping (`None` disables clipping). |
| `--early_stop_patience`| `int` | `0` | Rounds without metric improvement before stopping (0 = disabled). |
| `--host` | `str` | `0.0.0.0` | Socket bind address. |
| `--port` | `int` | `8080` | Socket TCP port. |

#### Client Options (`client/client.py`)
| Option | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--client_id` | `int` | *(Required)* | Unique client identifier integer (0, 1, 2, ...). |
| `--server_address` | `str` | `127.0.0.1:8080` | Server LAN address in `<IP>:<PORT>` format (inherited from `server_address` in YAML). |
| `--config` | `str` | `configs/experiment.yaml` | Path to YAML experiment configuration file. |
| `--dataset` | `str` | `pathmnist` | Dataset name: `bloodmnist`, `pathmnist`, `organamnist`. |
| `--img_size` | `int` | `28` | MedMNIST image resolution: `28`, `64`, `128`, or `224`. |
| `--model` | `str` | `baseline_bn` | Model architecture: `baseline_bn`, `baseline`, or `mobilenet_v3_small`. |
| `--partition_mode` | `str` | `practical` | Partition mode (`practical`, `pathological`, `dirichlet_0.3`, etc.). |
| `--partition_path` | `str` | `None` | Path to partition JSON. If omitted, auto-detected from `data/partitions/`. |
| `--num_clients` | `int` | `12` | Total number of clients in partition split. |
| `--strategy` | `str` | `fedbns` | Client FL strategy (`fedavg`, `fedprox`, `fedbn`, `scaffold`, `fedbns`, `fedsld`, `fedsol`, `fedswitch`). |
| `--optimizer` | `str` | `sgd` | Client local optimizer: `adam`, `sgd`, or `adamw`. |
| `--fedsol_rho` | `float` | `2.0` | FedSOL SAM perturbation radius $\rho$. |
| `--fedsol_loss_type` | `str` | `kl` | FedSOL proximal discrepancy loss metric (`kl` or `l2`). |
| `--fedsol_temperature` | `float` | `3.0` | FedSOL softmax temperature $T$ for KL divergence. |
| `--fedsol_adaptive` / `--no-fedsol_adaptive` | `bool` | `False` | FedSOL adaptive perturbation radius. |
| `--clip_grad_norm` | `float` | `None` | Max gradient L2 norm for clipping (`None` disables clipping). |
| `--device_type` | `str` | `pc` | Hardware profile identifier: `pc`, `jetson_orin`, `jetson_nano`. Auto-detected from `configs/jetson.yaml`. |
| `--local_test` | `bool` | `True` | Load paired local test split for client evaluation. |
| `--batch_size` | `int` | `256` | DataLoader mini-batch size (set integer or null to inherit per-device profile). |
| `--num_workers` | `int` | `0` | DataLoader worker threads (0 is recommended for network clients). |
| `--no_save_metrics` | `flag` | `False` | Disable saving local CSV metrics and latency logs (saving is enabled by default). |

---

## 3. Automated Multi-Strategy Simulation Benchmark

The simulation harness ([`experiments/run_simulation.py`](experiments/run_simulation.py)) enables automated, multi-run benchmarking locally on a single machine across multiple datasets, non-IID partitions, and FL strategies using [`configs/simulation.yaml`](configs/simulation.yaml).

### 3.1. Supported Benchmark Strategies

| Strategy | Local BN (FedBN) | Control Variates (SCAFFOLD) | Addressed Challenge |
| :--- | :---: | :---: | :--- |
| `fedavg` | No | No | Baseline without heterogeneity compensation. |
| `fedprox` | No | No | Proximal regularization restricts client drift. |
| `fedbn` | Yes | No | Local Batch Normalization mitigates feature/domain shift. |
| `scaffold` | No | Yes | Control variates correct client drift from label non-IID. |
| `fedbns` (`proposed`) | Yes | Yes | **Proposed Strategy**: Synergistic integration of FedBN and SCAFFOLD. |
| `fedsld` | No | No | **Shared Label Distribution (FedSLD)**: Global marginal prior P~(y) estimation + dynamic mini-batch cross-entropy reweighting. |
| `fedsol` | No | No | **Self-Centered Optimization (FedSOL)**: ExpSAM adversarial proximal perturbation against frozen round-start global reference model. |
| `fedswitch` | No | No | **Stage-Switching FL (FedSwitch)**: Two-phase framework switching from balanced aggregation with DP Laplace noise to standard aggregation at round $R^*$. |

### 3.2. Running Simulations

- **Execute Default Simulation Grid**:
  
  ```bash
  python -m experiments.run_simulation --config configs/simulation.yaml
  ```

- **Single Fast Verification Run** (1 round, 2 clients, FedAvg):
  
  ```bash
  python -m experiments.run_simulation --rounds 1 --local_epochs 1 --num_clients 2 --strategies fedavg --partitions dirichlet_1.0
  ```

- **Paper Baseline Replication** (FedSLD Table 2: 12 clients, Practical partition, SGD lr=0.01, batch 256, 80 rounds):

  ```bash
  python -m experiments.run_simulation --datasets pathmnist --partitions practical --strategies fedavg --model baseline --optimizer sgd --learning_rate 0.01 --lr_mode fixed --batch_size 256 --rounds 80 --local_test
  ```

- **FedSOL Benchmark Run with AdamW** (40 rounds, PathMNIST, baseline_bn, ExpSAM rho=0.05, loss_type=kl):
  
  ```bash
  python -m experiments.run_simulation --datasets pathmnist --partitions practical --strategies fedsol --model baseline_bn --optimizer adamw --learning_rate 0.001 --fedsol_rho 0.05 --fedsol_loss_type kl --fedsol_temperature 3.0 --rounds 40 --num_clients 12 --local_test
  ```

- **FedSwitch Benchmark Run with DP Histogram** (40 rounds, PathMNIST, coverage=0.9, epsilon=1.0, C=50):

  ```bash
  python -m experiments.run_simulation --datasets pathmnist --partitions practical --strategies fedswitch --model baseline_bn --optimizer sgd --learning_rate 0.01 --fedswitch_coverage 0.9 --fedswitch_epsilon 1.0 --fedswitch_c_bound 50 --rounds 40 --num_clients 12 --local_test
  ```

- **FedBNS + MobileNetV3-Small at 64x64** (accumulated CM server eval + Multi-BN Wrapper checkpoint output):

  ```bash
  python -m experiments.run_simulation --datasets pathmnist --img_size 64 --partitions practical --strategies fedbns --model mobilenet_v3_small --optimizer sgd --learning_rate 0.01 --lr_mode fixed --batch_size 256 --rounds 40 --num_clients 12 --local_test
  ```

- **Sequential Benchmark Script (`test.sh`)** (runs 3 seeds `42..44` sequentially on Linux/VM):

  ```bash
  ./test.sh fedbns mobilenet_v3_small pathmnist practical --img_size 64
  ```

- **Benchmark Run with Optional Gradient Clipping** (e.g. clipping L2 norm to 1.0):

  ```bash
  python -m experiments.run_simulation --datasets pathmnist --partitions practical --strategies fedsol --model baseline_bn --optimizer adamw --clip_grad_norm 1.0 --rounds 40 --local_test
  ```

### 3.3. Simulation Output Structure

Simulation outputs are compiled in `results/simulation/<name_or_timestamp>/`:
- `simulation_summary.csv`: Aggregated accuracy, BMCTA, BTA, loss, and runtime metrics for all runs.
- `simulation_rounds_history.csv`: Round-by-round trajectory across all benchmarked configurations.
- `simulation_results.json`: Complete machine-readable metadata and results.
- `simulation_report.md`: Markdown summary report with leaderboard rankings.
- `<dataset>_compare_accuracy_curves.png`: Cross-strategy accuracy convergence curves.
- `<dataset>_compare_loss_curves.png`: Cross-strategy loss convergence curves.
- `<dataset>_compare_accuracy_barchart.png`: Comparison bar chart of final and peak test accuracy.
- `<dataset>_compare_runtime_barchart.png`: Runtime comparison bar chart.
- `<dataset>/<partition>/<strategy>/`: Individual run artifacts (models, CSVs, parameter dynamics; for `fedbn`/`fedbns`, also includes `confusion_matrix.png`, `per_class_metrics.png`, `classification_evaluation` in `fl_results.json`, and single-file Multi-BN `best_model.pth`/`final_model.pth`).

### 3.4. CLI Options Reference for Simulation (`experiments/run_simulation.py`)

| CLI Option | Config Key (`configs/simulation.yaml`) | Default | Description |
| :--- | :--- | :---: | :--- |
| `--config` | *(file path)* | `configs/simulation.yaml` | Path to YAML simulation config. |
| `--name`, `-n` | `name` | `None` | Custom output directory name (`results/simulation/<name>/`). |
| `--datasets` | `datasets` | `[pathmnist]` | List of datasets: `bloodmnist`, `pathmnist`, `organamnist`. |
| `--img_size` | `img_size` | `28` | MedMNIST image resolution: `28`, `64`, `128`, or `224`. |
| `--partitions` | `partitions` | `[practical]` | List of partitions: `practical`, `pathological`, `dirichlet_0.3`, `dirichlet_0.1`, `dirichlet_1.0`. |
| `--strategies` | `strategies` | `[fedbns]` | List of strategies: `fedavg`, `fedprox`, `fedbn`, `scaffold`, `fedbns` (`proposed`), `fedsld`, `fedsol`, `fedswitch`. |
| `--num_clients` | `num_clients` | `12` | Number of simulated clients participating in the federation. |
| `--rounds` | `rounds` | `80` | Total communication rounds per run. |
| `--local_epochs` | `local_epochs` | `5` | Local epochs per client per round. |
| `--batch_size` | `batch_size` | `256` | DataLoader mini-batch size. |
| `--model` | `model` | `baseline_bn` | Architecture: `baseline_bn`, `baseline`, or `mobilenet_v3_small`. |
| `--optimizer` | `optimizer` | `sgd` | Optimizer type: `adam`, `sgd`, or `adamw`. |
| `--learning_rate`, `--lr` | `learning_rate` | `0.01` | Base initial learning rate. |
| `--lr_mode` | `lr_mode` | `fixed` | LR scheduling mode: `fixed`, `client_loss`, `server_decay`. |
| `--local_test` | `local_test` | `True` | Partition test set across clients and record BMCTA / BTA. |
| `--server_eval` | `server_eval` | `False` | Evaluate global test set at server (uses Multi-BN `min_entropy` for FedBN/FedBNS; disables Multi-BN when false). |
| `--proximal_mu` | `proximal_mu` | `0.01` | Proximal penalty $\mu$ for FedProx. |
| `--fedsol_rho` | `fedsol_rho` | `2.0` | FedSOL SAM perturbation radius $\rho$. |
| `--fedsol_loss_type` | `fedsol_loss_type` | `kl` | FedSOL proximal discrepancy loss metric (`kl` or `l2`). |
| `--fedsol_temperature` | `fedsol_temperature` | `3.0` | FedSOL softmax temperature $T$. |
| `--fedsol_adaptive` / `--no-fedsol_adaptive` | `fedsol_adaptive` | `False` | FedSOL adaptive perturbation radius. |
| `--switch_round` | `switch_round` | `None` | FedSwitch fixed switching round $R^*$ (`None` to auto-compute). |
| `--fedswitch_coverage` | `fedswitch_coverage` | `0.9` | FedSwitch target client coverage probability $\rho$. |
| `--fedswitch_epsilon` | `fedswitch_epsilon` | `1.0` | FedSwitch DP privacy budget $\epsilon$ for label histogram. |
| `--fedswitch_c_bound` | `fedswitch_c_bound` | `50` | FedSwitch DP sensitivity clipping bound $C$. |
| `--clip_grad_norm` | `clip_grad_norm` | `None` | Max gradient L2 norm for clipping (`None` disables clipping). |
| `--client_module` | `client_module` | `client.client` | Subprocess client engine (`client.client` for parallel; `experiments.simulation_client` for GPU lock). |
| `--client_cpu_threads` | `client_cpu_threads` | `1` | PyTorch CPU threads per subprocess (prevents CPU thread thrashing). |
| `--timeout_per_run` | `timeout_per_run` | `0` | Maximum timeout seconds per run (<=0 disables timeout). |

---

## 4. FedBN / FedBNS Evaluation & Multi-BN Wrapper Inference

Because `fedbn` and `fedbns` (`proposed`) do not aggregate Batch Normalization (BN) layers on the server, FedMedAI handles evaluation and post-training inference specially:

### 4.1. Server Evaluation via Accumulated Client Confusion Matrices
- During federated evaluation, each `fedbn`/`fedbns` client evaluates on its local test partition (keeping its local BN statistics) and sends a `(C, C)` local confusion matrix (`confusion_matrix_json`) back to the server.
- The server sums all client confusion matrices element-by-element to reconstruct the full-test confusion matrix and computes **Accuracy**, macro-averaged **Precision**, **Recall**, **F1**, **Balanced Accuracy**, and per-class metrics.
- Per-round `eval_precision`, `eval_recall`, and `eval_f1_score` are written to `round_metrics.csv`, BTA and final reports are saved in `fl_results.json` (`classification_evaluation`), and BTA-round `confusion_matrix.png` + `per_class_metrics.png` are generated automatically.

### 4.2. Single-File Multi-BN Wrapper Packaging & Inference
- When `--server_eval` is enabled on `fedbn` / `fedbns`, the server caches each client's local BN parameters (`weight`, `bias`, `running_mean`, `running_var`, `num_batches_tracked`) from `fit()` updates, evaluates global test accuracy per round via Multi-BN `min_entropy` routing (recorded separately from client BTA/BMCTA), snapshots BN states at the best round, and saves `best_model.pth` and `final_model.pth` as a **single combined Multi-BN Wrapper checkpoint** (`wrapper_type="multi_bn"`). When `--no-server_eval` is set, Multi-BN caching, per-round Multi-BN global eval, and Multi-BN checkpoint wrapping are all disabled and plain `state_dict` checkpoints are saved.
- Individual client checkpoints (`clients/client_*/best_model.pth`) remain standard single-client models and can still be loaded independently for single-client inference.
- In the **Desktop Dashboard** (`python run_dashboard.py` -> **Inference** tab) or `inference.engine.ModelInferenceEngine`, loading a Multi-BN checkpoint automatically enables **Multi-BN Min Entropy Routing** for both **Single Image Prediction** and **Validation/Test Set Evaluation**:
  - **Min Entropy (`min_entropy`, default)**: Minimum Entropy / Confidence Routing — selects the client BN branch with the lowest Shannon entropy $H(p_k)$ (best suited for rare disease classes under Non-IID splits).

### 4.3. Packing Legacy FedBN / FedBNS Runs (`scripts/pack_multi_bn.py`)
For older `fedbn`/`fedbns` runs saved before Multi-BN server packaging was enabled, pack the shared server weights and per-client BN layers into one deployable `.pth` file:

```bash
# Auto-discover best_model.pth + clients/client_*/best_model.pth inside a run directory:
python -m scripts.pack_multi_bn --run_dir results/federated/fedbns/<run_name>

# Or specify explicit paths:
python -m scripts.pack_multi_bn --shared_ckpt path/to/best_model.pth --client_ckpts path/to/clients --output path/to/multi_bn_best.pth
```
