# FedMedAI: Heterogeneous Edge-Device Federated Learning for Medical Image Classification

FedMedAI is a Federated Learning (FL) framework and desktop orchestration platform for medical image classification under severe non-IID data distributions (Practical, Pathological, and Dirichlet clinical partitions). It supports centralized upper-bound baselines, distributed physical multi-device execution across PC servers and NVIDIA Jetson edge nodes over LAN, automated multi-client simulation benchmarks, and a unified CustomTkinter live-monitoring dashboard.

---

## 1. Key Features

### MedMNIST Benchmark Datasets

MedMNIST datasets are downloaded automatically on first run via `medmnist>=3.0.0`. Grayscale datasets (`organamnist`) are automatically replicated from 1 to 3 channels and normalized to `[-1, 1]`.

| Dataset | Modality | Classes | Channels | Resolution |
| :--- | :--- | :---: | :---: | :---: |
| `pathmnist` | Colon Pathology | 9 | 3 (RGB) | 28 / 64 / 128 / 224 (default 28×28) |
| `bloodmnist` | Peripheral Blood Cells | 8 | 3 (RGB) | 28 / 64 / 128 / 224 (default 28×28) |
| `organamnist` | Abdominal CT Organs | 11 | 1 → 3 | 28 / 64 / 128 / 224 (default 28×28) |

### FL Aggregation Strategies (`algorithms/`)

- **`fedavg`**: Vanilla Federated Averaging (McMahan et al., 2017).
- **`fedprox`**: Proximal regularization for system heterogeneity (Li et al., 2020).
- **`fedbn`**: Local Batch Normalization for feature/domain shift across scanners and sites (Li et al., ICLR 2021).
- **`scaffold`**: Control variates for client drift correction (Karimireddy et al., ICML 2020).
- **`fedbns`** *(aliases: `proposed`, `fedbn_scaffold`, `bn_scaffold`, `scaffold_fedbn`)*: Dual-heterogeneity integration of FedBN and SCAFFOLD with Zero-Drift Masking on non-BN layers.
- **`fedsld`** *(alias: `fed_sld`)*: Shared Label Distribution with dynamic batch reweighting (Luo & Wu, IEEE ISBI 2022).
- **`fedsol`**: Stabilized Orthogonal Learning with proximal restrictions and SAM-style perturbations (Lee et al., CVPR 2024).
- **`fedswitch`**: Stage-Switching Balanced Aggregation via Client-Level $\varepsilon$-DP Label Histogram Estimation (Cacace et al., MICCAI 2026).

### Model Architectures (`models/`)

- **`baseline_bn`** *(default)*: Classic 4-layer CNN with Batch Normalization (~570K parameters; required for `fedbn` / `fedbns` local BN experiments).
- **`baseline`** *(aliases: `paper`, `classic_cnn`, `baseline_cnn`)*: Classic 4-layer CNN without Batch Normalization (~570K parameters, matching FedSLD ISBI 2022).
- **`mobilenet_v3_small`**: MobileNetV3-Small trained from scratch (~1.52M parameters, 34 `BatchNorm2d` layers for FedBN / FedBNS / Multi-BN inference).

### Non-IID Data Partitioning (`datasets/partition.py`)

- **`practical`**: Shards-per-class partitioning modeling clinical institution size disparity. Generalized for arbitrary $K \ge 1$ clients with exact FedSLD reproduction when $K = 12$.
- **`pathological`**: Class-subset assignment per client guaranteeing 100% class coverage without sample loss.
- **`dirichlet_X.X`**: Continuous label-distribution skew parameterized by $\alpha$ (e.g., `dirichlet_0.1`, `dirichlet_0.3`, `dirichlet_1.0`).

### Unified Desktop Dashboard

- **5 Workspaces**: `FL Server Control`, `FL Client Node`, `Visualization`, `Model Inference` (single-image prediction, full validation/test evaluation, and Multi-BN Min Entropy routing for FedBN/FedBNS), and `Settings & Hyperparams`.
- **Live Operations & Telemetry**: Auto-detected LAN/VPN IP with one-click copy, port conflict cleaner, pre-flight server ping tester, local partition/class inspector, hardware profile overrides (`pc`, `jetson_orin`, `jetson_nano`), and live CPU/RAM/GPU/VRAM telemetry.
- **UI & Plot Continuity**: High-DPI aware scaling, Light/Dark theme toggle, collapsible sidebar, pop-out `Live Console` with font scaling and server/client switcher, and seamless client plot history merging on mid-run reconnects.

---

## 2. System Requirements & Tech Stack

| Component | Specification |
| :--- | :--- |
| **Python** | Python 3.10 recommended (Python 3.8+ supported) |
| **FL & ML Stack** | `torch`, `torchvision`, `flwr>=1.15.0`, `medmnist>=3.0.0`, `numpy`, `scikit-learn>=1.0.0` |
| **Visualization & Config** | `matplotlib>=3.5.0`, `seaborn>=0.12.0`, `PyYAML>=6.0`, `psutil>=5.8.0`, `filelock>=3.0.0` |
| **Desktop GUI** | `customtkinter>=6.0.0`, `darkdetect>=0.8.0` |

---

## 3. Setup Guide

### 3.1. Clone the Repository

```bash
git clone https://github.com/fedmed-FA26AI28/FedMed_20K.git
cd FedMed_20K
```

### 3.2. Automated Setup (Recommended — `uv` + Auto PyTorch GPU)

The provided setup scripts automatically install [`uv`](https://docs.astral.sh/uv/) if missing, create a Python 3.10 virtual environment in `.venv`, install [`requirements.txt`](requirements.txt) with CUDA auto-detection (`--torch-backend=auto`).

- **Windows (PowerShell or CMD)**:
  Double-click [`setup.bat`](setup.bat) or run:
  ```powershell
  .\setup.bat
  ```
  > **Tip:** Double-clicking [`run_dashboard.bat`](run_dashboard.bat) also checks for `.venv` and triggers `setup.bat` automatically if no virtual environment exists.

- **Linux / macOS**:
  ```bash
  chmod +x setup.sh
  ./setup.sh
  ```

### 3.3. Manual Setup (Alternative via `pip` + `venv`)

If you prefer setting up the virtual environment manually without `uv`:

1. **Create and activate `.venv`**:
   - **Windows PowerShell**:
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

2. **Install PyTorch (CUDA or CPU)** from [pytorch.org](https://pytorch.org/get-started/locally/), then install the remaining dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### 3.4. Verify Installation

Activate `.venv` and run the verification checks:

```bash
python -c "import torch, flwr, medmnist, customtkinter; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Flower:', flwr.__version__, '| CustomTkinter:', customtkinter.__version__)"
python -m models.baseline_bn
```

---

## 4. Directory Layout

```text
FedMedAI_Study/
├── algorithms/                 # FL Strategy implementations
│   ├── __init__.py             # Strategy factory & STRATEGY_REGISTRY
│   ├── base.py                 # Base FL strategy class & metrics aggregation
│   ├── fedavg.py               # Vanilla FedAvg
│   ├── fedprox.py              # FedProx (proximal regularization)
│   ├── fedbn.py                # FedBN (local BatchNorm)
│   ├── scaffold.py             # SCAFFOLD (control variates)
│   ├── fedbns.py               # FedBNS (FedBN + SCAFFOLD)
│   ├── proposed.py             # Alias exports for FedBNS
│   ├── fedsld.py               # FedSLD (Shared Label Distribution)
│   ├── fedsol.py               # FedSOL (Stabilized Orthogonal Learning)
│   └── fedswitch.py            # FedSwitch (DP histogram stage-switching)
├── client/                     # FL Client execution & checkpointing
│   ├── client.py               # Main Flower client, CLI, & auto-resume logic
│   ├── train.py                # Local training loops & optimizer handlers
│   ├── evaluate.py             # Local evaluation routines
│   └── system_monitor.py       # Hardware resource & latency telemetry
├── configs/                    # YAML configuration files
│   ├── experiment.yaml         # Physical multi-device LAN & centralized config
│   ├── simulation.yaml         # Automated local simulation matrix config
│   └── jetson.yaml             # Hardware profiles (PC, Orin, Nano) & client registry
├── datasets/                   # Data loaders and non-IID partitioning
│   ├── medmnist_code.py        # MedMNIST loading, mmap, & transforms
│   └── partition.py            # Practical, Pathological, & Dirichlet partitioners
├── experiments/                # Experiment CLI entry points
│   ├── run_partition.py        # Standalone dataset partitioning CLI
│   ├── train_centralized.py    # Centralized upper-bound benchmark training
│   ├── run_simulation.py       # Automated multi-client simulation harness
│   └── simulation_client.py    # Serialized GPU worker for local simulations
├── gui/                        # CustomTkinter desktop orchestrator
│   ├── app.py                  # Main FLOrchestratorDashboard window
│   ├── config_manager.py       # Config persistence, LAN IP, port & venv helpers
│   ├── telemetry.py            # Live hardware & server ping monitor
│   ├── theme.py                # Light/Dark palettes & High-DPI scaling helpers
│   ├── components/             # Tabs, plot canvas, telemetry tables, log console
│   └── runners/                # Subprocess runner & live MetricStreamParser
├── inference/                  # Post-training model inference & evaluation engine
│   └── engine.py               # Checkpoint loading, single-image/dataset eval, Multi-BN routing
├── models/                     # Deep learning architectures
│   ├── baseline.py             # Classic 4-layer CNN (~570K params, no BN)
│   ├── baseline_bn.py          # Classic 4-layer CNN (~570K params, with BN)
│   ├── mobilenet_v3.py         # MobileNetV3-Small (from scratch)
│   ├── multi_bn.py             # Multi-BN Wrapper & Min Entropy routing for FedBN/FedBNS
│   ├── factory.py              # Model factory (get_model) & seed utilities
│   └── utils.py                # Parameter & BatchNorm mask utilities
├── monitoring/                 # Metrics recording & telemetry utilities
│   ├── metrics.py              # FL metrics recorder & publication plots
│   ├── dashboard.py            # Real-time monitoring utilities
│   ├── network.py              # LAN IPv4 detection & ping utilities
│   ├── power.py                # Edge power monitoring helpers
│   └── resource.py             # CPU/RAM/GPU usage sampling
├── scripts/                    # Cluster, inference, & figure helper scripts
│   ├── distribute_data.py      # SCP data partition distribution to Jetson nodes
│   ├── pack_multi_bn.py        # Pack legacy FedBN/FedBNS runs into Multi-BN .pth
│   ├── ping_clients.py         # Multi-client LAN latency sweep logger
│   └── generate_partition_figures.py # Publication-ready partition distribution plots
├── server/                     # FL Server execution
│   └── server.py               # FedMedAIServer (grace/retry eval, LR decay, early stop)
├── utils/                      # Shared utilities
│   └── path_utils.py           # Run directory & path sanitization helpers
├── requirements.txt            # Python package requirements
├── setup.bat / setup.sh        # Automated uv + PyTorch GPU environment setup
├── run_dashboard.bat / .sh/.py # Desktop GUI launchers
├── test.sh                     # Sequential multi-run FL benchmark script
├── test_centralized.sh         # Sequential multi-seed centralized benchmark script
├── run.md                      # Full CLI flags & detailed execution guide
└── LICENSE                     # MIT License
```

---

## 5. Configuration Overview

| Config File | Purpose | Key Settings |
| :--- | :--- | :--- |
| [`configs/experiment.yaml`](configs/experiment.yaml) | Physical LAN FL & Centralized defaults | `dataset`, `model`, `strategy`, `rounds`, `local_epochs`, `lr_mode`, `deployment_mode`, `centralized:` block |
| [`configs/simulation.yaml`](configs/simulation.yaml) | Local simulation benchmark grid | `datasets`, `partitions`, `strategies`, `num_clients`, `client_module`, `client_cpu_threads`, `auto_partition` |
| [`configs/jetson.yaml`](configs/jetson.yaml) | Hardware profiles & client ID mapping | `pc`, `jetson_orin`, `jetson_nano` (`batch_size`, `num_workers`, `pin_memory`) + `client_registry` (`0..11`) |

- **Learning Rate Modes (`lr_mode`)**: `fixed` (constant LR), `client_loss` (per-client `ReduceLROnPlateau`), or `server_decay` (step decay every `lr_decay_steps` rounds).
- **Evaluation Modes**: `local_test: true` tracks client-partitioned BTA/BMCTA; `server_eval: true` enables centralized global test evaluation on the server (uses Multi-BN `min_entropy` routing for `fedbn` / `fedbns`, and disabling `server_eval` disables both global eval and Multi-BN wrapping). Global eval accuracy and client BTA/BMCTA are recorded separately.

---

## 6. Usage & Quickstart Workflows

Always activate `.venv` before running CLI modules (`.\.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on Linux/macOS).

### 6.1. Desktop Dashboard (GUI)

Launch the unified CustomTkinter orchestrator:

- **Windows (1-Click)**:
  
  Double-click [`run_dashboard.bat`](run_dashboard.bat)

- **Linux / macOS**:

  ```bash
  chmod +x run_dashboard.sh
  ./run_dashboard.sh
  ```

- **Direct Python**:

  ```bash
  python run_dashboard.py
  ```

From the dashboard you can configure and launch the **FL Server Control** or **FL Client Node**, monitor real-time BTA/BMCTA/TA/MCTA and loss curves in **Visualization**, run single-image prediction and validation/test evaluation (including Multi-BN Min Entropy routing) in **Model Inference**, inspect deep hyperparameters in **Settings & Hyperparams**, open the pop-out **Live Console**, toggle Light/Dark mode, and run **Test** on your `.venv` dependencies.

### 6.2. Data Partitioning

Generate non-IID partition JSONs and distribution plots (also auto-generated automatically if missing when starting a simulation or client):

```bash
# Practical partition on PathMNIST for 12 clients with paired local test sets
python -m experiments.run_partition --dataset pathmnist --partition_mode practical --num_clients 12 --local_test

# Dirichlet (alpha=0.3) partition on BloodMNIST for 12 clients
python -m experiments.run_partition --dataset bloodmnist --partition_mode dirichlet_0.3 --num_clients 12 --local_test

# Pathological partition on OrganAMNIST for 5 clients
python -m experiments.run_partition --dataset organamnist --partition_mode pathological --num_clients 5 --local_test
```

### 6.3. Centralized Baseline Training

Train a centralized upper-bound model on the full dataset:

```bash
python -m experiments.train_centralized --dataset pathmnist --model baseline_bn --epochs 100 --batch_size 256 --lr 0.01
```

### 6.4. Real Multi-Device Deployment (Physical Clients over LAN)

1. **Start the FL Server** on the central machine:

   ```bash
   python -m server.server --config configs/experiment.yaml
   ```

2. **Start the FL Clients** on each physical node (replace `192.168.1.100:8080` with your server's LAN IP):

   ```bash
   # PC client (Client 0)
   python -m client.client --config configs/experiment.yaml --client_id 0 --server_address 192.168.1.100:8080

   # NVIDIA Jetson Orin client (Client 1)
   python -m client.client --config configs/experiment.yaml --client_id 1 --server_address 192.168.1.100:8080 --device_type jetson_orin
   ```

   > **Note:** `--auto_resume` is enabled by default so a disconnected client automatically resumes local state at Round $> 1$. Pass `--no-auto_resume` (or set a new `--name`) when starting a clean experiment on the same `client_id`.

### 6.5. Automated Multi-Client Simulation & Batch Benchmarking

Run an automated multi-client simulation from [`configs/simulation.yaml`](configs/simulation.yaml):

```bash
python -m experiments.run_simulation --config configs/simulation.yaml
```

---

## 7. Output Artifacts

| Mode | Output Directory | Key Files Generated |
| :--- | :--- | :--- |
| **Centralized** | `results/centralized/<run>/` | `best_model.pth`, `training_curves.png`, `confusion_matrix.png`, `per_class_metrics.png`, `centralized_results.json`, `summary_card.png` |
| **Federated (Server)** | `results/federated/<strategy>/<run>/` | `best_model.pth`, `final_model.pth` (single-file Multi-BN checkpoints for FedBN/FedBNS), `fl_results.json`, round CSV metrics, comparison plots, and FedBN/FedBNS `confusion_matrix.png` & `per_class_metrics.png` |
| **Federated (Client)** | `results/clients/client_<id>/` | `latest_state.pt`, `latest_model.pth`, `best_model.pth`, local epoch/round & ping CSVs |
| **Simulation** | `results/simulation/<run>/` | Per-run logs, aggregated summary CSVs, cross-strategy comparison curves & heatmaps |
| **Partitions** | `data/partitions/` | `partition_*.json` splits and `plots/dist_*.png` distribution figures |

---

## 8. Troubleshooting

- **PyTorch installed without CUDA (`CUDA: False`)**:
  Verify GPU drivers (`nvidia-smi`), then re-run `setup.bat` / `setup.sh` so `uv` reinstalls GPU PyTorch wheels (`--torch-backend=auto`). On Jetson, install NVIDIA's JetPack wheel instead of PyPI `torch`.
- **Port `8080` already in use**:
  Use the port conflict auto-cleaner in the Dashboard (`FL Server Control`), or pass `--port <PORT>` to `server.server` and update `--server_address`.
- **Client cannot connect to Server over LAN**:
  Ensure both machines are on the same LAN/VPN, allow inbound TCP traffic on port `8080` in the server firewall, and verify reachability via the Dashboard's pre-flight ping button or `python -m scripts.ping_clients --ips <SERVER_IP>`.
- **Out-of-Memory (OOM) on Jetson Nano 4GB**:
  Pass `--device_type jetson_nano` (loads `batch_size=16`, `num_workers=0`, `pin_memory=false` from [`configs/jetson.yaml`](configs/jetson.yaml)).
- **Client resumes an old run instead of starting fresh**:
  Pass `--no-auto_resume` or specify a unique `--name <run_name>` when launching `client.client`.

- For complete CLI option tables, advanced multi-device workflows, and simulation flags, see [`run.md`](run.md).
