#!/bin/bash
# ==============================================================================
# FedMedAI: Sequential Multi-Run Benchmark Runner for Remote GPU VM
# ==============================================================================
# Quick Configuration Options:
# ------------------------------------------------------------------------------
# 1. Edit the defaults in configs/simulation.yaml (single source of truth), or override via CLI/env:
# 2. Pass as positional CLI arguments and/or flags when invoking:
#      ./test.sh "<strategy1>..." <model> "<dataset1>..." [partitions] [custom_base_name] [--img_size <28|64|128|224>] [--batch_size <N>] [--server_eval_every <N>] [--server_eval_batch_size <N>] [--config <path>]
#      e.g.: ./test.sh fedavg baseline organamnist
#      e.g.: ./test.sh fedavg baseline organamnist dirichlet
#      e.g.: ./test.sh fedavg baseline organamnist dirichlet_0.3
#      e.g.: ./test.sh fedavg baseline organamnist "practical dirichlet_0.3"
#      e.g.: ./test.sh "fedavg fedprox" baseline "organamnist pathmnist" dirichlet
#      e.g.: ./test.sh fedbns baseline_bn organamnist,pathmnist practical
#      e.g.: ./test.sh fedbns mobilenet_v3_small pathmnist practical --img_size 64 --batch_size 64
#      e.g.: ./test.sh fedbns mobilenet_v3_small bloodmnist dirichlet_0.3 --img_size 128 --batch_size 64 --server_eval_every 2
# 3. Or pass via environment variables:
#      PARTITION=dirichlet ./test.sh
#      IMG_SIZE=128 BATCH_SIZE=64 ./test.sh fedbns mobilenet_v3_small pathmnist practical
#      PARTITIONS="practical dirichlet_0.3" STRATEGIES="fedavg fedprox" ./test.sh
# ==============================================================================

set -eo pipefail

# ─── QUICK CHANGE PARAMETERS ──────────────────────────────────────────────────
# Defaults are loaded from configs/simulation.yaml, then overridden by env vars or CLI flags.

# Resolve Python interpreter for YAML loading & simulation execution
if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
else
    echo "Error: Neither 'python' nor 'python3' was found in PATH." >&2
    exit 1
fi

# Parse optional flags anywhere in arguments while preserving positional $1..$5
CONFIG_FILE_CLI=""
IMG_SIZE_CLI=""
BATCH_SIZE_CLI=""
SERVER_EVAL_EVERY_CLI=""
SERVER_EVAL_BATCH_SIZE_CLI=""
POSITIONAL=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            if [[ $# -lt 2 ]]; then
                echo "Error: $1 requires a file path." >&2
                exit 1
            fi
            CONFIG_FILE_CLI="$2"
            shift 2
            ;;
        --config=*)
            CONFIG_FILE_CLI="${1#*=}"
            shift
            ;;
        --img_size|--image_size|--img-size)
            if [[ $# -lt 2 ]]; then
                echo "Error: $1 requires a value (28, 64, 128, or 224)." >&2
                exit 1
            fi
            IMG_SIZE_CLI="$2"
            shift 2
            ;;
        --img_size=*|--image_size=*|--img-size=*)
            IMG_SIZE_CLI="${1#*=}"
            shift
            ;;
        --batch_size|--batch-size)
            if [[ $# -lt 2 ]]; then
                echo "Error: $1 requires a positive integer." >&2
                exit 1
            fi
            BATCH_SIZE_CLI="$2"
            shift 2
            ;;
        --batch_size=*|--batch-size=*)
            BATCH_SIZE_CLI="${1#*=}"
            shift
            ;;
        --server_eval_every|--server-eval-every)
            if [[ $# -lt 2 ]]; then
                echo "Error: $1 requires a positive integer." >&2
                exit 1
            fi
            SERVER_EVAL_EVERY_CLI="$2"
            shift 2
            ;;
        --server_eval_every=*|--server-eval-every=*)
            SERVER_EVAL_EVERY_CLI="${1#*=}"
            shift
            ;;
        --server_eval_batch_size|--server-eval-batch-size)
            if [[ $# -lt 2 ]]; then
                echo "Error: $1 requires a positive integer." >&2
                exit 1
            fi
            SERVER_EVAL_BATCH_SIZE_CLI="$2"
            shift 2
            ;;
        --server_eval_batch_size=*|--server-eval-batch-size=*)
            SERVER_EVAL_BATCH_SIZE_CLI="${1#*=}"
            shift
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

CONFIG_FILE="${CONFIG_FILE_CLI:-${CONFIG_FILE:-configs/simulation.yaml}}"

# Load default parameters from YAML config (single source of truth)
eval "$("$PYTHON_BIN" - "$CONFIG_FILE" <<'PYEOF'
import os, shlex, sys
cfg_path = sys.argv[1]
cfg = {}
if os.path.exists(cfg_path):
    try:
        import yaml
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as exc:
        print(f"echo {shlex.quote(f'[Warning] Failed to parse {cfg_path}: {exc}')} >&2")

def as_list_str(val, default):
    if val is None:
        return default
    if isinstance(val, (list, tuple)):
        return " ".join(str(x) for x in val)
    return str(val)

def as_bool_str(val, default="true"):
    if val is None:
        return default
    if isinstance(val, bool):
        return "true" if val else "false"
    return "true" if str(val).strip().lower() in ("1", "true", "yes", "on") else "false"

pairs = {
    "CFG_IMG_SIZE": str(cfg.get("img_size", cfg.get("image_size", 28))),
    "CFG_ROUNDS": str(cfg.get("rounds", cfg.get("fl_rounds", 80))),
    "CFG_BATCH_SIZE": str(cfg.get("batch_size", 256)),
    "CFG_LR": str(cfg.get("learning_rate", cfg.get("lr", 0.01))),
    "CFG_MOMENTUM": str(cfg.get("momentum", 0.9)),
    "CFG_WEIGHT_DECAY": str(cfg.get("weight_decay", 0.0001)),
    "CFG_OPTIMIZER": str(cfg.get("optimizer", "sgd")),
    "CFG_LR_MODE": str(cfg.get("lr_mode", "fixed")),
    "CFG_TIMEOUT": str(cfg.get("timeout_per_run", 0) or 0),
    "CFG_MODEL": str(cfg.get("model", "baseline_bn")),
    "CFG_DATASETS": as_list_str(cfg.get("datasets", cfg.get("dataset")), "bloodmnist"),
    "CFG_PARTITIONS": as_list_str(cfg.get("partitions", cfg.get("partition")), "practical"),
    "CFG_STRATEGIES": as_list_str(cfg.get("strategies", cfg.get("strategy")), "fedavg"),
    "CFG_LOCAL_TEST": as_bool_str(cfg.get("local_test"), "true"),
    "CFG_SERVER_EVAL": as_bool_str(cfg.get("server_eval"), "true"),
    "CFG_SERVER_EVAL_EVERY": str(cfg.get("server_eval_every", 1) or 1),
    "CFG_SERVER_EVAL_BATCH_SIZE": str(cfg.get("server_eval_batch_size", 256) or 256),
    "CFG_PROXIMAL_MU": str(cfg.get("proximal_mu", "")) if cfg.get("proximal_mu") is not None else "",
}
for k, v in pairs.items():
    print(f"{k}={shlex.quote(v)}")
PYEOF
)"

# Strategies: CLI $1 / env STRATEGIES / simulation.yaml strategies
read -r -a DEFAULT_STRATEGIES <<< "${CFG_STRATEGIES:-fedavg}"

RAW_STRATEGIES="${POSITIONAL[0]:-${STRATEGIES:-${STRATEGY:-}}}"
if [ -n "$RAW_STRATEGIES" ]; then
    CLEAN_STRATEGIES="${RAW_STRATEGIES//,/ }"
    read -r -a STRATEGIES <<< "$CLEAN_STRATEGIES"
else
    STRATEGIES=("${DEFAULT_STRATEGIES[@]}")
fi

TOTAL_STRATEGIES=${#STRATEGIES[@]}

MODEL="${POSITIONAL[1]:-${MODEL:-${CFG_MODEL:-baseline_bn}}}"  # baseline | baseline_bn | mobilenet_v3_small

# Datasets: CLI $3 / env DATASETS / simulation.yaml datasets
read -r -a DEFAULT_DATASETS <<< "${CFG_DATASETS:-bloodmnist}"

RAW_DATASETS="${POSITIONAL[2]:-${DATASETS:-${DATASET:-}}}"
if [ -n "$RAW_DATASETS" ]; then
    CLEAN_DATASETS="${RAW_DATASETS//,/ }"
    read -r -a DATASETS <<< "$CLEAN_DATASETS"
else
    DATASETS=("${DEFAULT_DATASETS[@]}")
fi

TOTAL_DATASETS=${#DATASETS[@]}

# Partitions: CLI $4 / env PARTITIONS / simulation.yaml partitions
# Supported options:
#   - 'practical'     : Clinical institution imbalance (FedSLD ISBI 2022)
#   - 'pathological'  : Class-subset non-IID
#   - 'dirichlet'     : Dirichlet non-IID (defaults to dirichlet_0.3)
#   - 'dirichlet_0.3' : Dirichlet with alpha=0.3
#   - 'dirichlet_0.1' : Dirichlet with alpha=0.1
read -r -a DEFAULT_PARTITIONS <<< "${CFG_PARTITIONS:-practical}"

# Smart detection of CLI $4 and $5 between Partitions and Custom Base Name:
ARG4="${POSITIONAL[3]:-}"
ARG5="${POSITIONAL[4]:-}"

RAW_PARTITIONS="${PARTITIONS:-${PARTITION:-}}"
CUSTOM_BASE_NAME="${BASE_NAME:-}"

is_partition_like() {
    local val
    val="$(echo "$1" | tr '[:upper:]' '[:lower:]')"
    [[ "$val" =~ practical|pathological|dirichlet ]]
}

if [ -n "$ARG4" ]; then
    if is_partition_like "$ARG4"; then
        RAW_PARTITIONS="$ARG4"
        [ -n "$ARG5" ] && CUSTOM_BASE_NAME="$ARG5"
    else
        CUSTOM_BASE_NAME="$ARG4"
        [ -n "$ARG5" ] && RAW_PARTITIONS="$ARG5"
    fi
fi

if [ -n "$RAW_PARTITIONS" ]; then
    CLEAN_PARTITIONS="${RAW_PARTITIONS//,/ }"
    read -r -a PARSED_PARTITIONS <<< "$CLEAN_PARTITIONS"
else
    PARSED_PARTITIONS=("${DEFAULT_PARTITIONS[@]}")
fi

# Optional Dirichlet alpha override (e.g., ALPHA=0.1 or DIRICHLET_ALPHA=0.1; defaults to 0.3)
DIRICHLET_ALPHA="${ALPHA:-${DIRICHLET_ALPHA:-0.3}}"

# Normalize "dirichlet" -> "dirichlet_${DIRICHLET_ALPHA}" (default: dirichlet_0.3)
PARTITIONS=()
for p in "${PARSED_PARTITIONS[@]}"; do
    p_lower="$(echo "$p" | tr '[:upper:]' '[:lower:]')"
    if [ "$p_lower" = "dirichlet" ]; then
        PARTITIONS+=("dirichlet_${DIRICHLET_ALPHA}")
    else
        PARTITIONS+=("$p_lower")
    fi
done

TOTAL_PARTITIONS=${#PARTITIONS[@]}

# Training Hyperparameters (CLI flag > environment variable > configs/simulation.yaml):
IMG_SIZE="${IMG_SIZE_CLI:-${IMG_SIZE:-${CFG_IMG_SIZE:-28}}}"
IMG_SIZE_NUM="${IMG_SIZE%%[xX×]*}"
IMG_SIZE_TAG="${IMG_SIZE_NUM}x${IMG_SIZE_NUM}"
ROUNDS="${ROUNDS:-${CFG_ROUNDS:-80}}"
BATCH_SIZE="${BATCH_SIZE_CLI:-${BATCH_SIZE:-${CFG_BATCH_SIZE:-256}}}"
LR="${LR:-${CFG_LR:-0.01}}"
MOMENTUM="${MOMENTUM:-${CFG_MOMENTUM:-0.9}}"
WEIGHT_DECAY="${WEIGHT_DECAY:-${CFG_WEIGHT_DECAY:-0.0001}}"
OPTIMIZER="${OPTIMIZER:-${CFG_OPTIMIZER:-sgd}}"
LR_MODE="${LR_MODE:-${CFG_LR_MODE:-fixed}}"
TIMEOUT="${TIMEOUT:-${CFG_TIMEOUT:-0}}"
PROXIMAL_MU="${PROXIMAL_MU:-${CFG_PROXIMAL_MU:-}}"
LOCAL_TEST="${LOCAL_TEST:-${CFG_LOCAL_TEST:-true}}"
SERVER_EVAL="${SERVER_EVAL:-${CFG_SERVER_EVAL:-true}}"
SERVER_EVAL_EVERY="${SERVER_EVAL_EVERY_CLI:-${SERVER_EVAL_EVERY:-${CFG_SERVER_EVAL_EVERY:-1}}}"
SERVER_EVAL_BATCH_SIZE="${SERVER_EVAL_BATCH_SIZE_CLI:-${SERVER_EVAL_BATCH_SIZE:-${CFG_SERVER_EVAL_BATCH_SIZE:-256}}}"

# List of random seeds for the sequential runs (default: 3 runs per config)
SEEDS=(42 43 44)
RUNS_PER_CONFIG=${#SEEDS[@]}
TOTAL_ALL_RUNS=$((TOTAL_DATASETS * TOTAL_PARTITIONS * TOTAL_STRATEGIES * RUNS_PER_CONFIG))
# ──────────────────────────────────────────────────────────────────────────────

# 1. Disable XON/XOFF flow control so accidental Ctrl+S does not freeze SSH terminal
stty -ixon 2>/dev/null || true

# 2. Force unbuffered standard I/O for Python in terminal and redirected pipes
export PYTHONUNBUFFERED=1

# 3. Inter-run resource reclamation and cooldown
cleanup_between_runs() {
    echo ""
    echo "=================================================================="
    echo "  Reclaiming GPU memory, closing lingering sockets & cooling down..."
    echo "=================================================================="
    pkill -f "experiments.run_simulation" 2>/dev/null || true
    pkill -f "client.client" 2>/dev/null || true
    pkill -f "server.server" 2>/dev/null || true
    # Cooldown to allow Linux kernel gRPC sockets (TIME_WAIT) and CUDA handles to reset
    sleep 5
}

# 4. Clean exit trap on interrupt, termination, or SSH SIGHUP disconnect
trap 'echo -e "\n[Interrupted] Killing background workers..."; cleanup_between_runs; exit 1' INT TERM HUP

# Print configuration banner
echo "=================================================================="
echo "  FedMedAI Automated Benchmark Suite Starting"
echo "=================================================================="
echo "  Config        : $CONFIG_FILE"
echo "  Strategies    : ${STRATEGIES[*]} ($TOTAL_STRATEGIES strategy/strategies)"
echo "  Model         : $MODEL"
echo "  Datasets      : ${DATASETS[*]} ($TOTAL_DATASETS dataset(s), ${IMG_SIZE}x${IMG_SIZE})"
echo "  Partitions    : ${PARTITIONS[*]} ($TOTAL_PARTITIONS partition(s))"
echo "  Runs/Config   : $RUNS_PER_CONFIG (Seeds: ${SEEDS[*]})"
echo "  Total Runs    : $TOTAL_ALL_RUNS total sequential FL experiments"
echo "  Rounds        : $ROUNDS | Batch Size: $BATCH_SIZE | LR: $LR ($OPTIMIZER, WD: $WEIGHT_DECAY)"
echo "  Eval Config   : local_test=$LOCAL_TEST | server_eval=$SERVER_EVAL (every $SERVER_EVAL_EVERY rounds, eval_bs=$SERVER_EVAL_BATCH_SIZE)"
echo "  Mode          : $LR_MODE"
echo "=================================================================="

# Pre-run cleanup before starting suite
cleanup_between_runs

GLOBAL_RUN_COUNTER=0

# Sequential execution loop across each dataset
for d_idx in "${!DATASETS[@]}"; do
    DATASET_NUM=$((d_idx + 1))
    CURRENT_DATASET="${DATASETS[$d_idx]}"

    echo ""
    echo "##################################################################"
    echo "  [Dataset $DATASET_NUM/$TOTAL_DATASETS] Target Dataset: $CURRENT_DATASET"
    echo "##################################################################"

    # Sequential execution loop across each partition mode
    for p_idx in "${!PARTITIONS[@]}"; do
        PART_NUM=$((p_idx + 1))
        CURRENT_PARTITION="${PARTITIONS[$p_idx]}"

        echo ""
        echo "=================================================================="
        echo "  [Partition $PART_NUM/$TOTAL_PARTITIONS] Target Partition: $CURRENT_PARTITION"
        echo "=================================================================="

        # Loop across each strategy for the current dataset & partition
        for s_idx in "${!STRATEGIES[@]}"; do
            STRAT_NUM=$((s_idx + 1))
            CURRENT_STRATEGY="${STRATEGIES[$s_idx]}"

            # Determine Base Name for this (dataset, partition, strategy) combination
            if [ -n "$CUSTOM_BASE_NAME" ]; then
                if [ "$TOTAL_DATASETS" -eq 1 ] && [ "$TOTAL_PARTITIONS" -eq 1 ] && [ "$TOTAL_STRATEGIES" -eq 1 ]; then
                    BASE_NAME="$CUSTOM_BASE_NAME"
                else
                    BASE_NAME="${CUSTOM_BASE_NAME}_${CURRENT_DATASET}_${IMG_SIZE_TAG}_${CURRENT_PARTITION}_${CURRENT_STRATEGY}_${MODEL}"
                fi
            else
                BASE_NAME="${CURRENT_DATASET}_${IMG_SIZE_TAG}_${CURRENT_PARTITION}_${CURRENT_STRATEGY}_${MODEL}"
            fi

            echo ""
            echo "------------------------------------------------------------------"
            echo "  --> [Dataset: $CURRENT_DATASET ($DATASET_NUM/$TOTAL_DATASETS) | Partition: $CURRENT_PARTITION ($PART_NUM/$TOTAL_PARTITIONS) | Strategy: $CURRENT_STRATEGY ($STRAT_NUM/$TOTAL_STRATEGIES)]"
            echo "      Base Name: $BASE_NAME | Runs: $RUNS_PER_CONFIG"
            echo "------------------------------------------------------------------"

            # Sequential execution loop for each seed
            for i in "${!SEEDS[@]}"; do
                RUN_NUM=$((i + 1))
                SEED=${SEEDS[$i]}
                RUN_NAME="${BASE_NAME}_${RUN_NUM}"
                GLOBAL_RUN_COUNTER=$((GLOBAL_RUN_COUNTER + 1))

                echo ""
                echo ">>> [Overall: $GLOBAL_RUN_COUNTER/$TOTAL_ALL_RUNS | $CURRENT_DATASET | $CURRENT_PARTITION | $CURRENT_STRATEGY: Run $RUN_NUM/$RUNS_PER_CONFIG] (Seed: $SEED, Name: $RUN_NAME) <<<"

                EXTRA_ARGS=()
                [ -n "$PROXIMAL_MU" ] && EXTRA_ARGS+=(--proximal_mu "$PROXIMAL_MU")
                if [ "$LOCAL_TEST" = "true" ]; then
                    EXTRA_ARGS+=(--local_test)
                else
                    EXTRA_ARGS+=(--no-local_test)
                fi
                if [ "$SERVER_EVAL" = "true" ]; then
                    EXTRA_ARGS+=(--server_eval --server_eval_every "$SERVER_EVAL_EVERY" --server_eval_batch_size "$SERVER_EVAL_BATCH_SIZE")
                else
                    EXTRA_ARGS+=(--no-server_eval)
                fi

                "$PYTHON_BIN" -u -m experiments.run_simulation \
                    --config "$CONFIG_FILE" \
                    --rounds "$ROUNDS" \
                    --lr_mode "$LR_MODE" \
                    --strategies "$CURRENT_STRATEGY" \
                    --partitions "$CURRENT_PARTITION" \
                    --batch_size "$BATCH_SIZE" \
                    --datasets "$CURRENT_DATASET" \
                    --img_size "$IMG_SIZE" \
                    --model "$MODEL" \
                    --optimizer "$OPTIMIZER" \
                    --learning_rate "$LR" \
                    --momentum "$MOMENTUM" \
                    --weight_decay "$WEIGHT_DECAY" \
                    --seed "$SEED" \
                    --timeout_per_run "$TIMEOUT" \
                    --name "$RUN_NAME" \
                    "${EXTRA_ARGS[@]}"

                cleanup_between_runs
            done
        done
    done
done

echo ""
echo "=================================================================="
echo "  All $TOTAL_ALL_RUNS Sequential FL Experiments Successfully Completed! "
echo "  Datasets  : ${DATASETS[*]} (${IMG_SIZE}x${IMG_SIZE})"
echo "  Partitions: ${PARTITIONS[*]}"
echo "  Strategies: ${STRATEGIES[*]}"
echo "  Model     : $MODEL"
echo "  Runs Each : $RUNS_PER_CONFIG"
echo "=================================================================="

echo ""
echo "=================================================================="
echo "  Pushing experiment results to GitHub..."
echo "=================================================================="
git add results/
git commit -m "feat(benchmarks): results for ${DATASETS[*]} (${IMG_SIZE}x${IMG_SIZE}) x ${PARTITIONS[*]} x ${STRATEGIES[*]} (${MODEL}, ${TOTAL_ALL_RUNS} runs)" || echo "No new changes to commit."
CURRENT_BRANCH=$(git branch --show-current 2>/dev/null || git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "main")
git pull --rebase origin "$CURRENT_BRANCH" || echo "[Warning] Git pull --rebase failed. Please check for conflicts."
git push origin "$CURRENT_BRANCH" || echo "[Warning] Git push failed. Please push manually from the VM."

