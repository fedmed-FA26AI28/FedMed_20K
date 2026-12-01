"""FL Server entry point with Step LR Decay, Early Stopping, and YAML config support.

Starts a Flower server with a user-selectable aggregation strategy from
the algorithms/ folder (FedAvg, FedProx, FedBN, SCAFFOLD, FedBNS, FedSLD, FedSOL, FedSwitch).

Usage:
    # Run with default settings from configs/experiment.yaml:
    python -m server.server

    # Override parameters via CLI:
    python -m server.server --strategy fedavg --rounds 50 --lr_decay_steps 10 --lr_decay_gamma 0.5

    # FedProx with custom proximal_mu:
    python -m server.server --strategy fedprox --proximal_mu 0.05

    # Early stopping enabled with patience=5:
    python -m server.server --early_stop_patience 5 --early_stop_metric accuracy
"""

import argparse
import json
import os
import sys
import time
import timeit
import signal
import threading
import datetime
from pathlib import Path
from logging import INFO, WARNING
from typing import Dict, List, Optional, Tuple, Any

# Ensure stdout and stderr handle unicode characters safely across platforms/encodings
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import torch
import flwr as fl
from flwr.common import (
    EvaluateIns,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
    Scalar,
    Parameters,
)
from flwr.common.logger import log
from flwr.server.server import evaluate_clients

from models import get_model, set_seed, get_parameters, set_parameters
from algorithms import get_strategy
from algorithms.control_variates import CONTROL_AGGREGATIONS, load_client_train_examples
from client.evaluate import evaluate as evaluate_classifier
from monitoring.classification import aggregate_evaluation_metrics, scalar_classification_metrics
from monitoring.experiment import ExperimentMetrics
from utils.experiment_config import add_image_arguments, hardware_metadata, file_sha256, partition_alpha
from monitoring.metrics import FLMetricsRecorder
from utils.path_utils import sanitize_run_name
from monitoring.network import get_device_ipv4


# ──────────────────────────────────────────────────────────────
# YAML Config Loader
# ──────────────────────────────────────────────────────────────

def load_yaml_config(config_path: str = "configs/experiment.yaml") -> Dict[str, Any]:
    """Load configuration dictionary from YAML file if available."""
    if not os.path.exists(config_path):
        return {}
    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg
    except Exception as e:
        log(WARNING, "Failed to load YAML configuration from %s: %s", config_path, e)
        return {}


# ──────────────────────────────────────────────────────────────
# Interruptible Client Manager (enables Ctrl+C on Windows)
# ──────────────────────────────────────────────────────────────

class InterruptibleClientManager(fl.server.SimpleClientManager):
    """ClientManager subclass that periodically polls with 0.5s timeout.

    On Windows, the default wait_for(timeout=86400) blocks inside a C runtime
    condition variable for 24 hours, preventing Python from processing console
    signals like Ctrl+C / SIGINT. Polling in 0.5s intervals allows Python
    bytecode execution so KeyboardInterrupt is delivered immediately.
    """

    def wait_for(self, num_clients: int, timeout: int = 86400) -> bool:
        """Wait until at least `num_clients` are connected, allowing Ctrl+C."""
        end_time = time.time() + timeout
        while time.time() < end_time:
            with self._cv:
                if len(self.clients) >= num_clients:
                    return True
                self._cv.wait(timeout=0.5)
        with self._cv:
            return len(self.clients) >= num_clients


# ──────────────────────────────────────────────────────────────
# Custom Flower Server with Immediate Early Stopping Support
# ──────────────────────────────────────────────────────────────

class FedMedAIServer(fl.server.Server):
    """Custom Flower Server subclass with active early stopping support, eval reconnect retry, and weights preservation."""

    def __init__(
        self,
        *,
        client_manager,
        strategy=None,
        eval_reconnect_grace_seconds: float = 30.0,
        max_eval_retries: int = 5,
    ):
        super().__init__(client_manager=client_manager, strategy=strategy)
        self.eval_reconnect_grace_seconds = float(eval_reconnect_grace_seconds)
        self.max_eval_retries = int(max_eval_retries)
        self._last_fit_client_count: int = 0

    def _wait_for_new_eval_clients(
        self,
        exclude_cids: set,
        needed: int,
        wait_timeout: float,
    ) -> List[Any]:
        """Poll ClientManager until `needed` new client proxies register or `wait_timeout` expires."""
        end_time = time.time() + max(0.0, float(wait_timeout))
        cv = getattr(self._client_manager, "_cv", None)
        while True:
            all_clients = list(self._client_manager.all().values())
            new_proxies = [p for p in all_clients if p.cid not in exclude_cids]
            if len(new_proxies) >= needed or time.time() >= end_time:
                return new_proxies
            remaining = end_time - time.time()
            step = min(0.25, max(0.01, remaining))
            if cv is not None:
                with cv:
                    all_clients = list(self._client_manager.all().values())
                    new_proxies = [p for p in all_clients if p.cid not in exclude_cids]
                    if len(new_proxies) >= needed:
                        return new_proxies
                    cv.wait(timeout=step)
            else:
                time.sleep(step)

    def evaluate_round(
        self,
        server_round: int,
        timeout: Optional[float],
    ):
        """Evaluate current global model on clients, retrying evaluation for disconnected/reconnected clients."""
        min_eval_clients = max(1, int(getattr(self.strategy, "min_evaluate_clients", 1)))
        expected_eval_clients = max(min_eval_clients, int(getattr(self, "_last_fit_client_count", 0)))

        # Wait briefly if a client that just completed fit disconnected right before evaluate
        if min_eval_clients <= self._client_manager.num_available() < expected_eval_clients:
            log(
                WARNING,
                "[Server] Round %d evaluate: %d/%d fit clients available; waiting up to %.1fs for reconnecting client(s)...",
                server_round,
                self._client_manager.num_available(),
                expected_eval_clients,
                self.eval_reconnect_grace_seconds,
            )
            grace_end = time.time() + max(0.0, self.eval_reconnect_grace_seconds)
            cv = getattr(self._client_manager, "_cv", None)
            while time.time() < grace_end:
                if self._client_manager.num_available() >= expected_eval_clients:
                    break
                remaining = grace_end - time.time()
                step = min(0.25, max(0.01, remaining))
                if cv is not None:
                    with cv:
                        if self._client_manager.num_available() >= expected_eval_clients:
                            break
                        cv.wait(timeout=step)
                else:
                    time.sleep(step)

        client_instructions = self.strategy.configure_evaluate(
            server_round=server_round,
            parameters=self.parameters,
            client_manager=self._client_manager,
        )
        if not client_instructions:
            log(INFO, "configure_evaluate: no clients selected, skipping evaluation")
            return None

        log(
            INFO,
            "configure_evaluate: strategy sampled %s clients (out of %s)",
            len(client_instructions),
            self._client_manager.num_available(),
        )

        template_ins = client_instructions[0][1]
        target_eval_clients = max(min_eval_clients, len(client_instructions))

        batch_results, batch_failures = evaluate_clients(
            client_instructions,
            max_workers=self.max_workers,
            timeout=timeout,
            group_id=server_round,
        )

        succeeded_results = list(batch_results)
        done_proxy_cids = {p.cid for p, _ in succeeded_results}
        failed_proxy_cids: set = set()
        last_failures = list(batch_failures)

        for proxy, _ in client_instructions:
            if proxy.cid not in done_proxy_cids:
                failed_proxy_cids.add(proxy.cid)
                try:
                    self._client_manager.unregister(proxy)
                except Exception:
                    pass

        retry_attempt = 0
        while last_failures and len(succeeded_results) < target_eval_clients and retry_attempt < self.max_eval_retries:
            retry_attempt += 1
            need_quorum = len(succeeded_results) < min_eval_clients
            missing = (min_eval_clients if need_quorum else target_eval_clients) - len(succeeded_results)
            wait_timeout = (
                (float(timeout) if timeout is not None else 86400.0)
                if need_quorum
                else float(self.eval_reconnect_grace_seconds)
            )
            log(
                WARNING,
                "[Server] Round %d evaluate: %d failure(s) (%d/%d completed). Waiting up to %.1fs for reconnected client(s) (attempt %d/%d)...",
                server_round,
                len(last_failures),
                len(succeeded_results),
                target_eval_clients,
                wait_timeout,
                retry_attempt,
                self.max_eval_retries,
            )
            new_proxies = self._wait_for_new_eval_clients(
                done_proxy_cids | failed_proxy_cids,
                needed=missing,
                wait_timeout=wait_timeout,
            )
            if not new_proxies:
                break

            retry_proxies = new_proxies[: max(1, target_eval_clients - len(succeeded_results))]
            retry_instructions = [
                (
                    p,
                    EvaluateIns(
                        parameters=template_ins.parameters,
                        config=dict(template_ins.config or {}),
                    ),
                )
                for p in retry_proxies
            ]
            if hasattr(self.strategy, "experiment_metrics"):
                self.strategy.experiment_metrics.record_dispatch(server_round, "evaluate_retry", retry_instructions)
            r_results, r_failures = evaluate_clients(
                retry_instructions,
                max_workers=self.max_workers,
                timeout=timeout,
                group_id=server_round,
            )
            succeeded_results.extend(r_results)
            done_proxy_cids.update(p.cid for p, _ in r_results)
            for proxy, _ in retry_instructions:
                if proxy.cid not in done_proxy_cids:
                    failed_proxy_cids.add(proxy.cid)
                    try:
                        self._client_manager.unregister(proxy)
                    except Exception:
                        pass
            last_failures = list(r_failures)

        log(
            INFO,
            "aggregate_evaluate: received %s results and %s failures",
            len(succeeded_results),
            len(last_failures),
        )

        aggregated_result = self.strategy.aggregate_evaluate(
            server_round, succeeded_results, last_failures
        )
        loss_aggregated, metrics_aggregated = aggregated_result
        return loss_aggregated, metrics_aggregated, (succeeded_results, last_failures)

    def fit(self, num_rounds: int, timeout: Optional[float] = None) -> Tuple[fl.server.history.History, float]:
        """Run federated averaging with immediate early stopping detection and graceful exit."""
        history = fl.server.history.History()

        # Initialize parameters
        log(INFO, "[INIT]")
        self.parameters = self._get_initial_parameters(server_round=0, timeout=timeout)
        log(INFO, "Starting evaluation of initial global parameters")
        res = self.strategy.evaluate(0, parameters=self.parameters)
        if res is not None:
            log(
                INFO,
                "initial parameters (loss, other metrics): %s, %s",
                res[0],
                res[1],
            )
            history.add_loss_centralized(server_round=0, loss=res[0])
            history.add_metrics_centralized(server_round=0, metrics=res[1])
        else:
            log(INFO, "Evaluation returned no results (`None`)")

        start_time = timeit.default_timer()

        for current_round in range(1, num_rounds + 1):
            # Check if strategy signaled early stopping prior to starting round
            if getattr(self.strategy, "should_stop", False):
                log(
                    WARNING,
                    "[Server] Early stopping condition active before round %d. Stopping.",
                    current_round,
                )
                break

            log(INFO, "")
            log(INFO, "[ROUND %s]", current_round)

            # Train model and replace previous global model
            res_fit = self.fit_round(
                server_round=current_round,
                timeout=timeout,
            )
            if res_fit is not None:
                parameters_prime, fit_metrics, fit_res_tuple = res_fit
                if isinstance(fit_res_tuple, (tuple, list)) and len(fit_res_tuple) >= 1:
                    self._last_fit_client_count = len(fit_res_tuple[0])
                if parameters_prime:
                    self.parameters = parameters_prime
                history.add_metrics_distributed_fit(
                    server_round=current_round, metrics=fit_metrics
                )

            # Evaluate model using strategy implementation (centralized server evaluation)
            res_cen = self.strategy.evaluate(current_round, parameters=self.parameters)
            if res_cen is not None:
                loss_cen, metrics_cen = res_cen
                log(
                    INFO,
                    "fit progress: (%s, %s, %s, %s)",
                    current_round,
                    loss_cen,
                    metrics_cen,
                    timeit.default_timer() - start_time,
                )
                history.add_loss_centralized(server_round=current_round, loss=loss_cen)
                history.add_metrics_centralized(
                    server_round=current_round, metrics=metrics_cen
                )
                # Defensively evaluate early stopping if not already tripped
                if hasattr(self.strategy, "check_early_stopping") and not getattr(self.strategy, "should_stop", False):
                    self.strategy.check_early_stopping(
                        server_round=current_round,
                        metrics=metrics_cen,
                        loss=loss_cen,
                        parameters=self.parameters,
                    )

            # Evaluate model on a sample of available clients (federated client evaluation)
            res_fed = self.evaluate_round(server_round=current_round, timeout=timeout)
            if res_fed is not None:
                loss_fed, evaluate_metrics_fed, _ = res_fed
                if loss_fed is not None:
                    history.add_loss_distributed(
                        server_round=current_round, loss=loss_fed
                    )
                    history.add_metrics_distributed(
                        server_round=current_round, metrics=evaluate_metrics_fed
                    )
                    if res_cen is None:
                        acc_fed = float(evaluate_metrics_fed.get("accuracy", 0.0))
                        print(
                            f"\n{'='*60}\n"
                            f"  [Server] Round {current_round} Distributed Client Evaluation\n"
                            f"  Loss: {loss_fed:.4f} | Accuracy: {acc_fed:.4f} ({acc_fed*100:.2f}%)\n"
                            f"{'='*60}\n"
                        )

            # Check if early stopping was triggered during evaluation in this round
            if getattr(self.strategy, "should_stop", False):
                log(
                    WARNING,
                    "[Server] Early stopping triggered at Round %d. Halting training loop.",
                    current_round,
                )
                break

            end_time = timeit.default_timer()
            elapsed = end_time - start_time
        return history, elapsed


# ──────────────────────────────────────────────────────────────
# Server-side evaluate function (centralized evaluation)
# ──────────────────────────────────────────────────────────────

def _get_evaluate_fn(
    dataset_name: str = "bloodmnist",
    num_classes: int = 8,
    recorder: Optional[FLMetricsRecorder] = None,
    model_name: str = "baseline_bn",
    image_size: int = 28,
    adaptive_pool: bool = False,
    data_root: str = None,
):
    """Return a server-side evaluation function for centralized evaluation on test set."""
    from datasets.medmnist_code import get_medmnist_datasets
    from torch.utils.data import DataLoader

    _, _, test_dataset, _ = get_medmnist_datasets(dataset_name, download=True, load_val=False, image_size=image_size, data_root=data_root)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def evaluate(
        server_round: int,
        parameters_ndarrays: List[np.ndarray],
        config: Dict[str, Scalar],
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        model = get_model(model_name, num_classes=num_classes, input_size=(image_size, image_size), adaptive_pool=adaptive_pool).to(device)
        set_parameters(model, parameters_ndarrays)
        model.eval()

        avg_loss, class_metrics = evaluate_classifier(model, test_loader, device, num_classes)
        accuracy = class_metrics["accuracy"]

        if recorder is not None:
            recorder.record_eval_results(
                server_round=server_round,
                loss=avg_loss,
                accuracy=accuracy,
                is_server_eval=True,
            )

        print(
            f"\n{'='*60}\n"
            f"  [Server] Round {server_round} Global Evaluation\n"
            f"  Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n"
            f"{'='*60}\n"
        )

        return float(avg_loss), scalar_classification_metrics(class_metrics)

    return evaluate


# ──────────────────────────────────────────────────────────────
# on_fit_config_fn: send config and LR to clients each round
# ──────────────────────────────────────────────────────────────

def _make_on_fit_config_fn(
    strategy_name: str = "fedavg",
    total_rounds: int = 50,
    local_epochs: int = 5,
    learning_rate: float = 0.001,
    lr_mode: str = "client_loss",
    lr_decay_steps: int = 3,
    lr_decay_gamma: float = 0.5,
    server_lr_min: float = 1e-5,
    proximal_mu: float = 0.0,
    client_lr_patience: int = 2,
    client_lr_factor: float = 0.5,
    client_lr_min: float = 1e-6,
    optimizer: str = "adam",
    momentum: float = 0.0,
    fedsol_rho: float = 2.0,
    fedsol_target: str = "head",
    fedsol_loss_type: str = "kl",
    fedsol_temperature: float = 3.0,
    fedsol_adaptive: bool = False,
    clip_grad_norm: Optional[float] = None,
    switch_round: Optional[int] = None,
):
    """Create a function that calculates and sends training config to clients each round."""
    mode = str(lr_mode).lower().strip()
    opt_name = str(optimizer).lower().strip()

    def on_fit_config(server_round: int) -> Dict[str, Scalar]:
        config: Dict[str, Scalar] = {
            "strategy": strategy_name.lower(),
            "server_round": server_round,
            "total_rounds": int(total_rounds),
            "is_final_round": bool(server_round >= int(total_rounds)),
            "local_epochs": local_epochs,
            "lr_mode": mode,
            "initial_lr": float(learning_rate),
            "optimizer": opt_name,
            "momentum": float(momentum),
        }

        if proximal_mu > 0.0:
            config["proximal_mu"] = proximal_mu

        if strategy_name.lower() in ("fedsol", "fed_sol"):
            config["fedsol_rho"] = float(fedsol_rho)
            config["fedsol_target"] = str(fedsol_target).lower()
            config["fedsol_loss_type"] = str(fedsol_loss_type).lower()
            config["fedsol_temperature"] = float(fedsol_temperature)
            config["fedsol_adaptive"] = bool(fedsol_adaptive)

        if clip_grad_norm is not None and clip_grad_norm > 0:
            config["clip_grad_norm"] = float(clip_grad_norm)

        if strategy_name.lower() in ("fedswitch", "fed_switch") and switch_round is not None:
            config["switch_round"] = int(switch_round)

        if mode == "fixed":
            config["learning_rate"] = float(learning_rate)
            log(
                INFO,
                "[Server] Config for Round %d: strategy=%s, local_epochs=%d, LR=%.6f (fixed)",
                server_round,
                strategy_name.upper(),
                local_epochs,
                learning_rate,
            )
        elif mode in ("server_decay", "server", "step"):
            if lr_decay_steps > 0 and server_round > 1:
                step_count = (server_round - 1) // lr_decay_steps
                decayed_lr = learning_rate * (lr_decay_gamma ** step_count)
                scheduled_lr = max(decayed_lr, server_lr_min)
            else:
                scheduled_lr = max(learning_rate, server_lr_min)
            config["learning_rate"] = float(scheduled_lr)
            log(
                INFO,
                "[Server] Config for Round %d: strategy=%s, local_epochs=%d, LR=%.6f (server_decay step=%d, gamma=%.2f, min=%.6f)",
                server_round,
                strategy_name.upper(),
                local_epochs,
                scheduled_lr,
                lr_decay_steps,
                lr_decay_gamma,
                server_lr_min,
            )
        else:
            config["client_lr_patience"] = int(client_lr_patience)
            config["client_lr_factor"] = float(client_lr_factor)
            config["client_lr_min"] = float(client_lr_min)
            if server_round == 1:
                config["learning_rate"] = float(learning_rate)
                log(
                    INFO,
                    "[Server] Config for Round %d: strategy=%s, local_epochs=%d, init_lr=%.6f (clients reduce LR locally based on loss)",
                    server_round,
                    strategy_name.upper(),
                    local_epochs,
                    learning_rate,
                )
            else:
                log(
                    INFO,
                    "[Server] Config for Round %d: strategy=%s, local_epochs=%d (client_loss mode: clients manage LR on local loss)",
                    server_round,
                    strategy_name.upper(),
                    local_epochs,
                )

        return config

    return on_fit_config


# ──────────────────────────────────────────────────────────────
# Evaluate metrics aggregation (federated evaluation)
# ──────────────────────────────────────────────────────────────

def _evaluate_metrics_aggregation_fn(
    eval_metrics: List[Tuple[int, Dict[str, Scalar]]],
) -> Dict[str, Scalar]:
    """Aggregate evaluation metrics from clients (weighted average accuracy)."""
    return aggregate_evaluation_metrics(eval_metrics)


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment.yaml",
        help="Path to YAML experiment configuration file (default: configs/experiment.yaml)",
    )
    pre_args, remaining_argv = pre_parser.parse_known_args()

    yaml_cfg = load_yaml_config(pre_args.config)

    server_host = yaml_cfg.get("server_host", "127.0.0.1")
    if server_host == "0.0.0.0":
        server_host = "127.0.0.1"
    server_port = yaml_cfg.get("server_port", 8080)
    default_server_address = f"{server_host}:{server_port}"

    parser = argparse.ArgumentParser(
        description="FedMedAI FL Server with Configurable LR Scheduling, Early Stopping, and YAML config",
        parents=[pre_parser],
    )
    add_image_arguments(parser, yaml_cfg)
    parser.add_argument("--target_accuracy", type=float, default=yaml_cfg.get("target_accuracy", 0.9))
    parser.add_argument("--control_aggregation", choices=CONTROL_AGGREGATIONS,
                        default=yaml_cfg.get("control_aggregation", "sample_weighted"),
                        help="Control weighting for SCAFFOLD/FedBNS; legacy_uniform reproduces the old hybrid protocol")
    parser.add_argument(
        "--dataset",
        type=str,
        default=yaml_cfg.get("dataset", "bloodmnist"),
        help=f"Dataset name (bloodmnist, pathmnist, organamnist, dermamnist) (default: {yaml_cfg.get('dataset', 'bloodmnist')})",
    )
    parser.add_argument("--partition_path", type=str,
                        default=yaml_cfg.get("partition_path"),
                        help="Training partition JSON required by FedSLD and FedSwitch")
    parser.add_argument("--expected_partition_sha256", default=yaml_cfg.get("expected_partition_sha256"),
                        help="Abort if the selected partition differs from this SHA256")
    parser.add_argument(
        "--partition_mode",
        type=str,
        default=yaml_cfg.get("partition_mode", "practical"),
        help=f"Partition mode for partition path resolution (default: {yaml_cfg.get('partition_mode', 'practical')})",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=yaml_cfg.get("strategy", "fedavg"),
        choices=[
            "fedavg",
            "fedprox",
            "fedbn",
            "scaffold",
            "fedbns",
            "proposed",
            "fedbn_scaffold",
            "fedsld",
            "fed_sld",
            "fedsol",
            "fed_sol",
            "fedswitch",
            "fed_switch",
        ],
        help=f"FL aggregation strategy (default: {yaml_cfg.get('strategy', 'fedavg')})",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=yaml_cfg.get("rounds", yaml_cfg.get("fl_rounds", 50)),
        help=f"Number of FL rounds (default: {yaml_cfg.get('rounds', yaml_cfg.get('fl_rounds', 50))})",
    )
    parser.add_argument(
        "--min_clients",
        type=int,
        default=yaml_cfg.get("min_clients", yaml_cfg.get("num_clients", 3)),
        help=f"Minimum number of clients required to start a round (default: {yaml_cfg.get('min_clients', yaml_cfg.get('num_clients', 3))})",
    )
    parser.add_argument(
        "--local_epochs",
        type=int,
        default=yaml_cfg.get("local_epochs", 5),
        help=f"Number of client local epochs per round (default: {yaml_cfg.get('local_epochs', 5)})",
    )
    parser.add_argument(
        "--lr_mode",
        type=str,
        default=yaml_cfg.get("lr_mode", "client_loss"),
        choices=["client_loss", "server_decay", "fixed"],
        help=f"LR schedule mode: 'client_loss' | 'server_decay' | 'fixed' (default: {yaml_cfg.get('lr_mode', 'client_loss')})",
    )
    parser.add_argument(
        "--learning_rate",
        "--lr",
        type=float,
        default=yaml_cfg.get("learning_rate", 0.001),
        dest="learning_rate",
        help=f"Initial base learning rate (default: {yaml_cfg.get('learning_rate', 0.001)})",
    )
    parser.add_argument(
        "--lr_decay_steps",
        type=int,
        default=yaml_cfg.get("lr_decay_steps", 3),
        help=f"Rounds between LR step decays for 'server_decay' mode (default: {yaml_cfg.get('lr_decay_steps', 3)})",
    )
    parser.add_argument(
        "--lr_decay_gamma",
        type=float,
        default=yaml_cfg.get("lr_decay_gamma", 0.5),
        help=f"Multiplicative factor of LR decay for 'server_decay' mode (default: {yaml_cfg.get('lr_decay_gamma', 0.5)})",
    )
    parser.add_argument(
        "--server_lr_min",
        "--lr_decay_min",
        type=float,
        default=yaml_cfg.get("server_lr_min", yaml_cfg.get("lr_decay_min", 1e-5)),
        help=f"Minimum learning rate floor for 'server_decay' mode (default: {yaml_cfg.get('server_lr_min', yaml_cfg.get('lr_decay_min', 1e-5))})",
    )
    parser.add_argument(
        "--client_lr_patience",
        type=int,
        default=yaml_cfg.get("client_lr_patience", 2),
        help=f"Client local epochs without loss improvement before reducing LR (default: {yaml_cfg.get('client_lr_patience', 2)})",
    )
    parser.add_argument(
        "--client_lr_factor",
        type=float,
        default=yaml_cfg.get("client_lr_factor", 0.5),
        help=f"Multiplicative factor for client LR reduction (default: {yaml_cfg.get('client_lr_factor', 0.5)})",
    )
    parser.add_argument(
        "--client_lr_min",
        type=float,
        default=yaml_cfg.get("client_lr_min", 1e-6),
        help=f"Minimum client learning rate bound (default: {yaml_cfg.get('client_lr_min', 1e-6)})",
    )
    parser.add_argument(
        "--proximal_mu",
        type=float,
        default=yaml_cfg.get("proximal_mu", 0.01),
        help=f"FedProx proximal mu parameter (default: {yaml_cfg.get('proximal_mu', 0.01)})",
    )
    parser.add_argument(
        "--fedsld_epsilon",
        type=float,
        default=yaml_cfg.get("fedsld_epsilon", 1e-6),
        help=f"FedSLD smoothing epsilon (default: {yaml_cfg.get('fedsld_epsilon', 1e-6)})",
    )
    parser.add_argument(
        "--fedsld_reduction",
        type=str,
        default=yaml_cfg.get("fedsld_reduction", "mean"),
        choices=["mean", "sum"],
        help=f"FedSLD loss reduction mode (default: {yaml_cfg.get('fedsld_reduction', 'mean')})",
    )
    parser.add_argument(
        "--fedsol_rho",
        type=float,
        default=yaml_cfg.get("fedsol_rho", 2.0),
        help=f"FedSOL perturbation radius rho (default: {yaml_cfg.get('fedsol_rho', 2.0)})",
    )
    parser.add_argument(
        "--fedsol_target",
        type=str,
        default=yaml_cfg.get("fedsol_target", "head"),
        choices=["head", "all"],
        help=f"FedSOL perturbation target layers ('head' for classifier only as per paper Sec 3.4, or 'all') (default: {yaml_cfg.get('fedsol_target', 'head')})",
    )
    parser.add_argument(
        "--fedsol_loss_type",
        type=str,
        default=yaml_cfg.get("fedsol_loss_type", "kl"),
        choices=["kl", "l2"],
        help=f"FedSOL proximal discrepancy loss type ('kl' or 'l2') (default: {yaml_cfg.get('fedsol_loss_type', 'kl')})",
    )
    parser.add_argument(
        "--fedsol_temperature",
        type=float,
        default=yaml_cfg.get("fedsol_temperature", 3.0),
        help=f"FedSOL softmax temperature T for KL divergence (default: {yaml_cfg.get('fedsol_temperature', 3.0)})",
    )
    parser.add_argument(
        "--fedsol_adaptive",
        action=argparse.BooleanOptionalAction,
        default=yaml_cfg.get("fedsol_adaptive", False),
        help=f"Enable adaptive perturbation radius for FedSOL (default: {yaml_cfg.get('fedsol_adaptive', False)})",
    )
    parser.add_argument(
        "--switch_round",
        type=int,
        default=yaml_cfg.get("switch_round", None),
        help="FedSwitch switching round R* (default: auto-computed via closed-form)",
    )
    parser.add_argument(
        "--fedswitch_weighting_mode",
        type=str,
        default=yaml_cfg.get("fedswitch_weighting_mode", "bounded_sum"),
        choices=["bounded_sum", "stratified"],
        help=f"FedSwitch aggregation weighting mode: 'bounded_sum' (paper Eq. 6) or 'stratified' (default: {yaml_cfg.get('fedswitch_weighting_mode', 'bounded_sum')})",
    )
    parser.add_argument(
        "--fedswitch_coverage",
        type=float,
        default=yaml_cfg.get("fedswitch_coverage", 0.9),
        help=f"FedSwitch target client coverage prob rho (default: {yaml_cfg.get('fedswitch_coverage', 0.9)})",
    )
    parser.add_argument(
        "--fedswitch_epsilon",
        type=float,
        default=yaml_cfg.get("fedswitch_epsilon", 1.0),
        help=f"FedSwitch DP privacy budget epsilon (default: {yaml_cfg.get('fedswitch_epsilon', 1.0)})",
    )
    parser.add_argument(
        "--fedswitch_c_bound",
        type=int,
        default=yaml_cfg.get("fedswitch_c_bound", 50),
        help=f"FedSwitch DP clipping sensitivity bound C (default: {yaml_cfg.get('fedswitch_c_bound', 50)})",
    )
    parser.add_argument(
        "--clip_grad_norm",
        type=float,
        default=yaml_cfg.get("clip_grad_norm", None),
        help=f"Max gradient L2 norm for clipping (default: {yaml_cfg.get('clip_grad_norm', None)})",
    )
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=yaml_cfg.get("early_stop_patience", 10),
        help=f"Server-side early stopping patience in rounds, 0 to disable (default: {yaml_cfg.get('early_stop_patience', 10)})",
    )
    parser.add_argument(
        "--early_stop_metric",
        type=str,
        default=yaml_cfg.get("early_stop_metric", "accuracy"),
        choices=["accuracy", "loss"],
        help=f"Target metric for early stopping (default: {yaml_cfg.get('early_stop_metric', 'accuracy')})",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=yaml_cfg.get("server_host", "0.0.0.0"),
        help=f"Server listen address (default: {yaml_cfg.get('server_host', '0.0.0.0')})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=yaml_cfg.get("server_port", 8080),
        help=f"Server listen port (default: {yaml_cfg.get('server_port', 8080)})",
    )
    parser.add_argument(
        "--server_eval",
        dest="server_eval",
        action=argparse.BooleanOptionalAction,
        default=yaml_cfg.get("server_eval", True),
        help=f"Enable server-side centralized evaluation (default: {yaml_cfg.get('server_eval', True)})",
    )
    parser.add_argument(
        "--local_test",
        action=argparse.BooleanOptionalAction,
        default=yaml_cfg.get("local_test", False),
        help=f"Enable local test partition evaluation across clients and track BMCTA/BTA (default: {yaml_cfg.get('local_test', False)})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=yaml_cfg.get("model", "baseline_bn"),
        choices=["baseline", "paper", "classic_cnn", "baseline_bn", "baselinecnn_bn", "classic_bn"],
        help=f"Model architecture to train (default: {yaml_cfg.get('model', 'baseline_bn')})",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default=yaml_cfg.get("optimizer", "adam"),
        choices=["adam", "sgd", "adamw"],
        help=f"Client local optimizer type: 'adam' (default), 'sgd' (reproduces FedSLD paper), or 'adamw' (default: {yaml_cfg.get('optimizer', 'adam')})",
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=yaml_cfg.get("momentum", 0.0),
        help=f"SGD momentum parameter when --optimizer sgd is used (default: {yaml_cfg.get('momentum', 0.0)})",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=yaml_cfg.get("weight_decay", 0.0),
        help=f"Weight decay penalty (default: {yaml_cfg.get('weight_decay', 0.0)})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=yaml_cfg.get("seed", 42),
        help=f"Global random seed for initialization reproducibility (default: {yaml_cfg.get('seed', 42)})",
    )
    parser.add_argument(
        "--name",
        "-n",
        type=str,
        default=yaml_cfg.get("name", None),
        help="Designated run name for output directory (default: timestamp)",
    )
    parser.add_argument(
        "--save_dir",
        "--output_dir",
        dest="save_dir",
        type=str,
        default=None,
        help="Custom directory path to save FL artifacts (default: results/federated/<strategy>/<name_or_timestamp>)",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    if not args.partition_path:
        from datasets.partition import get_partition_path
        candidate_p = get_partition_path(
            dataset_name=args.dataset,
            partition_mode=args.partition_mode,
            seed=args.seed,
            num_clients=args.min_clients,
            local_test=args.local_test,
        )
        if candidate_p.exists():
            args.partition_path = str(candidate_p)
        else:
            strat_key = args.strategy.lower()
            if strat_key in ("fedsld", "fed_sld", "fedswitch", "fed_switch"):
                print(f"[Server] Strategy {args.strategy.upper()} requires partition but {candidate_p.name} does not exist.")
                print(f"[Server] Auto-generating missing partition for dataset={args.dataset}, mode={args.partition_mode}, clients={args.min_clients} (seed={args.seed})...")
                try:
                    from experiments.run_partition import run_one
                    run_one(
                        dataset_name=args.dataset,
                        partition_mode=args.partition_mode,
                        num_clients=args.min_clients,
                        seed=args.seed,
                        local_test=args.local_test,
                    )
                    if candidate_p.exists():
                        args.partition_path = str(candidate_p)
                        print(f"[Server] Partition generated: {candidate_p}")
                except Exception as e:
                    print(f"[Server] Warning: Failed to auto-generate partition: {e}")

    server_ipv4 = get_device_ipv4()

    from medmnist import INFO
    data_flag = args.dataset.lower()
    if data_flag not in INFO:
        raise ValueError(f"Dataset '{args.dataset}' not found in MedMNIST INFO. Available datasets: {list(INFO.keys())}")
    num_classes = len(INFO[data_flag]['label'])

    print(f"\n{'='*60}")
    print(f"  FedMedAI FL Server")
    print(f"  Config Source: {pre_args.config}")
    print(f"  Dataset      : {args.dataset} (Classes: {num_classes})")
    print(f"  Model        : {args.model.upper()}")
    print(f"  Optimizer    : {args.optimizer.upper()}" + (f" (momentum={args.momentum})" if args.optimizer == "sgd" else ""))
    print(f"  Seed         : {args.seed}")
    print(f"  Strategy     : {args.strategy.upper()}")
    print(f"  Server IPv4  : {server_ipv4}")
    print(f"  Client Target: {server_ipv4}:{args.port}")
    print(f"  Rounds       : {args.rounds}")
    print(f"  Min Clients  : {args.min_clients}")
    print(f"  Local Epochs : {args.local_epochs}")
    print(f"  LR Mode      : {args.lr_mode.upper()}")
    print(f"  Base LR      : {args.learning_rate}")
    if args.lr_mode in ("server_decay", "server", "step"):
        print(f"  Server Decay : Step decay every {args.lr_decay_steps} rounds (gamma={args.lr_decay_gamma})")
    elif args.lr_mode == "client_loss":
        print(f"  Client Reducer: Initial LR passed on Round 1 | patience={args.client_lr_patience}, factor={args.client_lr_factor}, min={args.client_lr_min}")
    else:
        print(f"  LR Policy    : Fixed constant learning rate across all rounds")
    if args.strategy == "fedprox":
        print(f"  Proximal mu  : {args.proximal_mu}")
    if args.strategy.lower() in ("fedsld", "fed_sld"):
        print(f"  FedSLD       : partition={args.partition_path}")
    if args.strategy.lower() in ("fedsol", "fed_sol"):
        print(f"  FedSOL       : rho={args.fedsol_rho}, target={args.fedsol_target}, loss_type={args.fedsol_loss_type}, T={args.fedsol_temperature}, adaptive={args.fedsol_adaptive}")
    if args.strategy.lower() in ("fedswitch", "fed_switch"):
        print(f"  FedSwitch    : switch_round={args.switch_round}, weighting_mode={args.fedswitch_weighting_mode}, coverage={args.fedswitch_coverage}, epsilon={args.fedswitch_epsilon}, c_bound={args.fedswitch_c_bound}")
    if args.clip_grad_norm is not None:
        print(f"  Grad Clip    : max_norm={args.clip_grad_norm}")
    print(f"  Early Stop   : Patience={args.early_stop_patience} (metric: {args.early_stop_metric})")
    print(f"  Server Eval  : {args.server_eval}")
    print(f"  Local Test   : {args.local_test}")
    print(f"  Listen       : {args.host}:{args.port}")
    print(f"{'='*60}\n")

    initial_model = get_model(args.model, num_classes=num_classes, input_size=(args.image_size, args.image_size), adaptive_pool=args.adaptive_pool)
    if args.strategy in ("fedbn", "fedbns", "proposed", "fedbn_scaffold", "bn_scaffold", "scaffold_fedbn") and not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in initial_model.modules()):
        raise ValueError("FedBN/FedBNS requires baseline_bn (BatchNorm layers)")
    initial_params = ndarrays_to_parameters(get_parameters(initial_model))

    recorder = FLMetricsRecorder(
        strategy_name=args.strategy,
        proximal_mu=args.proximal_mu if args.strategy == "fedprox" else None,
        model_name=args.model,
        model=initial_model,
    )

    partition_path = getattr(args, "partition_path", None)
    if args.expected_partition_sha256 and file_sha256(partition_path) != args.expected_partition_sha256:
        raise ValueError("Partition SHA256 mismatch: use the archived diagnostic partition; no training started")
    if partition_path and os.path.exists(partition_path):
        try:
            with open(partition_path, "r", encoding="utf-8") as f:
                pdata = json.load(f)
            clients_meta = pdata.get("clients", {})
            if isinstance(clients_meta, dict):
                if not hasattr(recorder, "client_class_distributions"):
                    recorder.client_class_distributions = {}
                for cid_key, cinfo in clients_meta.items():
                    if isinstance(cinfo, dict) and "class_distribution" in cinfo:
                        try:
                            recorder.client_class_distributions[int(cid_key)] = dict(cinfo["class_distribution"])
                        except (TypeError, ValueError):
                            pass
        except Exception as e:
            print(f"[Server] Warning: Could not preload class distributions from partition file: {e}")

    strategy_kwargs = {
        "min_fit_clients": args.min_clients,
        "min_evaluate_clients": args.min_clients,
        "min_available_clients": args.min_clients,
        "initial_parameters": initial_params,
        "metrics_recorder": recorder,
        "local_test": args.local_test,
        "on_fit_config_fn": _make_on_fit_config_fn(
            strategy_name=args.strategy,
            total_rounds=args.rounds,
            local_epochs=args.local_epochs,
            learning_rate=args.learning_rate,
            lr_mode=args.lr_mode,
            lr_decay_steps=args.lr_decay_steps,
            lr_decay_gamma=args.lr_decay_gamma,
            server_lr_min=args.server_lr_min,
            proximal_mu=args.proximal_mu if args.strategy == "fedprox" else 0.0,
            client_lr_patience=args.client_lr_patience,
            client_lr_factor=args.client_lr_factor,
            client_lr_min=args.client_lr_min,
            optimizer=args.optimizer,
            momentum=args.momentum,
            fedsol_rho=args.fedsol_rho,
            fedsol_target=args.fedsol_target,
            fedsol_loss_type=args.fedsol_loss_type,
            fedsol_temperature=args.fedsol_temperature,
            fedsol_adaptive=args.fedsol_adaptive,
            clip_grad_norm=args.clip_grad_norm,
            switch_round=args.switch_round,
        ),
        "evaluate_metrics_aggregation_fn": _evaluate_metrics_aggregation_fn,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_metric": args.early_stop_metric,
    }

    fedbn_strategies = (
        "fedbn", "proposed", "fedbns",
        "fedbn_scaffold", "bn_scaffold", "scaffold_fedbn",
    )

    if args.server_eval and args.strategy not in fedbn_strategies:
        strategy_kwargs["evaluate_fn"] = _get_evaluate_fn(
            dataset_name=args.dataset,
            num_classes=num_classes,
            recorder=recorder,
            model_name=args.model,
            image_size=args.image_size,
            adaptive_pool=args.adaptive_pool,
            data_root=args.data_root,
        )
    elif args.strategy in fedbn_strategies:
        print("  [Server] Centralized server evaluation is disabled.\n"
              "           Model performance is evaluated via distributed client evaluation.")

    strat_key = args.strategy.lower()
    if strat_key == "fedprox":
        strategy_kwargs["proximal_mu"] = args.proximal_mu
    elif strat_key == "fedbn":
        strategy_kwargs["model"] = initial_model
    elif strat_key in ("fedsld", "fed_sld"):
        strategy_kwargs.update({
            "model": initial_model,
            "partition_path": args.partition_path,
            "num_classes": num_classes,
            "fedsld_epsilon": args.fedsld_epsilon,
            "fedsld_reduction": args.fedsld_reduction,
        })
    elif strat_key in ("fedsol", "fed_sol"):
        strategy_kwargs.update({
            "model": initial_model,
            "fedsol_rho": args.fedsol_rho,
            "fedsol_target": args.fedsol_target,
            "fedsol_loss_type": args.fedsol_loss_type,
            "fedsol_temperature": args.fedsol_temperature,
            "fedsol_adaptive": args.fedsol_adaptive,
        })
    elif strat_key in ("fedswitch", "fed_switch"):
        strategy_kwargs.update({
            "model": initial_model,
            "partition_path": args.partition_path,
            "num_classes": num_classes,
            "num_total_clients": args.min_clients,
            "switch_round": args.switch_round,
            "weighting_mode": args.fedswitch_weighting_mode,
            "total_rounds": args.rounds,
            "switch_coverage": args.fedswitch_coverage,
            "switch_epsilon": args.fedswitch_epsilon,
            "switch_c_bound": args.fedswitch_c_bound,
        })
    elif strat_key in (
        "scaffold",
        "fedbn_scaffold", "bn_scaffold", "scaffold_fedbn",
        "proposed", "fedbns",
    ):
        strategy_kwargs["num_total_clients"] = args.min_clients
        strategy_kwargs["model"] = initial_model
        strategy_kwargs["control_aggregation"] = args.control_aggregation
        if args.partition_path:
            strategy_kwargs["client_train_examples"] = load_client_train_examples(args.partition_path)
            # min_clients can be smaller than the federation under partial
            # participation; the partition defines the population denominator.
            strategy_kwargs["num_total_clients"] = len(strategy_kwargs["client_train_examples"])

    strategy = get_strategy(args.strategy, **strategy_kwargs)
    experiment_metrics = ExperimentMetrics(args.target_accuracy)
    experiment_metrics.attach(strategy)
    strategy.experiment_metrics = experiment_metrics

    print(f"[Server] Strategy created: {type(strategy).__name__}")
    if hasattr(strategy, "control_aggregation"):
        print(f"[Server] Control aggregation: {strategy.control_aggregation.metadata()}")
    print(f"[Server] Waiting for {args.min_clients} clients on {args.host}:{args.port} (Connect target: {server_ipv4}:{args.port})...\n")

    # Instantiate custom server with early stopping halt capability and interruptible client manager
    server = FedMedAIServer(
        client_manager=InterruptibleClientManager(),
        strategy=strategy,
    )

    total_start = time.time()

    try:
        history = fl.server.start_server(
            server_address=f"{args.host}:{args.port}",
            config=fl.server.ServerConfig(num_rounds=args.rounds),
            server=server,
        )
    except KeyboardInterrupt:
        print("\n[Server] Interrupted by user (Ctrl+C). Shutting down FL server gracefully...")
        sys.exit(0)

    total_time = time.time() - total_start

    summary = strategy.get_summary()
    print(f"\n{'='*60}")
    print(f"  FL Training Complete!")
    print(f"{'='*60}")
    print(f"  Strategy       : {args.strategy.upper()}")
    print(f"  Total Rounds   : {summary.get('total_rounds', args.rounds)}")
    print(f"  Total Time     : {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"  Avg Round Time : {summary.get('avg_round_time_seconds', 0):.1f}s")
    print(f"  Best Metric    : {summary.get('best_metric', 'N/A')} (Round {summary.get('best_round', 'N/A')})")
    if summary.get("bmcta") is not None:
        print(f"  BMCTA          : {summary['bmcta']*100:.2f}% (Round {summary.get('bmcta_round', 'N/A')})")
    if summary.get("bmcta_loss") is not None:
        print(f"  BMCTA Loss     : {summary['bmcta_loss']:.4f}")
    if summary.get("best_eval_loss") is not None:
        print(f"  Best Eval Loss : {summary['best_eval_loss']:.4f}")
    if summary.get("final_eval_loss") is not None:
        print(f"  Final Eval Loss: {summary['final_eval_loss']:.4f}")
    print(f"  Early Stopped  : {summary.get('early_stopped', False)}")
    if "proximal_mu" in summary or args.strategy == "fedprox":
        print(f"  Proximal mu    : {summary.get('proximal_mu', getattr(args, 'proximal_mu', 'N/A'))}")
    if "num_bn_layers_local" in summary:
        print(f"  Local BN Layers: {summary.get('num_bn_layers_local', 'N/A')}")
        print(f"  Aggregated Non-BN: {summary.get('num_non_bn_layers_aggregated', 'N/A')}")
    if "server_c_norm" in summary:
        print(f"  Final Server c Norm: {summary.get('server_c_norm', 'N/A')}")
    print(f"{'='*60}\n")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = sanitize_run_name(args.name) if args.name else None

    if args.save_dir:
        save_dir = args.save_dir
    elif run_name:
        save_dir = f"results/federated/{args.strategy}/{run_name}"
    else:
        save_dir = f"results/federated/{args.strategy}/{timestamp}"
    os.makedirs(save_dir, exist_ok=True)

    extra_metadata = {
        "run_name": run_name or timestamp,
        "strategy": args.strategy,
        "model": args.model,
        "dataset": args.dataset,
        "image_size": args.image_size,
        "adaptive_pool": args.adaptive_pool,
        "partition_mode": args.partition_mode,
        "alpha": partition_alpha(args.partition_mode),
        "partition_sha256": file_sha256(args.partition_path),
        "hardware": hardware_metadata(),
        "target_accuracy": args.target_accuracy,
        "bn_policy": "client_local" if args.strategy in fedbn_strategies else "global",
        "checkpoint_endpoint": "final_scheduled_round; best_model.pth is best-observed test, not validation selected",
        "optimizer": args.optimizer,
        "momentum": args.momentum,
        "seed": args.seed,
        "num_rounds_requested": args.rounds,
        "min_clients": args.min_clients,
        "local_epochs": args.local_epochs,
        "initial_learning_rate": args.learning_rate,
        "lr_decay_steps": args.lr_decay_steps,
        "lr_decay_gamma": args.lr_decay_gamma,
        "server_lr_min": args.server_lr_min,
        "server_eval_enabled": args.server_eval,
        "server_address": f"{args.host}:{args.port}",
        "early_stop_patience": args.early_stop_patience,
        "early_stop_metric": args.early_stop_metric,
        "early_stopped": summary.get("early_stopped", False),
        "best_metric": summary.get("best_metric"),
        "best_round": summary.get("best_round"),
    }
    if "proximal_mu" in summary or args.strategy == "fedprox":
        extra_metadata["proximal_mu"] = summary.get("proximal_mu", getattr(args, "proximal_mu", None))
    if "num_bn_layers_local" in summary:
        extra_metadata["num_bn_layers_local"] = summary.get("num_bn_layers_local")
        extra_metadata["num_non_bn_layers_aggregated"] = summary.get("num_non_bn_layers_aggregated")
    if "server_c_norm" in summary:
        extra_metadata["server_c_norm"] = summary.get("server_c_norm")

    # Save model weights checkpoints
    best_pth_size = None
    best_params = strategy.get_best_parameters()
    if best_params is not None:
        best_model = get_model(args.model, num_classes=num_classes, input_size=(args.image_size, args.image_size), adaptive_pool=args.adaptive_pool)
        set_parameters(best_model, parameters_to_ndarrays(best_params))
        best_model_path = os.path.join(save_dir, "best_model.pth")
        torch.save(best_model.state_dict(), best_model_path)
        best_pth_size = os.path.getsize(best_model_path) / 1024.0
        print(f"  Saved Best Model Checkpoint: {os.path.basename(best_model_path)} ({best_pth_size:.2f} KB)")

    if server.parameters is not None:
        final_model = get_model(args.model, num_classes=num_classes, input_size=(args.image_size, args.image_size), adaptive_pool=args.adaptive_pool)
        set_parameters(final_model, parameters_to_ndarrays(server.parameters))
        final_model_path = os.path.join(save_dir, "final_model.pth")
        torch.save(final_model.state_dict(), final_model_path)
        final_pth_size = os.path.getsize(final_model_path) / 1024.0
        print(f"  Saved Final Model Checkpoint: {os.path.basename(final_model_path)} ({final_pth_size:.2f} KB)")
        if best_pth_size is None:
            best_pth_size = final_pth_size

    if recorder is not None:
        recorder.set_model_info(
            model_name=args.model,
            model=initial_model,
            model_file_size_kb=best_pth_size,
        )

    extra_metadata["model"] = args.model
    print("[Server] Generating and saving CSV metrics, comparison plots, and rich fl_results.json...")
    saved_artifacts = strategy.save_artifacts(save_dir=save_dir, extra_metadata=extra_metadata)
    capstone_report = experiment_metrics.export(save_dir, extra_metadata)
    result_path = Path(save_dir) / "fl_results.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["capstone_metrics"] = {k: v for k, v in capstone_report.items() if k not in ("rounds", "clients", "confusion_matrices")}
    payload["artifacts"]["experiment_metrics_json"] = "experiment_metrics.json"
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for filename in ("best_model.pth", "final_model.pth"):
        if not (Path(save_dir) / filename).is_file():
            continue
        checkpoint_metadata = {
            **extra_metadata, "num_classes": num_classes,
            "complete_model": args.strategy not in fedbn_strategies,
            "checkpoint_selection": "best_observed_test" if filename.startswith("best") else "final_round",
            "checkpoint_round": summary.get("best_round") if filename.startswith("best") else (capstone_report.get("final_round") or {}).get("round"),
            "normalization_mean": [0.5] * 3, "normalization_std": [0.5] * 3,
        }
        (Path(save_dir) / filename).with_suffix(".metadata.json").write_text(json.dumps(checkpoint_metadata, indent=2), encoding="utf-8")

    print(f"\n{'='*60}")
    print(f"  FedMedAI FL Artifacts Saved Successfully!")
    print(f"{'='*60}")
    print(f"  Output Directory : {save_dir}")
    print(f"  Summary JSON     : {saved_artifacts.get('json_path')}")
    print(f"  CSV Metrics      :")
    for csv_key, csv_file in saved_artifacts.get("csv_paths", {}).items():
        print(f"    - {csv_key}: {os.path.basename(csv_file)}")
    print(f"  Comparison Plots :")
    for plot_file in saved_artifacts.get("plot_paths", []):
        print(f"    - {os.path.basename(plot_file)}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
