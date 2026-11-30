"""Classification and client-fairness metrics from fixed-size confusion matrices.

Rows are true labels and columns are predicted labels. Macro metrics include all
dataset classes (undefined precision/recall is zero). Pooled F1 is computed after
summing counts, never by averaging client F1 scores.
"""

import json
import numpy as np


def metrics_from_confusion_matrix(matrix):
    cm = np.asarray(matrix)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.shape[0] == 0:
        raise ValueError("Confusion matrix must be nonempty and square")
    if not np.isfinite(cm).all() or (cm < 0).any() or not np.equal(cm, np.floor(cm)).all():
        raise ValueError("Confusion matrix must contain nonnegative integer counts")
    cm = cm.astype(np.int64)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = np.diag(cm)
    precision = np.divide(tp, predicted, out=np.zeros(len(cm), dtype=float), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(len(cm), dtype=float), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(cm), dtype=float), where=(precision + recall) > 0)
    total = int(support.sum())
    return {
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1_score": float(f1.mean()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "f1_weighted": float(np.dot(f1, support) / total) if total else 0.0,
        "balanced_accuracy": float(recall[support > 0].mean()) if total else 0.0,
        "precision_class": precision.tolist(),
        "recall_class": recall.tolist(),
        "f1_score_class": f1.tolist(),
        "support_class": support.tolist(),
        "num_examples": total,
        "confusion_matrix": cm.tolist(),
    }


def scalar_classification_metrics(metrics):
    return {key: metrics[key] for key in (
        "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "balanced_accuracy"
    )}


def aggregate_evaluation_metrics(client_metrics):
    """Pool client confusion counts and report equal-client accuracy fairness.

    Legacy clients without confusion counts still contribute accuracy/fairness;
    pooled P/R/F1 are omitted unless every nonempty client supplied valid counts.
    """
    clients = [(int(n), m) for n, m in client_metrics if int(n) > 0]
    if not clients:
        return {}
    total = sum(n for n, _ in clients)
    accuracies = np.asarray([float(m["accuracy"]) for _, m in clients])
    result = {
        "accuracy": sum(n * float(m["accuracy"]) for n, m in clients) / total,
        "mean_client_accuracy": float(accuracies.mean()),
        "worst_client_accuracy": float(accuracies.min()),
        "best_client_accuracy": float(accuracies.max()),
        "client_accuracy_variance": float(accuracies.var(ddof=0)),
        "client_accuracy_std": float(accuracies.std(ddof=0)),
        "client_accuracy_gap": float(accuracies.max() - accuracies.min()),
        "evaluated_clients": len(clients),
        "evaluated_examples": total,
    }
    matrices = []
    for n, metrics in clients:
        payload = metrics.get("confusion_matrix_json")
        if payload is None:
            return result
        cm = np.asarray(json.loads(payload))
        checked = metrics_from_confusion_matrix(cm)
        if checked["num_examples"] != n:
            raise ValueError("Client confusion matrix count differs from num_examples")
        if matrices and cm.shape != matrices[0].shape:
            raise ValueError("Clients returned incompatible class maps")
        matrices.append(cm)
    pooled = metrics_from_confusion_matrix(np.sum(matrices, axis=0))
    result.update(scalar_classification_metrics(pooled))
    result["confusion_matrix_json"] = json.dumps(pooled["confusion_matrix"])
    return result
