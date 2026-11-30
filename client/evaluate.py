"""Local evaluation routine on validation/test sets to calculate loss and accuracy."""

import torch
import torch.nn as nn
import numpy as np
from monitoring.classification import metrics_from_confusion_matrix


def evaluate(model, test_loader, device, num_classes=None):
    """Evaluate model on test dataset.

    Computes loss, accuracy, precision, recall, F1-score, and confusion matrix.
    """
    criterion = nn.CrossEntropyLoss()
    model.eval()

    total_loss = 0.0
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64) if num_classes else None
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.view(-1).long().to(device)
            outputs = model(images)
            if matrix is None:
                matrix = np.zeros((outputs.shape[1], outputs.shape[1]), dtype=np.int64)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs.data, 1)
            np.add.at(matrix, (labels.cpu().numpy(), predicted.cpu().numpy()), 1)
            total += labels.numel()
    if matrix is None:
        raise ValueError("num_classes is required when evaluating an empty loader")
    avg_loss = total_loss / total if total else 0.0
    eval_metrics = metrics_from_confusion_matrix(matrix)
    eval_metrics["loss"] = avg_loss
    return avg_loss, eval_metrics
