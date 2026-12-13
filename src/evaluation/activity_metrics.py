"""Activity classification metrics: per-class P/R/F1, macro F1, confusion matrices.

Two views are reported:
  * full view:   all 5 classes (including helper classes no_event / normal)
  * target view: wide / leg_bye / boundary, with helper classes merged into "other_event"
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from ..utils.labels import ACTIVITY_CLASSES, TARGET_ACTIVITIES


def classification_report(y_true: list[str], y_pred: list[str], classes: list[str]) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    present = [i for i, c in enumerate(classes) if s[i] > 0]
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    return {
        "classes": classes,
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i, c in enumerate(classes)},
        "macro_f1": float(np.mean(f[present])) if present else float("nan"),
        "macro_precision": float(np.mean(p[present])) if present else float("nan"),
        "macro_recall": float(np.mean(r[present])) if present else float("nan"),
        "accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))) if y_true else float("nan"),
        "confusion_matrix": cm.tolist(),
        "num_samples": len(y_true),
    }


def to_target_view(labels: list[str]) -> list[str]:
    return [l if l in TARGET_ACTIVITIES else "other_event" for l in labels]


def full_and_target_reports(y_true: list[str], y_pred: list[str]) -> dict:
    return {
        "full": classification_report(y_true, y_pred, ACTIVITY_CLASSES),
        "target": classification_report(to_target_view(y_true), to_target_view(y_pred), TARGET_ACTIVITIES + ["other_event"]),
    }


def plot_confusion(cm: list[list[int]], classes: list[str], path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.2 * len(classes) + 2, 1.1 * len(classes) + 1.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
