"""Training, hold-out evaluation, and k-fold cross-validation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from applied_ai.datasets import DatasetSpec
from applied_ai.modeling import build_models


@dataclass
class TaskResult:
    """Complete evaluation outcome for one dataset across all candidate models."""

    spec: DatasetSpec
    metrics: list[dict[str, Any]]
    best_model_name: str
    best_pipeline: Pipeline
    y_test: np.ndarray
    y_pred_best: np.ndarray
    conf_matrix: np.ndarray | None = None


def evaluate_task(
    spec: DatasetSpec,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
) -> TaskResult:
    """Split, cross-validate, fit, and evaluate all models for ``spec``."""
    X, y = spec.X, spec.y
    stratify = y if spec.task_type == "classification" else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    if spec.task_type == "classification":
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        cv_scoring = "f1_macro"
    else:
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        cv_scoring = "r2"

    models = build_models(spec.task_type, random_state=random_state)
    rows: list[dict[str, Any]] = []
    fitted: dict[str, tuple[Pipeline, np.ndarray]] = {}

    for name, pipeline in models.items():
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring=cv_scoring)
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        fitted[name] = (pipeline, preds)

        if spec.task_type == "classification":
            rows.append({
                "task": spec.key,
                "task_type": spec.task_type,
                "model": name,
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
                "cv_score_mean": round(float(cv_scores.mean()), 4),
                "cv_score_std": round(float(cv_scores.std()), 4),
                "cv_metric": cv_scoring,
            })
        else:
            rows.append({
                "task": spec.key,
                "task_type": spec.task_type,
                "model": name,
                "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                "rmse": round(float(root_mean_squared_error(y_test, preds)), 4),
                "r2": round(float(r2_score(y_test, preds)), 4),
                "cv_score_mean": round(float(cv_scores.mean()), 4),
                "cv_score_std": round(float(cv_scores.std()), 4),
                "cv_metric": cv_scoring,
            })

    sort_key = "macro_f1" if spec.task_type == "classification" else "r2"
    best_row = max(rows, key=lambda r: (r[sort_key], r["cv_score_mean"]))
    best_name = best_row["model"]
    best_pipe, best_preds = fitted[best_name]

    cm = None
    if spec.task_type == "classification":
        cm = confusion_matrix(y_test, best_preds)

    return TaskResult(
        spec=spec,
        metrics=rows,
        best_model_name=best_name,
        best_pipeline=best_pipe,
        y_test=np.asarray(y_test),
        y_pred_best=np.asarray(best_preds),
        conf_matrix=cm,
    )
