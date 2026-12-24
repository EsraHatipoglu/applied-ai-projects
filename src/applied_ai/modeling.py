"""Model registry and leak-free scikit-learn Pipeline builders."""

from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from applied_ai.datasets import TaskType


def build_models(task_type: TaskType, random_state: int = 42) -> dict[str, Pipeline]:
    """Construct leak-free scikit-learn Pipelines for the requested task type.

    Wrapping ``StandardScaler`` inside ``Pipeline`` guarantees scaling parameters
    are always fit exclusively on training folds during both hold-out evaluation
    and cross-validation.
    """
    if task_type == "classification":
        estimators = {
            "LogisticRegression": LogisticRegression(max_iter=1000),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "SVC": SVC(random_state=random_state),
        }
    elif task_type == "regression":
        estimators = {
            "LinearRegression": LinearRegression(),
            "Ridge": Ridge(alpha=1.0),
            "RandomForestRegressor": RandomForestRegressor(
                n_estimators=100, random_state=random_state
            ),
        }
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")

    return {
        name: Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        for name, estimator in estimators.items()
    }
