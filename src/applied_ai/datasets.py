"""Dataset loaders for the Applied AI benchmark suite.

Loads standard scikit-learn benchmark datasets (Iris, Wine, Diabetes) by default
so the project runs cleanly out of the box with zero manual setup. Optional local
CSV overrides are also supported via ``data_dir``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
from sklearn.datasets import load_diabetes, load_iris, load_wine

TaskType = Literal["classification", "regression"]


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata and data container for a single ML benchmark task."""

    key: str
    title: str
    task_type: TaskType
    target_column: str
    df: pd.DataFrame
    csv_filename: str
    class_names: tuple[str, ...] | None = None

    @property
    def X(self) -> pd.DataFrame:
        return self.df.drop(columns=[self.target_column])

    @property
    def y(self) -> pd.Series:
        return self.df[self.target_column]


def _load_or_build(
    csv_path: Path | None,
    fallback_builder,
    target_column: str,
) -> pd.DataFrame:
    if csv_path is not None and csv_path.exists():
        df = pd.read_csv(csv_path)
        if target_column not in df.columns:
            raise ValueError(
                f"Expected target column '{target_column}' in {csv_path}, "
                f"found {list(df.columns)}"
            )
        return df
    return fallback_builder()


def load_iris_task(data_dir: Path | None = None) -> DatasetSpec:
    """Load the Iris multi-class classification dataset (150 x 5)."""
    csv_name = "G01_Iris_Cicekleri.csv"
    csv_path = Path(data_dir) / csv_name if data_dir else None

    def _build() -> pd.DataFrame:
        bunch = load_iris(as_frame=True)
        frame = bunch.frame.copy()
        return frame.rename(columns={"target": "species"})

    df = _load_or_build(csv_path, _build, "species")
    return DatasetSpec(
        key="iris",
        title="Iris Species Classification",
        task_type="classification",
        target_column="species",
        df=df,
        csv_filename=csv_name,
        class_names=("setosa", "versicolor", "virginica"),
    )


def load_wine_task(data_dir: Path | None = None) -> DatasetSpec:
    """Load the Wine chemical measurements dataset (178 x 14)."""
    csv_name = "G02_Kimyasal_Olcumler.csv"
    csv_path = Path(data_dir) / csv_name if data_dir else None

    def _build() -> pd.DataFrame:
        bunch = load_wine(as_frame=True)
        frame = bunch.frame.copy()
        return frame.rename(columns={"target": "wine_class"})

    df = _load_or_build(csv_path, _build, "wine_class")
    return DatasetSpec(
        key="wine",
        title="Wine Cultivar Classification",
        task_type="classification",
        target_column="wine_class",
        df=df,
        csv_filename=csv_name,
        class_names=("class_0", "class_1", "class_2"),
    )


def load_diabetes_task(data_dir: Path | None = None) -> DatasetSpec:
    """Load the Diabetes disease progression regression dataset (442 x 11)."""
    csv_name = "G03_Diyabet_Ilerleme_Verisi.csv"
    csv_path = Path(data_dir) / csv_name if data_dir else None

    def _build() -> pd.DataFrame:
        bunch = load_diabetes(as_frame=True)
        frame = bunch.frame.copy()
        return frame.rename(columns={"target": "progression_score"})

    df = _load_or_build(csv_path, _build, "progression_score")
    return DatasetSpec(
        key="diabetes",
        title="Diabetes Progression Regression",
        task_type="regression",
        target_column="progression_score",
        df=df,
        csv_filename=csv_name,
    )


def load_tasks(
    selection: str = "all",
    data_dir: Path | None = None,
) -> list[DatasetSpec]:
    """Return one or all benchmark tasks selected by key."""
    registry = {
        "iris": load_iris_task,
        "wine": load_wine_task,
        "diabetes": load_diabetes_task,
    }
    if selection == "all":
        return [loader(data_dir) for loader in registry.values()]
    if selection not in registry:
        raise ValueError(
            f"Unknown task '{selection}'. Choose from: all, {', '.join(registry)}"
        )
    return [registry[selection](data_dir)]
