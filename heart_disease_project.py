from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ucimlrepo import fetch_ucirepo


RANDOM_STATE = 42
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


class IQRCapper(BaseEstimator, TransformerMixin):
    """Fit IQR bounds on training data and cap extreme values."""

    def __init__(self, multiplier=1.5):
        self.multiplier = multiplier

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        q1 = frame.quantile(0.25)
        q3 = frame.quantile(0.75)
        iqr = q3 - q1
        self.lower_ = q1 - self.multiplier * iqr
        self.upper_ = q3 + self.multiplier * iqr
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        return frame.clip(lower=self.lower_, upper=self.upper_, axis="columns").to_numpy()


def make_preprocessor(numeric, binary, nominal, scale=True):
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("iqr_cap", IQRCapper(multiplier=1.5)),
    ]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)

    binary_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
        ]
    )
    nominal_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        [
            ("numeric", numeric_pipe, numeric),
            ("binary", binary_pipe, binary),
            ("nominal", nominal_pipe, nominal),
        ]
    )


def make_mlp(hidden_layers=(32,), random_state=RANDOM_STATE):
    return MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=1200,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=random_state,
    )


def metrics_row(name, y_true, y_pred):
    return {
        "experiment": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def save_boxplots(frame, numeric, output_path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    for ax, column in zip(axes, numeric):
        sns.boxplot(y=frame[column], ax=ax)
        ax.set_title(column)
        ax.set_ylabel("")
    for ax in axes[len(numeric) :]:
        ax.axis("off")
    fig.suptitle("Numerical Feature Boxplots (Raw Values)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, output_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        cm, display_labels=["No disease (0)", "Disease (1+)"]
    ).plot(cmap="Blues", ax=ax, values_format="d")
    ax.set_title("Test Set Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    heart = fetch_ucirepo(id=45)
    X = heart.data.features.copy()
    y_raw = heart.data.targets.iloc[:, 0].copy()

    print("Dataset shape:", X.shape)
    print("Original class distribution:\n", y_raw.value_counts().sort_index())

    numeric = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
    binary = ["sex", "fbs", "exang"]
    nominal = ["cp", "restecg", "slope", "thal"]

    quality = pd.DataFrame(
        {
            "dtype": X.dtypes.astype(str),
            "missing_count": X.isna().sum(),
            "missing_percent": (X.isna().mean() * 100).round(2),
        }
    )
    quality.to_csv(OUTPUT_DIR / "data_quality.csv")
    y_raw.value_counts().sort_index().rename("count").to_csv(
        OUTPUT_DIR / "original_class_distribution.csv"
    )
    save_boxplots(X, numeric, OUTPUT_DIR / "numerical_boxplots.png")

    summary = X[numeric].describe().T
    summary.to_csv(OUTPUT_DIR / "numerical_summary.csv")

    y_binary = (y_raw > 0).astype(int)
    y_binary.value_counts().sort_index().rename("count").to_csv(
        OUTPUT_DIR / "binary_class_distribution.csv"
    )

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y_binary,
        test_size=0.30,
        stratify=y_binary,
        random_state=RANDOM_STATE,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    scaling_rows = []
    for scale_name, scale in [("No standardization", False), ("Standardized", True)]:
        pipeline = Pipeline(
            [
                (
                    "preprocessor",
                    make_preprocessor(numeric, binary, nominal, scale=scale),
                ),
                ("classifier", make_mlp((32,), RANDOM_STATE)),
            ]
        )
        pipeline.fit(X_train, y_train)
        train_pred = pipeline.predict(X_train)
        val_pred = pipeline.predict(X_val)
        test_pred = pipeline.predict(X_test)
        scaling_rows.append(
            {
                "configuration": scale_name,
                **{
                    f"train_{k}": v
                    for k, v in metrics_row("train", y_train, train_pred).items()
                    if k != "experiment"
                },
                **{
                    f"validation_{k}": v
                    for k, v in metrics_row("validation", y_val, val_pred).items()
                    if k != "experiment"
                },
                **{
                    f"test_{k}": v
                    for k, v in metrics_row("test", y_test, test_pred).items()
                    if k != "experiment"
                },
            }
        )
    scaling_results = pd.DataFrame(scaling_rows)
    scaling_results.to_csv(OUTPUT_DIR / "standardization_comparison.csv", index=False)

    configurations = {
        "8 neurons": (8,),
        "16 neurons": (16,),
        "32 neurons": (32,),
        "64 neurons": (64,),
        "128 neurons": (128,),
        "64 -> 32 neurons": (64, 32),
    }
    architecture_rows = []
    for name, hidden in configurations.items():
        pipeline = Pipeline(
            [
                (
                    "preprocessor",
                    make_preprocessor(numeric, binary, nominal, scale=True),
                ),
                ("classifier", make_mlp(hidden, RANDOM_STATE)),
            ]
        )
        pipeline.fit(X_train, y_train)
        train_pred = pipeline.predict(X_train)
        val_pred = pipeline.predict(X_val)
        test_pred = pipeline.predict(X_test)

        train_metrics = metrics_row(name, y_train, train_pred)
        val_metrics = metrics_row(name, y_val, val_pred)
        test_metrics = metrics_row(name, y_test, test_pred)
        architecture_rows.append(
            {
                "configuration": name,
                "hidden_layers": str(hidden),
                "train_accuracy": train_metrics["accuracy"],
                "validation_accuracy": val_metrics["accuracy"],
                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
            }
        )
    architecture_results = pd.DataFrame(architecture_rows)
    architecture_results.to_csv(
        OUTPUT_DIR / "architecture_comparison.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(architecture_results))
    ax.plot(
        x,
        architecture_results["train_accuracy"],
        marker="o",
        label="Train accuracy",
    )
    ax.plot(
        x,
        architecture_results["validation_accuracy"],
        marker="o",
        label="Validation accuracy",
    )
    ax.plot(
        x,
        architecture_results["test_accuracy"],
        marker="o",
        label="Test accuracy",
    )
    ax.set_xticks(x, architecture_results["configuration"], rotation=25, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("MLP Architecture Experiments")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "architecture_comparison.png", dpi=200, bbox_inches="tight"
    )
    plt.close(fig)

    # Train the selected final configuration on train + validation, then test once.
    best = architecture_results.loc[
        architecture_results["validation_accuracy"].idxmax()
    ]
    best_hidden = configurations[best["configuration"]]
    X_fit = pd.concat([X_train, X_val], axis=0)
    y_fit = pd.concat([y_train, y_val], axis=0)
    final_pipeline = Pipeline(
        [
            (
                "preprocessor",
                make_preprocessor(numeric, binary, nominal, scale=True),
            ),
            ("classifier", make_mlp(best_hidden, RANDOM_STATE)),
        ]
    )
    final_pipeline.fit(X_fit, y_fit)
    final_pred = final_pipeline.predict(X_test)
    final_metrics = metrics_row(best["configuration"], y_test, final_pred)
    pd.DataFrame([final_metrics]).to_csv(
        OUTPUT_DIR / "final_test_metrics.csv", index=False
    )
    plot_confusion_matrix(
        y_test, final_pred, OUTPUT_DIR / "final_confusion_matrix.png"
    )
    pd.DataFrame(
        [
            {
                "metric": "accuracy",
                "value": final_metrics["accuracy"],
            },
            {"metric": "precision", "value": final_metrics["precision"]},
            {"metric": "recall", "value": final_metrics["recall"]},
            {"metric": "f1", "value": final_metrics["f1"]},
        ]
    ).to_csv(OUTPUT_DIR / "final_metrics_summary.csv", index=False)

    print("\nSelected configuration:", best["configuration"])
    print(
        "Test metrics: "
        + ", ".join(
            f"{metric}={final_metrics[metric]:.4f}"
            for metric in ("accuracy", "precision", "recall", "f1")
        )
    )

if __name__ == "__main__":
    run()
