"""Final Model Training and Independent Test Evaluation Module for Purity.

Academic Context: BCA, 8th Semester, Tribhuvan University - Project III.
Project: Purity - Water Quality Classification and Potability Prediction System.
Phase: 4.3 - Final Model Training and Independent Test Evaluation.

CRITICAL ARCHITECTURAL CONSTRAINTS:
- Strictly NO Scikit-learn (sklearn), SciPy, Seaborn, or third-party ML frameworks.
- Pure custom algorithms and preprocessing from backend.ml.
- Outer partition: 2,620 training records, 656 reserved test records.
- Outer test partition is completely untouched until all models are trained.
- No synthetic oversampling (no SMOTE) or external data.
- Deterministic execution with fixed seeds.
- Preprocessing: Mean Imputation + Manual Standard Scaling fitted strictly on training data.
- Comprehensive 11-metric evaluation on the reserved test partition.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.ml.data_split import load_and_split_data
from backend.ml.eda import CANONICAL_FEATURES, DEFAULT_DATA_PATH, TARGET_COLUMN
from backend.ml.imputation import ManualImputer
from backend.ml.logistic_regression import ManualLogisticRegression
from backend.ml.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    evaluate_classification,
    f1_score,
    macro_f1_score,
    macro_precision_score,
    macro_recall_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from backend.ml.random_forest import ManualRandomForest
from backend.ml.scaling import ManualStandardScaler
from backend.ml.svm import ManualSVM

REPORTS_DIR = PROJECT_ROOT / "reports" / "model_evaluation"


def verify_outer_partition_and_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Verify raw dataset and recreate the established outer stratified partition.

    Returns:
        Tuple of (X_outer_train, X_outer_test, y_outer_train, y_outer_test).

    Raises:
        ValueError: If partition sizes, class distributions, or integrity checks fail.
    """
    if not DEFAULT_DATA_PATH.exists():
        raise FileNotFoundError(f"Approved dataset not found at {DEFAULT_DATA_PATH}")

    df_raw = pd.read_csv(DEFAULT_DATA_PATH)
    if len(df_raw) != 3276:
        raise ValueError(f"Expected 3,276 records in raw dataset, found {len(df_raw)}")

    if TARGET_COLUMN not in df_raw.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset")

    for col in CANONICAL_FEATURES:
        if col not in df_raw.columns:
            raise ValueError(f"Canonical feature '{col}' missing from raw dataset")

    # Recreate outer split with established configuration: test_size=0.20, random_state=42
    X_train, X_test, y_train, y_test = load_and_split_data(
        DEFAULT_DATA_PATH, test_size=0.20, random_state=42
    )

    # Verify outer training partition
    if len(X_train) != 2620:
        raise ValueError(f"Expected 2,620 outer training records, got {len(X_train)}")
    train_counts = y_train.value_counts().to_dict()
    if train_counts.get(0, 0) != 1598 or train_counts.get(1, 0) != 1022:
        raise ValueError(f"Unexpected training class counts: {train_counts}")

    # Verify reserved outer test partition
    if len(X_test) != 656:
        raise ValueError(f"Expected 656 outer test records, got {len(X_test)}")
    test_counts = y_test.value_counts().to_dict()
    if test_counts.get(0, 0) != 400 or test_counts.get(1, 0) != 256:
        raise ValueError(f"Unexpected test class counts: {test_counts}")

    # Verify disjointness
    overlap = set(X_train.index).intersection(set(X_test.index))
    if len(overlap) != 0:
        raise ValueError(f"Index overlap detected between train and test: {len(overlap)} rows")

    return X_train, X_test, y_train, y_test


def fit_and_apply_outer_preprocessing(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Fit Mean Imputer and Standard Scaler strictly on training data and transform both sets.

    Args:
        X_train: Raw outer training feature DataFrame (2620, 9).
        X_test: Raw outer test feature DataFrame (656, 9).

    Returns:
        Tuple of (X_train_proc, X_test_proc, preprocessing_metadata).
    """
    # 1. Fit Imputer strictly on outer training data
    imputer = ManualImputer(strategy="mean")
    imputer.fit(X_train)
    X_train_imp = imputer.transform(X_train)
    X_test_imp = imputer.transform(X_test)

    # 2. Fit Scaler strictly on imputed outer training data
    scaler = ManualStandardScaler()
    scaler.fit(X_train_imp)
    X_train_proc = scaler.transform(X_train_imp)
    X_test_proc = scaler.transform(X_test_imp)

    # 3. Record training-derived statistics
    imputation_values = {col: round(float(imputer.statistics_[col]), 5) for col in CANONICAL_FEATURES}
    scaling_means = {col: round(float(scaler.mean_[col]), 5) for col in CANONICAL_FEATURES}
    scaling_stds = {col: round(float(scaler.scale_[col]), 5) for col in CANONICAL_FEATURES}

    # Zero-variance check matching ManualStandardScaler's zero/near-zero scale threshold
    zero_variance_cols = [
        col for col, s in scaler.scale_.items() if s == 0.0 or s < 1e-12
    ]

    metadata = {
        "imputation_strategy": "mean",
        "training_imputation_values": imputation_values,
        "training_scaling_means": scaling_means,
        "training_scaling_stds": scaling_stds,
        "feature_order": list(CANONICAL_FEATURES),
        "zero_variance_features_handled": zero_variance_cols,
    }

    return X_train_proc, X_test_proc, metadata


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Tuple[ManualLogisticRegression, Dict[str, Any]]:
    """Train selected Logistic Regression configuration (LR-2) on full outer training pool."""
    params = {
        "id": "LR-2",
        "learning_rate": 0.05,
        "epochs": 1000,
        "threshold": 0.50,
    }

    t0 = time.time()
    model = ManualLogisticRegression(
        learning_rate=params["learning_rate"],
        epochs=params["epochs"],
        threshold=params["threshold"],
    )
    model.fit(X_train, y_train)
    fit_time = time.time() - t0

    train_info = {
        "candidate_id": "LR-2",
        "algorithm": "Logistic Regression",
        "params": params,
        "training_records": len(X_train),
        "fit_time_sec": round(fit_time, 4),
        "final_loss": float(model.loss_history_[-1]),
        "n_iter": int(model.n_iter_),
        "bias": float(model.bias_),
        "weights_l2_norm": float(np.linalg.norm(model.weights_)),
        "feature_weights": {
            col: round(float(w), 5) for col, w in zip(CANONICAL_FEATURES, model.weights_)
        },
    }
    return model, train_info


def train_svm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Tuple[ManualSVM, Dict[str, Any]]:
    """Train selected SVM configuration (SVM-3) on full outer training pool."""
    params = {
        "id": "SVM-3",
        "kernel": "rbf",
        "C": 1.0,
        "tol": 0.05,
        "gamma": "scale",
        "max_passes": 3,
        "max_iter": 500,
        "alpha_eps": 1e-5,
    }

    t0 = time.time()
    model = ManualSVM(
        C=params["C"],
        kernel=params["kernel"],
        gamma=params["gamma"],
        tol=params["tol"],
        max_passes=params["max_passes"],
        max_iter=params["max_iter"],
        alpha_eps=params["alpha_eps"],
    )
    model.fit(X_train, y_train)
    fit_time = time.time() - t0

    train_info = {
        "candidate_id": "SVM-3",
        "algorithm": "Support Vector Machine",
        "params": params,
        "training_records": len(X_train),
        "fit_time_sec": round(fit_time, 4),
        "converged": bool(model.converged_),
        "n_iter": int(model.n_iter_),
        "n_passes": int(model.n_passes_),
        "n_updates": int(model.n_updates_),
        "n_support": int(model.n_support_),
        "support_vector_ratio": round(float(model.n_support_ / len(X_train)), 4),
        "bias": float(model.bias_),
        "gamma_resolved": float(model.gamma_),
    }
    return model, train_info


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Tuple[ManualRandomForest, Dict[str, Any]]:
    """Train selected Random Forest configuration (RF-Base) on full outer training pool."""
    params = {
        "id": "RF-Base",
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "random_state": 42,
        "min_impurity_decrease": 0.0,
    }

    t0 = time.time()
    model = ManualRandomForest(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_split=params["min_samples_split"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        random_state=params["random_state"],
        min_impurity_decrease=params["min_impurity_decrease"],
    )
    model.fit(X_train, y_train)
    fit_time = time.time() - t0

    feature_importances = {
        col: round(float(imp), 5)
        for col, imp in zip(CANONICAL_FEATURES, model.feature_importances_)
    }

    tree_depths = [tree.max_depth_ for tree in model.estimators_]
    tree_nodes = [tree.n_nodes_ for tree in model.estimators_]

    train_info = {
        "candidate_id": "RF-Base",
        "algorithm": "Random Forest",
        "params": params,
        "training_records": len(X_train),
        "fit_time_sec": round(fit_time, 4),
        "n_estimators": int(model.n_estimators_),
        "mean_tree_depth": round(float(np.mean(tree_depths)), 2),
        "max_tree_depth": int(np.max(tree_depths)),
        "mean_tree_nodes": round(float(np.mean(tree_nodes)), 2),
        "feature_importances": feature_importances,
    }
    return model, train_info


def evaluate_final_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    score_type: str,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a trained final model on the reserved outer test partition.

    Args:
        model: Trained classifier instance.
        X_test: Preprocessed test feature DataFrame (656, 9).
        y_test: Ground truth test target Series (656,).
        score_type: Type of continuous score ('proba' or 'margin').

    Returns:
        Tuple of (metrics_dict, y_pred, y_score, (fpr, tpr, thresholds)).
    """
    y_pred = model.predict(X_test)

    if score_type == "proba":
        y_score = model.predict_proba(X_test)[:, 1]
    elif score_type == "margin":
        y_score = model.decision_function(X_test)
    else:
        raise ValueError(f"Unknown score_type '{score_type}'")

    metrics = evaluate_classification(y_test, y_pred, y_score)
    fpr, tpr, thresholds = roc_curve(y_test, y_score)

    return metrics, y_pred, y_score, (fpr, tpr, thresholds)


def generate_visualizations(
    evaluation_results: Dict[str, Any],
    roc_curves_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
    output_dir: Path,
) -> None:
    """Generate the four mandatory academic Matplotlib visualizations for Phase 4.3."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Confusion Matrices Comparison
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    model_keys = ["logistic_regression", "svm", "random_forest"]
    titles = [
        "Logistic Regression (LR-2)\nThreshold = 0.50",
        "Support Vector Machine (SVM-3)\nRBF Kernel (C=1.0, tol=0.05)",
        "Random Forest (RF-Base)\n100 Trees (sqrt features)",
    ]

    for ax, key, title in zip(axes, model_keys, titles):
        cm = np.array(evaluation_results[key]["metrics"]["confusion_matrix"])
        tn, fp = cm[0, 0], cm[0, 1]
        fn, tp = cm[1, 0], cm[1, 1]
        total = cm.sum()

        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0 (Non-Potable)", "Pred 1 (Potable)"], fontsize=9)
        ax.set_yticklabels(["True 0 (Non-Potable)", "True 1 (Potable)"], fontsize=9)
        ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
        ax.set_ylabel("True Label", fontsize=10, fontweight="bold")

        labels = [
            [f"TN = {tn}\n({tn/total*100:.1f}%)", f"FP = {fp}\n({fp/total*100:.1f}%)"],
            [f"FN = {fn}\n({fn/total*100:.1f}%)", f"TP = {tp}\n({tp/total*100:.1f}%)"],
        ]
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                text_color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, labels[i][j], ha="center", va="center",
                        color=text_color, fontsize=10, fontweight="bold")

    plt.tight_layout()
    chart1_path = output_dir / "phase4_3_confusion_matrices.png"
    fig.savefig(chart1_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {chart1_path.name}")

    # -------------------------------------------------------------------------
    # 2. Key Metrics Comparison (Accuracy, Balanced Accuracy, Macro F1, ROC-AUC)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics_names = ["Accuracy", "Balanced Accuracy", "Macro F1", "ROC-AUC"]
    x = np.arange(len(metrics_names))
    width = 0.25

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    model_labels = ["Logistic Regression (LR-2)", "SVM (SVM-3)", "Random Forest (RF-Base)"]

    for i, (key, label, color) in enumerate(zip(model_keys, model_labels, colors)):
        m = evaluation_results[key]["metrics"]
        vals = [m["accuracy"], m["balanced_accuracy"], m["macro_avg"]["f1"], m["roc_auc"]]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=label, color=color, alpha=0.85, edgecolor="black")

        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_ylabel("Score (0.0 to 1.0)", fontsize=11, fontweight="bold")
    ax.set_title("Phase 4.3 Final Model Comparison on Independent Outer Test Set (N=656)",
                 fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 1.0)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.6, label="Random Baseline (0.50)")
    ax.legend(loc="lower right", framealpha=0.95, fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    chart2_path = output_dir / "phase4_3_metrics_comparison.png"
    fig.savefig(chart2_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {chart2_path.name}")

    # -------------------------------------------------------------------------
    # 3. Class-Specific Performance Comparison (Class 0 vs Class 1)
    # -------------------------------------------------------------------------
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 5))
    class_metric_names = ["Precision", "Recall", "F1-Score"]
    x_c = np.arange(len(class_metric_names))

    # Class 0 (Non-potable)
    for i, (key, label, color) in enumerate(zip(model_keys, model_labels, colors)):
        m0 = evaluation_results[key]["metrics"]["class_0"]
        vals = [m0["precision"], m0["recall"], m0["f1"]]
        bars = ax0.bar(x_c + (i - 1) * width, vals, width, label=label, color=color, alpha=0.85, edgecolor="black")
        for bar in bars:
            h = bar.get_height()
            ax0.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax0.set_title("Class 0: Non-Potable Water (N=400)", fontsize=11, fontweight="bold", pad=10)
    ax0.set_xticks(x_c)
    ax0.set_xticklabels(class_metric_names, fontsize=10, fontweight="bold")
    ax0.set_ylabel("Score", fontsize=10, fontweight="bold")
    ax0.set_ylim(0.0, 1.1)
    ax0.grid(axis="y", linestyle=":", alpha=0.6)
    ax0.legend(loc="lower right", fontsize=8)

    # Class 1 (Potable)
    for i, (key, label, color) in enumerate(zip(model_keys, model_labels, colors)):
        m1 = evaluation_results[key]["metrics"]["class_1"]
        vals = [m1["precision"], m1["recall"], m1["f1"]]
        bars = ax1.bar(x_c + (i - 1) * width, vals, width, label=label, color=color, alpha=0.85, edgecolor="black")
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax1.set_title("Class 1: Potable Water (N=256)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xticks(x_c)
    ax1.set_xticklabels(class_metric_names, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Score", fontsize=10, fontweight="bold")
    ax1.set_ylim(0.0, 1.1)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8)

    plt.suptitle("Class-Specific Precision, Recall, and F1 on Reserved Test Partition",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    chart3_path = output_dir / "phase4_3_class_performance.png"
    fig.savefig(chart3_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {chart3_path.name}")

    # -------------------------------------------------------------------------
    # 4. ROC Curves
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 7))

    for key, label, color in zip(model_keys, model_labels, colors):
        fpr, tpr = roc_curves_dict[key]
        auc_val = evaluation_results[key]["metrics"]["roc_auc"]
        ax.plot(fpr, tpr, color=color, linewidth=2.0, label=f"{label} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, alpha=0.7, label="Random Guess (AUC = 0.5000)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11, fontweight="bold")
    ax.set_title("Receiver Operating Characteristic (ROC) Curves\nIndependent Outer Test Partition (N=656)",
                 fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    chart4_path = output_dir / "phase4_3_roc_curves.png"
    fig.savefig(chart4_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {chart4_path.name}")


def execute_final_evaluation() -> Dict[str, Any]:
    """Execute complete Phase 4.3 training and evaluation pipeline."""
    print("=" * 72)
    print("PURITY - PHASE 4.3: FINAL MODEL TRAINING & INDEPENDENT TEST EVALUATION")
    print("Academic Context: BCA 8th Sem, Tribhuvan University - Project III")
    print("=" * 72)

    # -------------------------------------------------------------------------
    # Step 1: Verification
    # -------------------------------------------------------------------------
    print("\n[Step 1] Verifying raw dataset integrity and recreating outer partition...")
    X_train, X_test, y_train, y_test = verify_outer_partition_and_data()
    print(f"  Outer Training Pool: {len(X_train)} records (Class 0: 1,598, Class 1: 1,022)")
    print(f"  Reserved Outer Test: {len(X_test)} records (Class 0: 400, Class 1: 256)")
    print("  Index Disjointness: VERIFIED (0 overlapping rows)")

    # -------------------------------------------------------------------------
    # Step 2: Preprocessing
    # -------------------------------------------------------------------------
    print("\n[Step 2] Executing leakage-safe preprocessing (Mean Imputation + Standard Scaling)...")
    X_train_proc, X_test_proc, prep_metadata = fit_and_apply_outer_preprocessing(X_train, X_test)
    print("  Imputer & Scaler fitted strictly on 2,620 outer training records.")
    print("  Preprocessed training feature shape:", X_train_proc.shape)
    print("  Preprocessed test feature shape:    ", X_test_proc.shape)

    # -------------------------------------------------------------------------
    # Step 3: Final Model Training
    # -------------------------------------------------------------------------
    print("\n[Step 3] Retraining selected models on the complete 2,620-record outer training pool...")

    # 3.1 Logistic Regression
    print("  Training Logistic Regression (LR-2: lr=0.05, epochs=1000, threshold=0.50)...")
    lr_model, lr_info = train_logistic_regression(X_train_proc, y_train)
    print(f"    LR-2 completed in {lr_info['fit_time_sec']}s (Final Loss: {lr_info['final_loss']:.5f})")

    # 3.2 Support Vector Machine
    print("  Training Support Vector Machine (SVM-3: C=1.0, tol=0.05, gamma='scale', RBF)...")
    svm_model, svm_info = train_svm(X_train_proc, y_train)
    print(f"    SVM-3 completed in {svm_info['fit_time_sec']}s | Converged: {svm_info['converged']} | Passes: {svm_info['n_passes']} | Iter: {svm_info['n_iter']} | Updates: {svm_info['n_updates']} | Support Vectors: {svm_info['n_support']} ({svm_info['support_vector_ratio']*100:.1f}%)")

    # If SVM-3 did not converge, warn explicitly
    if not svm_info["converged"]:
        print("    [WARNING] SVM-3 did not achieve full KKT convergence on 2,620 training records within max_iter=500!")
    else:
        print("    [SUCCESS] SVM-3 successfully converged satisfying all KKT conditions on 2,620 records.")

    # 3.3 Random Forest
    print("  Training Random Forest (RF-Base: 100 trees, max_features='sqrt', seed=42)...")
    rf_model, rf_info = train_random_forest(X_train_proc, y_train)
    print(f"    RF-Base completed in {rf_info['fit_time_sec']}s | Mean Depth: {rf_info['mean_tree_depth']} | Mean Nodes: {rf_info['mean_tree_nodes']}")

    # -------------------------------------------------------------------------
    # Step 4: Independent Test Evaluation
    # -------------------------------------------------------------------------
    print("\n[Step 4] Evaluating final models on the reserved 656-record outer test partition...")

    # LR evaluation
    lr_metrics, lr_pred, lr_score, lr_roc = evaluate_final_model(lr_model, X_test_proc, y_test, score_type="proba")
    print(f"  LR-2:    Acc={lr_metrics['accuracy']:.4f} | BalAcc={lr_metrics['balanced_accuracy']:.4f} | MacroF1={lr_metrics['macro_avg']['f1']:.4f} | ROC-AUC={lr_metrics['roc_auc']:.4f}")

    # SVM evaluation
    svm_metrics, svm_pred, svm_score, svm_roc = evaluate_final_model(svm_model, X_test_proc, y_test, score_type="margin")
    print(f"  SVM-3:   Acc={svm_metrics['accuracy']:.4f} | BalAcc={svm_metrics['balanced_accuracy']:.4f} | MacroF1={svm_metrics['macro_avg']['f1']:.4f} | ROC-AUC={svm_metrics['roc_auc']:.4f}")

    # RF evaluation
    rf_metrics, rf_pred, rf_score, rf_roc = evaluate_final_model(rf_model, X_test_proc, y_test, score_type="proba")
    print(f"  RF-Base: Acc={rf_metrics['accuracy']:.4f} | BalAcc={rf_metrics['balanced_accuracy']:.4f} | MacroF1={rf_metrics['macro_avg']['f1']:.4f} | ROC-AUC={rf_metrics['roc_auc']:.4f}")

    # Prepare structured results
    # Convert numpy types to native Python for JSON serialization
    def serialize_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "confusion_matrix": m["confusion_matrix"].tolist() if isinstance(m["confusion_matrix"], np.ndarray) else m["confusion_matrix"],
            "tn": int(m["tn"]),
            "fp": int(m["fp"]),
            "fn": int(m["fn"]),
            "tp": int(m["tp"]),
            "accuracy": float(m["accuracy"]),
            "class_0": {
                "precision": float(m["class_0"]["precision"]),
                "recall": float(m["class_0"]["recall"]),
                "f1": float(m["class_0"]["f1"]),
                "support": int(m["class_0"]["support"]),
            },
            "class_1": {
                "precision": float(m["class_1"]["precision"]),
                "recall": float(m["class_1"]["recall"]),
                "f1": float(m["class_1"]["f1"]),
                "support": int(m["class_1"]["support"]),
            },
            "macro_avg": {
                "precision": float(m["macro_avg"]["precision"]),
                "recall": float(m["macro_avg"]["recall"]),
                "f1": float(m["macro_avg"]["f1"]),
            },
            "balanced_accuracy": float(m["balanced_accuracy"]),
            "roc_auc": float(m["roc_auc"]) if m["roc_auc"] is not None else None,
        }

    final_results = {
        "metadata": {
            "academic_context": "Tribhuvan University, BCA 8th Sem, Project III",
            "project": "Purity - Water Quality Classification and Potability Prediction System",
            "phase": "4.3 - Final Model Training and Independent Test Evaluation",
            "dataset": "Kaggle Water Potability Dataset (3,276 records)",
            "outer_partition": {
                "training_records": 2620,
                "test_records": 656,
                "split_ratio": "80:20",
                "random_state": 42,
            },
            "test_class_distribution": {
                "class_0_non_potable": 400,
                "class_1_potable": 256,
            },
            "preprocessing": prep_metadata,
        },
        "logistic_regression": {
            "candidate_id": "LR-2",
            "algorithm": "Logistic Regression",
            "training_info": lr_info,
            "metrics": serialize_metrics(lr_metrics),
        },
        "svm": {
            "candidate_id": "SVM-3",
            "algorithm": "Support Vector Machine (RBF Kernel)",
            "training_info": svm_info,
            "metrics": serialize_metrics(svm_metrics),
        },
        "random_forest": {
            "candidate_id": "RF-Base",
            "algorithm": "Random Forest",
            "training_info": rf_info,
            "metrics": serialize_metrics(rf_metrics),
        },
    }

    # -------------------------------------------------------------------------
    # Step 5: Visualizations
    # -------------------------------------------------------------------------
    print("\n[Step 5] Generating academic evaluation visualizations...")
    roc_dict = {
        "logistic_regression": (lr_roc[0], lr_roc[1]),
        "svm": (svm_roc[0], svm_roc[1]),
        "random_forest": (rf_roc[0], rf_roc[1]),
    }
    generate_visualizations(final_results, roc_dict, REPORTS_DIR)

    # -------------------------------------------------------------------------
    # Step 6: Save Structured JSON Artifact
    # -------------------------------------------------------------------------
    json_path = REPORTS_DIR / "phase4_3_final_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)
    print(f"\n[Step 6] Saved structured final results: {json_path}")

    return final_results


if __name__ == "__main__":
    execute_final_evaluation()
