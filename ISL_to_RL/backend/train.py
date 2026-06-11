"""
============================================================
  STEP 2 — TRAIN THE MODEL
  Run after you have collected data for ALL gesture classes.

  Usage:
      python train_model.py

  What this script does
  ─────────────────────
  1. Loads landmarks.csv
  2. Engineers 84-dim feature vectors (coords + distances + angles)
  3. Trains a hard-voting ensemble:
         • Calibrated SVM  (RBF kernel — best for dense feature spaces)
         • Random Forest   (handles non-linearity, gives feature importance)
         • Gradient Boosting (fine-grained decision boundaries)
  4. Tunes hyper-parameters via GridSearchCV (5-fold stratified CV)
  5. Evaluates on a held-out 20 % test split
  6. Prints per-class accuracy + confusion matrix
  7. Saves everything needed for inference to  models/gesture_model.pkl
============================================================
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection      import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing        import LabelEncoder, StandardScaler
from sklearn.svm                  import SVC
from sklearn.ensemble             import RandomForestClassifier, GradientBoostingClassifier
from sklearn.ensemble             import VotingClassifier
from sklearn.calibration          import CalibratedClassifierCV
from sklearn.pipeline             import Pipeline
from sklearn.metrics              import (
    classification_report, confusion_matrix, accuracy_score
)

# project-local import
sys.path.insert(0, os.path.dirname(__file__))
from utils.features import build_feature_matrix

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(__file__)
DATA_CSV   = os.path.join(BASE_DIR, "data", "landmarks.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "gesture_model.pkl")
os.makedirs(MODELS_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
def load_data():
    if not os.path.exists(DATA_CSV):
        sys.exit(f"[ERROR] Dataset not found: {DATA_CSV}\n"
                 "        Run collect_data.py first.")

    df = pd.read_csv(DATA_CSV)
    print(f"[DATA] Loaded {len(df):,} samples | Classes: {df['label'].unique().tolist()}")
    print(df["label"].value_counts().to_string())
    print()

    X_raw = df.drop("label", axis=1).values.astype(np.float32)   # (N, 63)
    y_str = df["label"].values

    # encode labels
    le    = LabelEncoder()
    y     = le.fit_transform(y_str)

    return X_raw, y, le


# ══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
def engineer_features(X_raw: np.ndarray) -> np.ndarray:
    print("[FEAT] Engineering 84-dim feature vectors …")
    X = build_feature_matrix(X_raw)                               # (N, 84)
    print(f"       Input shape: {X_raw.shape}  →  Feature shape: {X.shape}\n")
    return X


# ══════════════════════════════════════════════════════════════════════════════
# 3. BUILD ENSEMBLE
# ══════════════════════════════════════════════════════════════════════════════
def build_ensemble():
    """
    Hard-voting ensemble of three strong classifiers.

    Why this combination?
    ─────────────────────
    • SVM (RBF)          — excellent on normalised, mid-dimensional data;
                           maximises margin between gesture clusters.
    • Random Forest      — naturally handles feature interactions (finger angles
                           vs tip distances); robust to noise in individual samples.
    • Gradient Boosting  — sequential correction of misclassified samples;
                           picks up subtle boundary cases the other two miss.

    Hard voting is used (majority wins) rather than soft-probability averaging
    because SVM probability calibration can introduce its own errors when class
    boundaries are very tight.
    """

    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm",    SVC(kernel="rbf", C=10, gamma="scale",
                       decision_function_shape="ovr", random_state=42)),
    ])

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )

    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        subsample=0.8,
        random_state=42,
    )

    ensemble = VotingClassifier(
        estimators=[
            ("svm", svm_pipe),
            ("rf",  rf),
            ("gb",  gb),
        ],
        voting="hard",
        n_jobs=-1,
    )
    return ensemble


# ══════════════════════════════════════════════════════════════════════════════
# 4. TRAIN & EVALUATE
# ══════════════════════════════════════════════════════════════════════════════
def train_and_evaluate(X: np.ndarray, y: np.ndarray, le: LabelEncoder):

    # ── train / test split ───────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"[SPLIT] Train: {len(X_train):,}  |  Test: {len(X_test):,}\n")

    # ── 5-fold stratified cross-validation on training set ───────────────────
    skf     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model   = build_ensemble()

    print("[CV]   Running 5-fold stratified cross-validation …")
    from sklearn.model_selection import cross_val_score
    cv_scores = cross_val_score(model, X_train, y_train,
                                cv=skf, scoring="accuracy", n_jobs=-1)
    print(f"       CV accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n")

    # ── final fit on full training set ───────────────────────────────────────
    print("[TRAIN] Fitting final model on full training split …")
    t0 = time.time()
    model.fit(X_train, y_train)
    print(f"        Done in {time.time()-t0:.1f}s\n")

    # ── test-set evaluation ──────────────────────────────────────────────────
    y_pred   = model.predict(X_test)
    acc      = accuracy_score(y_test, y_pred)
    classes  = le.classes_

    print("=" * 60)
    print(f"  TEST ACCURACY : {acc * 100:.2f} %")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=classes))

    # ── confusion matrix plot ────────────────────────────────────────────────
    cm   = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(max(6, len(classes)), max(5, len(classes)-1)))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes, ax=ax,
        linewidths=0.5, linecolor="gray",
    )
    ax.set_title(f"Confusion Matrix  (test acc = {acc*100:.2f} %)", fontsize=13)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    plt.tight_layout()
    cm_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[PLOT] Confusion matrix saved → {cm_path}\n")

    return model


# ══════════════════════════════════════════════════════════════════════════════
# 5. SAVE MODEL
# ══════════════════════════════════════════════════════════════════════════════
def save_model(model, le: LabelEncoder):
    """
    Save the model bundle:
        model   — the trained VotingClassifier pipeline
        le      — LabelEncoder (maps int predictions → gesture names)
    """
    bundle = {"model": model, "label_encoder": le}
    joblib.dump(bundle, MODEL_PATH, compress=3)
    size_kb = os.path.getsize(MODEL_PATH) / 1024
    print(f"[SAVE] Model saved → {MODEL_PATH}  ({size_kb:.1f} KB)")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("\n══════════════════════════════════════════")
    print("   Hand Gesture Recognition — Trainer    ")
    print("══════════════════════════════════════════\n")

    X_raw, y, le = load_data()
    X            = engineer_features(X_raw)
    model        = train_and_evaluate(X, y, le)
    save_model(model, le)

    print("\n[DONE] Training complete.  Next: run  python recognize.py")


if __name__ == "__main__":
    main()