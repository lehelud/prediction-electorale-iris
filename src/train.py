"""
Entraînement des modèles de prédiction électorale au niveau IRIS.

Stratégie :
  - 4 régressions XGBoost (une par bloc politique)
  - Features : socio-démographiques IRIS (déjà calculées)
  - Cible : % de vote par bloc au niveau commune
    (chaque IRIS hérite du résultat de sa commune → apprentissage du lien démographie/vote)
  - Évaluation : R², MAE par bloc (cross-validation 5 folds)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor

from config import (
    IRIS_ELECTORAL_PATH, MODELS_DIR, METRICS_PATH, TARGET_COLS, BLOC_LABELS,
)
from data_pipeline import select_features, run_pipeline


# ── Build model ───────────────────────────────────────────────────────────────

def build_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            reg_alpha=0.1,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )),
    ])


# ── Train ────────────────────────────────────────────────────────────────────

def train(force: bool = False) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Charger ou construire le dataset ──
    if not IRIS_ELECTORAL_PATH.exists():
        print("[train] Dataset manquant, lancement du pipeline …")
        run_pipeline()

    df = pd.read_parquet(IRIS_ELECTORAL_PATH)
    features = select_features(df)

    X = df[features]
    metrics_all = {}

    for target in TARGET_COLS:
        bloc = target.replace("pct_", "")
        model_path = MODELS_DIR / f"model_{bloc}.joblib"

        if model_path.exists() and not force:
            print(f"[train] Modèle déjà présent : {model_path}")
            continue

        y = df[target]
        mask = y.notna()
        X_fit, y_fit = X[mask], y[mask]

        print(f"\n[train] {BLOC_LABELS.get(bloc, bloc)} — {mask.sum()} samples")

        # ── Cross-validation ──
        pipe = build_pipeline()
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_results = cross_validate(
            pipe, X_fit, y_fit, cv=cv,
            scoring=["r2", "neg_mean_absolute_error"],
            return_train_score=False,
            n_jobs=-1,
        )
        r2_mean  = cv_results["test_r2"].mean()
        mae_mean = -cv_results["test_neg_mean_absolute_error"].mean()
        print(f"  CV R²={r2_mean:.3f}  MAE={mae_mean:.2f} pts")

        # ── Entraînement final (all data) ──
        pipe.fit(X_fit, y_fit)
        joblib.dump(pipe, model_path)
        print(f"  Modèle sauvegardé → {model_path}")

        metrics_all[bloc] = {
            "r2":  round(r2_mean, 4),
            "mae": round(mae_mean, 4),
            "n_train": int(mask.sum()),
        }

    # ── Métriques globales ──
    if metrics_all:
        with open(METRICS_PATH, "w") as f:
            json.dump(metrics_all, f, indent=2)
        print(f"\n[train] Métriques sauvegardées → {METRICS_PATH}")

    return metrics_all


# ── Feature importance ────────────────────────────────────────────────────────

def get_feature_importance(bloc: str, top_n: int = 20) -> pd.DataFrame:
    model_path = MODELS_DIR / f"model_{bloc}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {model_path}")

    pipe = joblib.load(model_path)
    xgb = pipe.named_steps["model"]

    df = pd.read_parquet(IRIS_ELECTORAL_PATH)
    features = select_features(df)

    importances = xgb.feature_importances_
    fi = (
        pd.DataFrame({"feature": features, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return fi


# ── Predict ───────────────────────────────────────────────────────────────────

def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les colonnes pred_* au DataFrame."""
    features = select_features(df)
    X = df[features]

    for target in TARGET_COLS:
        bloc = target.replace("pct_", "")
        model_path = MODELS_DIR / f"model_{bloc}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Modèle manquant : {model_path}. Lancez train.py d'abord.")
        pipe = joblib.load(model_path)
        df[f"pred_{bloc}"] = pipe.predict(X).clip(0, 100)

    # Normaliser pour que la somme = 100
    pred_cols = [f"pred_{b}" for b in ["gauche", "centre", "droite", "extreme_droite"]]
    total = df[pred_cols].sum(axis=1).replace(0, np.nan)
    for c in pred_cols:
        df[c] = df[c] / total * 100

    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-entraîner même si modèles existent")
    args = parser.parse_args()
    train(force=args.force)
