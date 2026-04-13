"""
Pipeline de données :
  1. Téléchargement des résultats présidentielle 2022 T1 par commune
  2. Calcul des parts de vote par bloc politique
  3. Jointure avec les features IRIS
  4. Sauvegarde du dataset fusionné
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import requests
import pandas as pd
import numpy as np
from config import (
    DATA_RAW, DATA_PROCESSED, MODELS_DIR,
    IRIS_CLUSTERED_PATH,
    ELECTORAL_URL, ELECTORAL_RAW_PATH, IRIS_ELECTORAL_PATH,
    BLOC_INDICES, ARRONDISSEMENT_MAP, TARGET_COLS,
)


# ── Download ─────────────────────────────────────────────────────────────────

def download_electoral_data(force: bool = False) -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    if ELECTORAL_RAW_PATH.exists() and not force:
        print(f"[data] Données électorales déjà présentes : {ELECTORAL_RAW_PATH}")
        return

    print(f"[data] Téléchargement depuis {ELECTORAL_URL} …")
    r = requests.get(ELECTORAL_URL, allow_redirects=True, timeout=180, stream=True)
    r.raise_for_status()

    total = 0
    with open(ELECTORAL_RAW_PATH, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            f.write(chunk)
            total += len(chunk)

    print(f"[data] Téléchargé {total / 1e6:.1f} Mo → {ELECTORAL_RAW_PATH}")


# ── Parse ─────────────────────────────────────────────────────────────────────

def _read_electoral_csv() -> pd.DataFrame:
    """
    Lit le fichier brut du Ministère de l'Intérieur (présidentielle 2022 T1).

    Format : 1 ligne par commune, 103 colonnes (19 générales + 12 × 7 candidats).
    Le header CSV ne contient que 26 noms (mauvais) → on le saute.

    Ordre candidats (officiel) :
      0=ARTHAUD  1=ROUSSEL   2=MACRON      3=LASSALLE  4=LE PEN    5=ZEMMOUR
      6=MÉLENCHON 7=HIDALGO  8=JADOT       9=PÉCRESSE 10=POUTOU  11=DUPONT-AIGNAN
    """
    general = [
        "dept_code", "dept_name", "com_code", "com_name", "etat",
        "inscrits", "abstentions", "pct_abs_ins", "votants", "pct_vot_ins",
        "blancs", "pct_blancs_ins", "pct_blancs_vot", "nuls", "pct_nuls_ins", "pct_nuls_vot",
        "exprimes", "pct_exp_ins", "pct_exp_vot",
    ]
    cand_fields = ["num", "sexe", "nom", "prenom", "voix", "pct_voix_ins", "pct_voix_exp"]
    all_cols = general + [f"{f}_{i}" for i in range(12) for f in cand_fields]

    for enc in ["latin-1", "utf-8", "cp1252"]:
        try:
            df = pd.read_csv(
                ELECTORAL_RAW_PATH,
                sep=";",
                encoding=enc,
                skiprows=1,          # sauter le header mal formé (26 colonnes au lieu de 103)
                names=all_cols,
                dtype=str,
                on_bad_lines="skip",
            )
            if df.shape[1] == len(all_cols) and len(df) > 1000:
                print(f"[data] Lecture OK : {enc}, shape={df.shape}")
                return df
        except Exception as e:
            print(f"[data] Encodage {enc} échoué : {e}")
            continue
    raise ValueError("Impossible de lire le fichier électoral.")


def parse_electoral_data() -> pd.DataFrame:
    """
    Retourne un DataFrame : code_commune + pct_gauche/centre/droite/extreme_droite.
    """
    df = _read_electoral_csv()

    # ── Validation candidats ──
    detected = [df[f"nom_{i}"].iloc[0] for i in range(12)]
    print(f"[data] Candidats : {detected}")

    # ── Code commune 5 chiffres ──
    df["code_commune"] = (
        df["dept_code"].str.strip().str.zfill(2)
        + df["com_code"].str.strip().str.zfill(3)
    )

    # ── Conversion numérique (décimal français = virgule) ──
    num_cols = ["inscrits", "exprimes"] + [f"voix_{i}" for i in range(12)]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col].str.replace(",", "."), errors="coerce").fillna(0)

    # ── Blocs ──
    result = df[["code_commune", "inscrits", "exprimes"]].copy()
    result = result.rename(columns={"exprimes": "exprime"})

    for bloc, indices in BLOC_INDICES.items():
        voix_sum = sum(df[f"voix_{i}"] for i in indices)
        result[f"pct_{bloc}"] = np.where(
            result["exprime"] > 0, voix_sum / result["exprime"] * 100, np.nan
        )

    result["abstention_rate"] = np.where(
        result["inscrits"] > 0,
        1 - result["exprime"] / result["inscrits"],
        np.nan,
    )

    result = result.dropna(subset=TARGET_COLS)
    print(f"[data] Communes parsées : {len(result)}")
    return result


# ── Merge IRIS + Electoral ─────────────────────────────────────────────────────

def _derive_commune_code(iris_series: pd.Series) -> pd.Series:
    """Dérive le code commune INSEE 5 chiffres depuis le code IRIS 9 chiffres."""
    com = iris_series.str[:5]
    # Remplacer arrondissements (Paris, Lyon, Marseille) par commune principale
    return com.map(lambda c: ARRONDISSEMENT_MAP.get(c, c))


def merge_iris_electoral(electoral_df: pd.DataFrame) -> pd.DataFrame:
    """Fusionne les features IRIS avec les résultats électoraux par commune."""
    print("[data] Chargement iris_clustered.parquet …")
    iris = pd.read_parquet(IRIS_CLUSTERED_PATH)

    iris["code_commune"] = _derive_commune_code(iris["IRIS"])

    # Jointure gauche : chaque IRIS reçoit les résultats de sa commune
    merged = iris.merge(electoral_df, on="code_commune", how="left")

    n_total = len(merged)
    n_matched = merged[TARGET_COLS[0]].notna().sum()
    print(f"[data] IRIS fusionnés : {n_matched}/{n_total} ({n_matched/n_total*100:.1f} %)")

    # Ajouter département
    merged["dept_code"] = merged["code_commune"].str[:2]

    return merged


# ── Features ──────────────────────────────────────────────────────────────────

def select_features(df: pd.DataFrame) -> list:
    """Sélectionne les features numériques pertinentes pour la prédiction électorale."""
    exclude_prefixes = (
        "IRIS", "code_", "dept_", "pct_", "pred_",
        "inscrits", "exprime", "abstention", "pca_", "umap_",
    )
    exclude_exact = {"COM", "cluster"}

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    features = [
        c for c in numeric_cols
        if not any(c.startswith(p) for p in exclude_prefixes)
        and c not in exclude_exact
    ]

    # Exclure colonnes avec trop de valeurs manquantes (> 30 %)
    thresh = 0.30
    null_rates = df[features].isnull().mean()
    features = [c for c in features if null_rates[c] <= thresh]

    print(f"[data] Features sélectionnées : {len(features)}")
    return features


# ── Main ──────────────────────────────────────────────────────────────────────

def run_pipeline(force: bool = False) -> pd.DataFrame:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if IRIS_ELECTORAL_PATH.exists() and not force:
        print(f"[data] Dataset déjà présent : {IRIS_ELECTORAL_PATH}")
        return pd.read_parquet(IRIS_ELECTORAL_PATH)

    download_electoral_data(force=force)

    print("[data] Parsing des résultats électoraux …")
    electoral = parse_electoral_data()

    print("[data] Fusion IRIS × élections …")
    merged = merge_iris_electoral(electoral)

    merged.to_parquet(IRIS_ELECTORAL_PATH, index=False)
    print(f"[data] Dataset sauvegardé : {IRIS_ELECTORAL_PATH} ({len(merged)} lignes)")

    return merged


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Forcer le re-téléchargement")
    args = parser.parse_args()
    run_pipeline(force=args.force)
