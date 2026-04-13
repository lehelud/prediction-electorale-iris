from pathlib import Path

# ── Paths ───────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

IRIS_FEATURES_PATH = Path("/home/ubuntu/data/iris_features.parquet")
IRIS_CLUSTERED_PATH = Path("/home/ubuntu/results/iris_clustered.parquet")
ELECTORAL_RAW_PATH = DATA_RAW / "presidentielle_2022_t1.csv"
IRIS_ELECTORAL_PATH = DATA_PROCESSED / "iris_electoral.parquet"
METRICS_PATH = DATA_PROCESSED / "model_metrics.json"

# ── Electoral data ───────────────────────────────────────────────────────────
# Résultats présidentielle 2022 T1 par commune — data.gouv.fr
ELECTORAL_URL = (
    "https://static.data.gouv.fr/resources/"
    "election-presidentielle-des-10-et-24-avril-2022-resultats-definitifs-du-1er-tour/"
    "20220414-152459/resultats-par-niveau-subcom-t1-france-entiere.txt"
)

# Candidats dans l'ordre officiel (numéro 1 → 12)
CANDIDATE_ORDER = [
    "ARTHAUD",        # 0
    "ROUSSEL",        # 1
    "MACRON",         # 2
    "LASSALLE",       # 3
    "LE PEN",         # 4
    "ZEMMOUR",        # 5
    "MÉLENCHON",      # 6
    "HIDALGO",        # 7
    "JADOT",          # 8
    "PÉCRESSE",       # 9
    "POUTOU",         # 10
    "DUPONT-AIGNAN",  # 11
]

# Blocs politiques : indices dans CANDIDATE_ORDER
BLOC_INDICES = {
    "gauche":         [0, 1, 6, 7, 8, 10],   # ARTHAUD, ROUSSEL, MÉLENCHON, HIDALGO, JADOT, POUTOU
    "centre":         [2, 3],                  # MACRON, LASSALLE
    "droite":         [9, 11],                 # PÉCRESSE, DUPONT-AIGNAN
    "extreme_droite": [4, 5],                  # LE PEN, ZEMMOUR
}

BLOC_LABELS = {
    "gauche":         "Gauche",
    "centre":         "Centre",
    "droite":         "Droite",
    "extreme_droite": "Extrême Droite",
}

BLOC_COLORS = {
    "gauche":         "#E01B24",
    "centre":         "#F5A623",
    "droite":         "#1565C0",
    "extreme_droite": "#6A0572",
}

# Communes spéciales : arrondissements → commune principale
# Présidentielle publie les résultats par commune (pas par arrondissement)
ARRONDISSEMENT_MAP = {
    **{f"751{i:02d}": "75056" for i in range(1, 21)},   # Paris 75101-75120
    **{f"6938{i}":    "69123" for i in range(1, 10)},    # Lyon  69381-69389
    **{f"132{i:02d}": "13055" for i in range(1, 17)},    # Marseille 13201-13216
}

TARGET_COLS = [f"pct_{b}" for b in BLOC_INDICES]
