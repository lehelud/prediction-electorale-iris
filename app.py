"""
app2 — Prédiction électorale au niveau IRIS
Présidentielle 2022 · Blocs politiques

Streamlit application
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import spearmanr

pd.set_option("styler.render.max_elements", 1_000_000)

from config import (
    IRIS_ELECTORAL_PATH, MODELS_DIR, METRICS_PATH, TARGET_COLS,
    BLOC_LABELS, BLOC_COLORS,
)
from data_pipeline import run_pipeline, select_features
from train import train, get_feature_importance, predict

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Prédiction Électorale IRIS",
    page_icon="🗳️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS minimaliste ──────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #f8f9fa;
    border-left: 4px solid #1565C0;
    padding: 12px 16px;
    border-radius: 4px;
    margin-bottom: 8px;
}
.bloc-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.85em;
    font-weight: 600;
    color: white;
    margin: 2px;
}
</style>
""", unsafe_allow_html=True)

DEPT_NAMES = {
    "01": "Ain", "02": "Aisne", "03": "Allier", "04": "Alpes-de-Haute-Provence",
    "05": "Hautes-Alpes", "06": "Alpes-Maritimes", "07": "Ardèche", "08": "Ardennes",
    "09": "Ariège", "10": "Aube", "11": "Aude", "12": "Aveyron",
    "13": "Bouches-du-Rhône", "14": "Calvados", "15": "Cantal", "16": "Charente",
    "17": "Charente-Maritime", "18": "Cher", "19": "Corrèze", "2A": "Corse-du-Sud",
    "2B": "Haute-Corse", "21": "Côte-d'Or", "22": "Côtes-d'Armor", "23": "Creuse",
    "24": "Dordogne", "25": "Doubs", "26": "Drôme", "27": "Eure",
    "28": "Eure-et-Loir", "29": "Finistère", "30": "Gard", "31": "Haute-Garonne",
    "32": "Gers", "33": "Gironde", "34": "Hérault", "35": "Ille-et-Vilaine",
    "36": "Indre", "37": "Indre-et-Loire", "38": "Isère", "39": "Jura",
    "40": "Landes", "41": "Loir-et-Cher", "42": "Loire", "43": "Haute-Loire",
    "44": "Loire-Atlantique", "45": "Loiret", "46": "Lot", "47": "Lot-et-Garonne",
    "48": "Lozère", "49": "Maine-et-Loire", "50": "Manche", "51": "Marne",
    "52": "Haute-Marne", "53": "Mayenne", "54": "Meurthe-et-Moselle", "55": "Meuse",
    "56": "Morbihan", "57": "Moselle", "58": "Nièvre", "59": "Nord",
    "60": "Oise", "61": "Orne", "62": "Pas-de-Calais", "63": "Puy-de-Dôme",
    "64": "Pyrénées-Atlantiques", "65": "Hautes-Pyrénées", "66": "Pyrénées-Orientales",
    "67": "Bas-Rhin", "68": "Haut-Rhin", "69": "Rhône", "70": "Haute-Saône",
    "71": "Saône-et-Loire", "72": "Sarthe", "73": "Savoie", "74": "Haute-Savoie",
    "75": "Paris", "76": "Seine-Maritime", "77": "Seine-et-Marne", "78": "Yvelines",
    "79": "Deux-Sèvres", "80": "Somme", "81": "Tarn", "82": "Tarn-et-Garonne",
    "83": "Var", "84": "Vaucluse", "85": "Vendée", "86": "Vienne",
    "87": "Haute-Vienne", "88": "Vosges", "89": "Yonne", "90": "Territoire de Belfort",
    "91": "Essonne", "92": "Hauts-de-Seine", "93": "Seine-Saint-Denis",
    "94": "Val-de-Marne", "95": "Val-d'Oise",
    "971": "Guadeloupe", "972": "Martinique", "973": "Guyane",
    "974": "La Réunion", "976": "Mayotte",
}

# ── Dictionnaire des variables IRIS ──────────────────────────────────────────
FEATURE_LABELS = {
    # Population & démographie
    "LOG_POP":                      "Population (log)",
    "PART_JEUNES":                  "Part des jeunes (0–29 ans) %",
    "PART_SENIORS":                 "Part des seniors (60+ ans) %",
    "PCT_ACTIFS":                   "Part des actifs %",
    "PCT_ETR":                      "Part d'étrangers %",
    "PCT_IMM":                      "Part d'immigrés %",
    # Catégories socio-professionnelles (CS)
    "PCT_CS1":                      "CS1 — Agriculteurs exploitants %",
    "PCT_CS2":                      "CS2 — Artisans, commerçants, chefs d'entreprise %",
    "PCT_CS3":                      "CS3 — Cadres et professions intel. supérieures %",
    "PCT_CS4":                      "CS4 — Professions intermédiaires %",
    "PCT_CS5":                      "CS5 — Employés %",
    "PCT_CS6":                      "CS6 — Ouvriers %",
    "PCT_CS7":                      "CS7 — Retraités %",
    "PCT_CS8":                      "CS8 — Autres sans activité %",
    # Emploi & revenus
    "TAUX_CHOM":                    "Taux de chômage %",
    # Logement
    "TAUX_HLM":                     "Taux de logements sociaux (HLM) %",
    "TAUX_PROPRIO":                 "Taux de propriétaires %",
    "TAUX_VACANCE":                 "Taux de logements vacants %",
    "PART_MAISONS":                 "Part de maisons individuelles %",
    "PART_BATI_ANCIEN":             "Part du bâti d'avant 1946 %",
    "PART_BATI_RECENT":             "Part du bâti récent (après 1990) %",
    "PART_BATI_TRENTES_GLORIEUSES": "Part du bâti Trente Glorieuses (1946–1990) %",
    # Mobilité
    "TAUX_MOBILITE_DOUCE":          "Mobilité douce (vélo/marche) %",
    "TAUX_TC":                      "Usage des transports en commun %",
    "TAUX_VOITURE_TRAVAIL":         "Usage voiture domicile–travail %",
    "TAUX_SANS_VOITURE":            "Ménages sans voiture %",
    "TAUX_MULTI_VOITURES":          "Ménages multi-voitures %",
}

def feat_label(col: str) -> str:
    return FEATURE_LABELS.get(col, col)


# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if not IRIS_ELECTORAL_PATH.exists():
        return None
    df = pd.read_parquet(IRIS_ELECTORAL_PATH)
    df["dept_name"] = df["dept_code"].map(DEPT_NAMES).fillna(df["dept_code"])
    return df


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH) as f:
        return json.load(f)


def models_trained() -> bool:
    return all((MODELS_DIR / f"model_{b}.joblib").exists()
               for b in ["gauche", "centre", "droite", "extreme_droite"])


@st.cache_data(show_spinner=False)
def get_predictions(_df: pd.DataFrame) -> pd.DataFrame:
    return predict(_df.copy())


# ── Sidebar ──────────────────────────────────────────────────────────────────

def sidebar(df: pd.DataFrame) -> tuple[str, str]:
    st.sidebar.title("🗳️ Paramètres")

    depts = sorted(df["dept_code"].dropna().unique())
    dept_options = ["Tous"] + [f"{d} — {DEPT_NAMES.get(d, d)}" for d in depts]
    dept_sel = st.sidebar.selectbox("Département", dept_options)

    bloc_sel = st.sidebar.selectbox(
        "Bloc à analyser",
        list(BLOC_LABELS.keys()),
        format_func=lambda b: BLOC_LABELS[b],
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "**Source** : Présidentielle 2022 T1 · Ministère de l'Intérieur  \n"
        "**Features** : Recensement INSEE 2021 (IRIS)"
    )

    return dept_sel, bloc_sel


# ── Pages ─────────────────────────────────────────────────────────────────────

def page_setup():
    st.title("🗳️ Prédiction Électorale au niveau IRIS")
    st.markdown("""
    Cette application prédit les scores électoraux (présidentielle 2022) par zone IRIS,
    en utilisant des données socio-démographiques du recensement INSEE 2021.

    **Avant de commencer**, lancez le pipeline de données puis l'entraînement des modèles.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Pipeline de données")
        st.caption("Télécharge et fusionne les données électorales avec les IRIS.")
        force_dl = st.checkbox("Forcer le re-téléchargement")
        if st.button("🔄 Lancer le pipeline", use_container_width=True):
            with st.spinner("Téléchargement + fusion en cours…"):
                try:
                    run_pipeline(force=force_dl)
                    st.success("Pipeline terminé !")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Erreur : {e}")

    with col2:
        st.subheader("2. Entraînement des modèles")
        st.caption("Entraîne 4 modèles XGBoost (un par bloc politique).")
        force_train = st.checkbox("Forcer le ré-entraînement")
        if st.button("🤖 Entraîner les modèles", use_container_width=True, disabled=not IRIS_ELECTORAL_PATH.exists()):
            with st.spinner("Entraînement en cours… (peut prendre quelques minutes)"):
                try:
                    metrics = train(force=force_train)
                    st.success("Entraînement terminé !")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Erreur : {e}")

    # Statut
    st.markdown("---")
    c1, c2 = st.columns(2)
    c1.metric("Dataset IRIS-électoral", "✅ Présent" if IRIS_ELECTORAL_PATH.exists() else "❌ Manquant")
    c2.metric("Modèles XGBoost", "✅ Prêts" if models_trained() else "❌ Non entraînés")


def page_predictions(df: pd.DataFrame, dept_sel: str, bloc_sel: str):
    st.title("📊 Prédictions par IRIS")

    if not models_trained():
        st.warning("Modèles non encore entraînés. Allez dans **Configuration** pour les entraîner.")
        return

    with st.spinner("Calcul des prédictions…"):
        df_pred = get_predictions(df)

    # Filtre département
    dept_code = dept_sel.split(" — ")[0] if dept_sel != "Tous" else None
    display = df_pred[df_pred["dept_code"] == dept_code] if dept_code else df_pred
    display = display.copy()

    # ── Métriques globales ──
    metrics = load_metrics()
    if metrics:
        st.subheader("Performance du modèle (CV 5-fold)")
        cols = st.columns(4)
        for i, (bloc, label) in enumerate(BLOC_LABELS.items()):
            m = metrics.get(bloc, {})
            cols[i].metric(
                label,
                f"R² = {m.get('r2', 0):.3f}",
                f"MAE = {m.get('mae', 0):.2f} pts",
            )
        st.markdown("---")

    # ── Vue agrégée : top départements ──
    st.subheader(f"Classement départements — {BLOC_LABELS[bloc_sel]}")

    dept_agg = (
        df_pred.groupby(["dept_code", "dept_name"])
        .agg(**{f"pred_{bloc_sel}": (f"pred_{bloc_sel}", "mean")})
        .reset_index()
        .sort_values(f"pred_{bloc_sel}", ascending=False)
    )
    dept_agg["dept_label"] = dept_agg["dept_code"] + " – " + dept_agg["dept_name"]

    fig_bar = px.bar(
        dept_agg,
        x=f"pred_{bloc_sel}",
        y="dept_label",
        orientation="h",
        color=f"pred_{bloc_sel}",
        color_continuous_scale=[[0, "#f0f0f0"], [1, BLOC_COLORS[bloc_sel]]],
        labels={f"pred_{bloc_sel}": "Score prédit (%)", "dept_label": "Département"},
        height=900,
    )
    fig_bar.update_layout(
        yaxis=dict(autorange="reversed", tickfont=dict(size=10)),
        coloraxis_showscale=False,
        margin=dict(l=0, r=20, t=10, b=10),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # ── Tableau IRIS ──
    st.markdown("---")
    st.subheader("Détail par IRIS")

    pred_cols = [f"pred_{b}" for b in BLOC_LABELS]
    pct_cols  = [f"pct_{b}"  for b in BLOC_LABELS]

    show_cols = ["IRIS", "code_commune", "dept_name"] + pred_cols
    if all(c in display.columns for c in pct_cols):
        show_cols += pct_cols

    display_table = display[show_cols].dropna(subset=[f"pred_{bloc_sel}"])

    # Renommage
    rename = {"IRIS": "Code IRIS", "code_commune": "Commune", "dept_name": "Département"}
    for b, l in BLOC_LABELS.items():
        rename[f"pred_{b}"] = f"Prédit – {l} (%)"
        rename[f"pct_{b}"]  = f"Réel – {l} (%)"
    display_table = display_table.rename(columns=rename)

    # Formatage via column_config (évite la limite Styler)
    pct_display_cols = [c for c in display_table.columns if "%" in c]
    col_cfg = {c: st.column_config.NumberColumn(c, format="%.1f") for c in pct_display_cols}
    st.dataframe(
        display_table,
        column_config=col_cfg,
        use_container_width=True,
        height=400,
    )
    st.caption(f"{len(display_table):,} IRIS affichés")


@st.cache_data(show_spinner=False)
def compute_correlations(_df: pd.DataFrame, bloc: str) -> dict[str, float]:
    """Corrélation de Spearman entre chaque feature et le score du bloc."""
    from data_pipeline import select_features
    features = select_features(_df)
    target = f"pct_{bloc}"
    if target not in _df.columns:
        return {}
    y = _df[target].dropna()
    idx = y.index
    corrs = {}
    for f in features:
        x = _df.loc[idx, f].fillna(_df[f].median())
        try:
            r, _ = spearmanr(x, y)
            corrs[f] = float(r)
        except Exception:
            corrs[f] = 0.0
    return corrs


def page_importance(dept_sel: str, bloc_sel: str):
    st.title("🔍 Importance des variables")

    if not models_trained():
        st.warning("Modèles non encore entraînés.")
        return

    bloc = st.selectbox(
        "Bloc politique",
        list(BLOC_LABELS.keys()),
        index=list(BLOC_LABELS.keys()).index(bloc_sel),
        format_func=lambda b: BLOC_LABELS[b],
        key="fi_bloc",
    )

    top_n = st.slider("Nombre de variables", 10, 40, 20)

    try:
        fi = get_feature_importance(bloc, top_n=top_n)
    except FileNotFoundError as e:
        st.error(str(e))
        return

    # ── Ajouter sens d'influence (corrélation Spearman) ──
    df_full = load_data()
    corrs = compute_correlations(df_full, bloc)
    fi["corr"]      = fi["feature"].map(corrs).fillna(0)
    fi["direction"] = fi["corr"].apply(lambda r: "▲ positif" if r >= 0 else "▼ négatif")
    fi["label"]     = fi["feature"].apply(feat_label)

    # ── Graphique ──
    color_map = {"▲ positif": BLOC_COLORS[bloc], "▼ négatif": "#aaaaaa"}
    fi_plot = fi.copy()
    fi_plot["y_label"] = fi_plot["label"] + "  " + fi_plot["direction"]

    fig = px.bar(
        fi_plot,
        x="importance",
        y="y_label",
        orientation="h",
        color="direction",
        color_discrete_map=color_map,
        labels={"importance": "Importance (gain)", "y_label": ""},
        height=max(450, top_n * 26),
    )
    fig.update_layout(
        yaxis=dict(autorange="reversed", tickfont=dict(size=11)),
        legend_title_text="Sens d'influence",
        margin=dict(l=0, r=20, t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"**▲ positif** : plus la variable est élevée, plus le score {BLOC_LABELS[bloc]} prédit est haut.  \n"
        f"**▼ négatif** : relation inverse. Mesure = corrélation de Spearman sur l'ensemble des IRIS."
    )

    # ── Tableau ──
    st.subheader("Tableau détaillé")
    tbl = fi[["label", "feature", "importance", "corr", "direction"]].copy()
    tbl.columns = ["Variable", "Code INSEE", "Importance (gain)", "Corrélation Spearman", "Sens"]
    st.dataframe(
        tbl,
        column_config={
            "Importance (gain)":     st.column_config.NumberColumn(format="%.5f"),
            "Corrélation Spearman":  st.column_config.NumberColumn(format="%.3f"),
        },
        use_container_width=True,
        hide_index=True,
    )


def page_explorer(df: pd.DataFrame, dept_sel: str, bloc_sel: str):
    st.title("🗺️ Exploration IRIS (espace démographique)")

    if not models_trained():
        st.warning("Modèles non encore entraînés.")
        return

    df_pred = get_predictions(df)

    # Filtre département
    dept_code = dept_sel.split(" — ")[0] if dept_sel != "Tous" else None
    display = df_pred[df_pred["dept_code"] == dept_code].copy() if dept_code else df_pred.copy()

    if "umap_x" not in display.columns:
        st.info("Coordonnées UMAP non disponibles — affichage PCA à la place.")
        x_col, y_col = "pca_x", "pca_y"
    else:
        x_col, y_col = "umap_x", "umap_y"

    bloc = st.selectbox(
        "Couleur = score prédit pour :",
        list(BLOC_LABELS.keys()),
        index=list(BLOC_LABELS.keys()).index(bloc_sel),
        format_func=lambda b: BLOC_LABELS[b],
        key="umap_bloc",
    )

    sample = display.sample(min(5000, len(display)), random_state=42)

    fig = px.scatter(
        sample,
        x=x_col, y=y_col,
        color=f"pred_{bloc}",
        color_continuous_scale=[[0, "#e8e8e8"], [1, BLOC_COLORS[bloc]]],
        hover_data={"IRIS": True, "dept_name": True, f"pred_{bloc}": ":.1f"},
        labels={
            x_col: "Composante 1",
            y_col: "Composante 2",
            f"pred_{bloc}": f"{BLOC_LABELS[bloc]} prédit (%)",
        },
        opacity=0.6,
        height=600,
    )
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"Chaque point = 1 IRIS. Axes = espace démographique réduit ({x_col.upper()}). "
        f"La couleur indique le score prédit pour le bloc {BLOC_LABELS[bloc]}. "
        f"Échantillon : {len(sample):,} IRIS."
    )


# ── Page Méthodologie ─────────────────────────────────────────────────────────

def page_methodologie():
    st.title("📖 Méthodologie")

    # ── 1. Objectif ──
    st.header("1. Objectif")
    st.markdown("""
    Cette application prédit les **scores électoraux par bloc politique** à l'échelle des
    **zones IRIS** (Îlots Regroupés pour l'Information Statistique, INSEE), la maille
    géographique infra-communale la plus fine disponible en France (~2 000 habitants/IRIS).

    Les résultats électoraux officiels n'existent pas au niveau IRIS — ils sont publiés
    par commune ou bureau de vote. Le modèle apprend donc le **lien statistique entre
    le profil socio-démographique d'un IRIS et le vote de sa commune**, puis généralise
    cette relation pour prédire n'importe quel IRIS.
    """)

    # ── 2. Sources de données ──
    st.header("2. Sources de données")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Résultats électoraux")
        st.markdown("""
        **Présidentielle 2022 — 1er tour**
        - Source : Ministère de l'Intérieur via [data.gouv.fr](https://www.data.gouv.fr)
        - Fichier : `resultats-par-niveau-subcom-t1-france-entiere.txt`
        - Granularité : **commune** (35 245 communes métropole + DOM)
        - Format : CSV séparateur `;`, encodage latin-1
        - Contenu : 12 candidats × voix + % par commune
        - Les arrondissements de Paris, Lyon et Marseille sont
          remappés vers leur commune principale (75056, 69123, 13055)
          car les résultats sont publiés au niveau de la commune entière.
        """)

    with col2:
        st.subheader("Variables IRIS (features)")
        st.markdown("""
        **Recensement INSEE 2021 — niveau IRIS**
        - Source : projet interne (pipeline data app1)
        - Fichier : `iris_clustered.parquet` (~48 000 IRIS)
        - 27 variables numériques retenues après filtrage :
          - Démographie : population, part jeunes/seniors, étrangers, immigrés
          - CSP (CS1 à CS8) : structure socio-professionnelle
          - Emploi : taux de chômage, part d'actifs
          - Logement : HLM, propriétaires, vacance, type de bâti
          - Mobilité : voiture, transports en commun, mobilité douce
        - Variables exclues automatiquement : identifiants, coordonnées,
          colonnes avec > 30 % de valeurs manquantes
        """)

    # ── 3. Regroupements politiques ──
    st.header("3. Regroupements en blocs politiques")
    st.markdown("""
    Les 12 candidats du 1er tour ont été regroupés en **4 blocs** selon leur positionnement
    sur l'axe gauche–droite. Ce découpage est conventionnel et discutable — il vise à
    maximiser la cohérence idéologique et la robustesse statistique de chaque cible.
    """)

    blocs_data = {
        "Bloc": ["Gauche", "Centre", "Droite", "Extrême Droite"],
        "Couleur": ["🔴", "🟠", "🔵", "🟣"],
        "Candidats inclus": [
            "ARTHAUD (LO), ROUSSEL (PCF), MÉLENCHON (LFI), HIDALGO (PS), JADOT (EELV), POUTOU (NPA)",
            "MACRON (LREM), LASSALLE (Résistons)",
            "PÉCRESSE (LR), DUPONT-AIGNAN (DLF)",
            "LE PEN (RN), ZEMMOUR (Reconquête)",
        ],
        "Score moyen national (communes)": ["31.9 %", "29.1 %", "5.4 %", "33.6 %"],
    }
    st.dataframe(
        pd.DataFrame(blocs_data),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("""
    **Choix et limites :**
    - **LASSALLE** est rattaché au Centre par défaut (positionnement centriste déclaré),
      bien que son électorat soit atypique (zones rurales, Sud-Ouest). Son poids est marginal
      (~3.1 % national) et n'affecte pas significativement la cible `pct_centre`.
    - **La droite classique** (Pécresse + Dupont-Aignan, ~5.4 %) est trop faible pour être
      modélisée de façon fiable — son R² est le plus bas (0.19), ce qui signifie que les
      variables IRIS expliquent peu ce vote résiduel.
    - **Aucune pondération** n'est appliquée entre candidats d'un même bloc : le score du
      bloc = somme des voix / total exprimés.
    """)

    # ── 4. Modélisation ──
    st.header("4. Modélisation")

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Algorithme")
        st.markdown("""
        **XGBoost Regressor** (scikit-learn Pipeline)

        Pipeline :
        1. `SimpleImputer(strategy='median')` — valeurs manquantes
        2. `StandardScaler()` — normalisation
        3. `XGBRegressor` — gradient boosting

        Hyperparamètres :
        | Paramètre | Valeur |
        |---|---|
        | n_estimators | 400 |
        | learning_rate | 0.05 |
        | max_depth | 6 |
        | subsample | 0.8 |
        | colsample_bytree | 0.8 |
        | reg_lambda | 1.0 |
        | reg_alpha | 0.1 |

        *Hyperparamètres fixés manuellement — pas d'optimisation automatique (GridSearch/Optuna)
        dans cette V1.*
        """)

    with col4:
        st.subheader("Évaluation")
        st.markdown("""
        **Cross-validation 5 folds** (KFold, shuffle=True, random_state=42)

        Métriques retenues :
        - **R²** — part de variance expliquée (1 = parfait, 0 = inutile)
        - **MAE** — erreur absolue moyenne en points de %
        """)

        metrics = load_metrics()
        if metrics:
            rows = []
            for b, l in BLOC_LABELS.items():
                m = metrics.get(b, {})
                rows.append({
                    "Bloc": l,
                    "R²": round(m.get("r2", 0), 3),
                    "MAE (pts)": round(m.get("mae", 0), 2),
                    "N IRIS": f"{m.get('n_train', 0):,}",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown("""
        **Interprétation des R² :**
        - Gauche (~0.57) et Extrême Droite (~0.56) : bonne prédictibilité — ces votes
          sont fortement structurés par la démographie (ouvriers, HLM, diplômes).
        - Centre (~0.30) : électorat plus transversal, moins corrélé aux variables IRIS.
        - Droite classique (~0.19) : score trop faible et trop peu différencié spatialement.
        """)

    # ── 5. Pipeline de prédiction ──
    st.header("5. Pipeline de prédiction")
    st.markdown("""
    ```
    Données brutes           Traitement                  Sortie
    ──────────────────────────────────────────────────────────────
    Résultats électoraux  →  Score par bloc/commune
    (Ministère Intérieur)                                    ↓
                                                    Jointure commune→IRIS
    Variables IRIS        →  Sélection 27 features  →  Dataset IRIS×Élections
    (INSEE 2021)                                         (47 417 IRIS)
                                                             ↓
                                                    4 modèles XGBoost
                                                    (un par bloc)
                                                             ↓
                                                    pred_gauche
                                                    pred_centre        → normalisés
                                                    pred_droite           à 100 %
                                                    pred_extreme_droite
    ```

    **Normalisation finale** : les 4 scores prédits sont ramenés à 100 % pour
    garantir la cohérence (somme = 100 % par IRIS), via une simple division par leur somme.
    """)

    # ── 6. Limites ──
    st.header("6. Limites et précautions d'interprétation")
    st.markdown("""
    - **Biais écologique** : le modèle est entraîné sur des données *communes* projetées
      sur des IRIS. Il capture un lien statistique agrégé, pas des comportements individuels.
    - **Pas de données 2nd tour** : seul le 1er tour 2022 est modélisé.
    - **Pas de données législatives** : les scores législatifs (par circonscription)
      nécessitent un traitement séparé non encore implémenté dans cette V1.
    - **Stabilité temporelle** : le modèle est entraîné sur 2022. Les dynamiques électorales
      évoluent — les prédictions pour des élections futures doivent être interprétées
      avec prudence.
    - **Variables IRIS fixes** : les features utilisées datent du recensement 2021.
      Les IRIS récemment modifiés ou mal géocodés peuvent générer des prédictions moins fiables.
    """)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    df = load_data()

    pages = {
        "Configuration": "⚙️",
        "Prédictions": "📊",
        "Importance des variables": "🔍",
        "Exploration UMAP": "🗺️",
        "Méthodologie": "📖",
    }

    with st.sidebar:
        st.markdown("## Navigation")
        page = st.radio(
            "Page",
            list(pages.keys()),
            format_func=lambda p: f"{pages[p]} {p}",
            label_visibility="collapsed",
        )

        if df is not None:
            dept_sel, bloc_sel = sidebar(df)
        else:
            dept_sel, bloc_sel = "Tous", "gauche"

    if page == "Configuration":
        page_setup()

    elif page == "Prédictions":
        if df is None:
            st.warning("Dataset manquant. Allez dans **Configuration** pour lancer le pipeline.")
        else:
            page_predictions(df, dept_sel, bloc_sel)

    elif page == "Importance des variables":
        if df is None:
            st.warning("Dataset manquant. Allez dans **Configuration** pour lancer le pipeline.")
        else:
            page_importance(dept_sel, bloc_sel)

    elif page == "Exploration UMAP":
        if df is None:
            st.warning("Dataset manquant. Allez dans **Configuration** pour lancer le pipeline.")
        else:
            page_explorer(df, dept_sel, bloc_sel)

    elif page == "Méthodologie":
        page_methodologie()


if __name__ == "__main__":
    main()
