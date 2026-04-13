# 🗳️ IRIS Predict : Modélisation Électorale Infra-communale

Cette application utilise l'apprentissage automatique (**Machine Learning**) pour estimer les scores électoraux par bloc politique à l'échelle des **zones IRIS** (la maille géographique la plus fine de l'INSEE, environ 2 000 habitants).

🔗 **Lien de l'application :** [http://37.59.98.254/prediction-iris/](http://37.59.98.254/prediction-iris/)

---

## 📌 Concept du projet

Les résultats électoraux officiels ne sont pas publiés au niveau IRIS (ils s'arrêtent à la commune ou au bureau de vote). Ce projet propose une méthode pour "descendre" l'analyse à l'échelle du quartier en apprenant le lien statistique entre le **profil socio-démographique** d'une zone et son **comportement de vote**.

L'application permet ainsi de visualiser les forces politiques locales là où l'information officielle est habituellement agrégée.

---

## 🛠️ Méthodologie & Données

### 1. Sources des données
* **Résultats Électoraux :** 1er tour de l'élection présidentielle 2022 (Ministère de l'Intérieur).
* **Variables Socio-démographiques :** Recensement INSEE 2021 au niveau IRIS.
    * *27 indicateurs retenus :* CSP (cadres, ouvriers, etc.), type de logement (HLM, propriétaires), diplômes, âge, et modes de transport.

### 2. Algorithme & Pipeline
Le moteur de prédiction repose sur une architecture **XGBoost Regressor** intégrée dans un pipeline Scikit-Learn :
* **Prétraitement :** Imputation des valeurs manquantes et normalisation des données.
* **Modélisation :** Quatre modèles distincts (un par bloc politique : Gauche, Centre, Droite, Extrême Droite).
* **Post-traitement :** Normalisation à 100 % des scores prédits pour garantir la cohérence statistique par zone.

### 3. Regroupements Politiques
Les candidats ont été regroupés en 4 blocs pour assurer une meilleure robustesse statistique et une lisibilité accrue des tendances géographiques.

---

## 🔍 Évaluation du modèle

La performance de l'application est évaluée via une **validation croisée (5-fold)**. Pour chaque bloc, l'application affiche en temps réel :
* **Le $R^2$ :** Indique la capacité du modèle à expliquer le vote par la sociologie.
* **La MAE (Mean Absolute Error) :** Mesure l'erreur moyenne de prédiction en points de pourcentage.

---

## ⚠️ Limites et Précautions

* **Biais écologique :** Le modèle capture des tendances de quartier et non des comportements individuels.
* **Stabilité :** Basé sur le paysage politique de 2022.
* **Données INSEE :** La fiabilité dépend de la mise à jour du recensement sur chaque zone.

---

## 🚀 Installation locale

```bash
# Cloner le projet
git clone [https://github.com/votre-nom/votre-depot.git](https://github.com/votre-nom/votre-depot.git)

# Installer les bibliothèques
pip install -r requirements.txt

# Lancer l'interface
streamlit run app.py
