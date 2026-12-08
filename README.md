# VERIS — Plateforme d'Intelligence de Revenu (schéma Entreprise)

VERIS simule une entreprise, en calcule les indicateurs financiers, prévoit ses revenus
(modèles quantiles précalculés), évalue son risque, et expose le tout dans un **dashboard
interactif** avec un **assistant IA** (LangGraph + Groq) qui commente les prévisions réelles.

De la génération de données jusqu'au chat, chaque chiffre affiché provient d'un modèle
entraîné ou d'une donnée réellement observée — jamais d'un placeholder.

**238 tests** (`python -m pytest tests/ -q`).

---

## Aperçu du dashboard

Vue d'ensemble : régime économique courant, KPI du jour (revenu cumulé, commandes, VaR 95 %, ES 95 %, drawdown), prévision de revenus avec bandes quantiles (P05–P95), risque, stress test Monte Carlo, et assistant IA.

![Dashboard VERIS — vue d'ensemble](docs/screenshots/dashboard-overview.png)

Assistant IA (LangGraph + Groq) interrogeant la simulation sur les risques à 60 jours :

![Assistant IA — analyse des risques](docs/screenshots/dashboard-assistant-1.png)

![Assistant IA — priorités de gestion](docs/screenshots/dashboard-assistant-2.png)

---

## Sommaire

1. [Vue d'ensemble et architecture](#1-vue-densemble-et-architecture)
2. [Installation et prise en main (clone GitHub)](#2-installation-et-prise-en-main-clone-github)
3. [Génération de données](#3-génération-de-données-enterprise_generator)
4. [Feature engineering](#4-feature-engineering-enterprise_features)
5. [Prévision (forecasting)](#5-prévision-forecasting)
6. [Modèles, validation croisée et porte de qualité O-01](#6-modèles-validation-croisée-et-porte-de-qualité-o-01)
7. [Horizons et points de contrôle point-in-time](#7-horizons-et-points-de-contrôle-point-in-time)
8. [Risque](#8-risque-enterprise_risk)
9. [Assistant multi-agent LangGraph + Groq](#9-assistant-multi-agent-langgraph--groq)
10. [Dashboard](#10-dashboard-enterprise_ui)
11. [API REST](#11-api-rest-mainpy)
12. [Le cache de prévisions (`.veris_cache/`)](#12-le-cache-de-prévisions-veris_cache)
13. [Tests](#13-tests)
14. [Variables d'environnement](#14-variables-denvironnement)
15. [Structure du dépôt](#15-structure-du-dépôt)
16. [Limites connues, honnêtement](#16-limites-connues-honnêtement)

---

## 1. Vue d'ensemble et architecture

```
Profil entreprise (retail/saas/services/industrie)
  × Scénario (pessimiste/realiste/optimiste)
        │
        ▼
┌─────────────────────┐   ┌──────────────────────┐   ┌────────────────────────────┐
│ enterprise_generator│──▶│ enterprise_features  │──▶│ enterprise_forecasting     │
│ données synthétiques│   │ indicateurs/KPIs     │   │ prévisions quantiles + cache│
└─────────────────────┘   └──────────────────────┘   └────────────────────────────┘
                                     │                          │
                                     ▼                          ▼
                          ┌──────────────────────┐   ┌────────────────────────────┐
                          │ enterprise_risk      │   │ enterprise_ui (dashboard)  │
                          │ régime, VaR/ES, MC   │   │ + enterprise_multiagent    │
                          └──────────────────────┘   │   (assistant LangGraph/Groq)│
                                                     └────────────────────────────┘
```

**Principe de conception** : les modules `enterprise_*` orchestrent ; les mécanismes de
calcul purs vivent dans les modules *sans* préfixe (`forecasting/`, `risk/`, `synthetic/`)
et sont réutilisés tels quels, sans duplication.

| Module | Rôle |
|---|---|
| `enterprise_generator/` | Génération de données synthétiques (16 tables : entreprise → … → avoirs). |
| `enterprise_features/` | Feature engineering : indicateurs journaliers + résumés. |
| `enterprise_forecasting/` | Orchestrateur de prévision : données, moteur, précalcul, cache, résumé, backtest. |
| `forecasting/` | Briques **pures** : modèles quantiles, familles, CV, conforme, métriques, baseline. |
| `enterprise_risk/` | Orchestrateur du risque (HMM, Monte Carlo, VaR/ES, drawdown). |
| `risk/` | Briques **pures** : `regime_hmm`, `monte_carlo`, `var_es`, `drawdown`. |
| `simulation/` | Lecture jour-par-jour (`StreamSimulator`). |
| `enterprise_multiagent/` | Assistant LangGraph : état, graphe, appel Groq + repli local. |
| `enterprise_ui/` | Dashboard Dash/Plotly + préchauffage du cache + diagnostics. |
| `api/`, `main.py` | API REST FastAPI. |
| `synthetic/` | Briques pures de génération (régimes, saisonnalité, marketing). |
| `tests/` | Suite de tests (un fichier par module). |

---

## 2. Installation et prise en main (clone GitHub)

Cette section est le guide complet pour une personne qui **récupère le projet sur GitHub et
veut le lancer de zéro**. Suivez les étapes dans l'ordre.

### 2.1 Prérequis

- **Python 3.10 ou plus récent** (recommandé : 3.11).
- `pip` et `venv`.
- Une **clé API Groq** (gratuite) pour l'assistant IA : <https://console.groq.com/keys>.
  Elle est **optionnelle** : sans clé, le chat répond en mode local chiffré (aucun plantage).
- **Aucune base de données n'est nécessaire** pour le dashboard ni pour l'API de lecture.
  PostgreSQL n'est utilisé que par la couche de persistance optionnelle (voir §16).

### 2.2 Récupérer le projet et créer un environnement

```powershell
git clone <URL_DU_DEPOT> veris-enterprise
cd veris-enterprise

python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate         # macOS / Linux
```

> Windows : si l'activation est bloquée par la politique d'exécution, lancez une fois
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

### 2.3 Installer les dépendances

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` inclut : `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`,
`xgboost`, `hmmlearn`, `dash`, `plotly`, `dash-bootstrap-components`,
`langgraph`, `langchain-groq`, `langchain-core`, `fastapi`, `uvicorn`, `python-dotenv`…

Vérification rapide des dépendances clés :

```powershell
python -c "import lightgbm, xgboost, dash, langgraph, langchain_groq; print('deps ok')"
```

### 2.4 Configurer l'assistant Groq (fichier `.env`)

À la racine du projet (même dossier que `main.py`), créez votre fichier local depuis le modèle :

```powershell
Copy-Item .env.example .env
```

Ouvrez `.env` et collez votre clé dans `GROQ_API_KEY=`. L'assistant Groq est facultatif :
sans clé, le dashboard reste utilisable et le chat fonctionne en mode local. `GROQ_MODEL_NAME`
est prérempli avec le modèle par défaut du projet ; remplacez-le par un identifiant disponible
sur votre compte si nécessaire. Le diagnostic indique les modèles accessibles (§2.7).

Le fichier `.env` est ignoré par Git et ne doit jamais être commité. Seul `.env.example`,
qui ne contient aucun secret, est destiné au dépôt.

> ⚠️ **Piège classique** : si une variable d'environnement `GROQ_API_KEY` existe déjà dans
> votre terminal ou dans Windows, **elle écrase celle du `.env`**. Après un changement de clé,
> supprimez la variable d'environnement globale pour que le `.env` soit pris en compte.

### 2.5 Premier lancement du dashboard

```powershell
python -m enterprise_ui.app
```

- Le serveur démarre **immédiatement** : la page s'ouvre sur <http://127.0.0.1:8050>.
- La simulation (1500 jours par défaut) est **générée en arrière-plan** : la page affiche
  « Generating data… » puis s'active seule.
- **Au tout premier lancement, le cache de prévisions est vide.** En arrière-plan, le
  dashboard commence à *choisir* les modèles (porte de qualité) — cela prend **plusieurs
  minutes, une seule fois**. Tant que ce n'est pas fini, le graphique affiche une projection
  heuristique clairement étiquetée `HEURISTIC` (voir §12).

### 2.6 Pré-chauffer le cache de prévisions (**recommandé avant toute démonstration**)

Les fichiers de cache sont locaux et ignorés par Git (`.veris_cache/`). Les sélections
enregistrent leurs métriques de validation croisée : au chargement, elles sont revalidées
avec les seuils O-01 actuels; si la famille retenue change, ses anciens checkpoints sont
recalculés. Un préchauffage évite d'attendre au premier affichage et remplit aussi les courbes du modèle.
Le revenu mensuel de base vaut **85 000** par défaut. Dans le dashboard, cliquez sur le
crayon, saisissez un montant positif puis cliquez sur la coche : la simulation est régénérée
avec cette valeur. Chaque montant personnalisé utilise son propre cache; le cache existant
à 85 000 reste réutilisable.

**Une seule combinaison (retail / realiste, celle par défaut) :**

```powershell
python -m enterprise_ui.warmup --company retail --scenario realiste --through 1450
```

**Toutes les combinaisons (4 types d'entreprise × 3 scénarios = 12) :**

```powershell
python -m enterprise_ui.warmup --all --through 1450
```

**Préparer les prévisions pour un autre revenu de base** (exemple : 125 000) :

```powershell
# Profil retail / realiste uniquement
python -m enterprise_ui.warmup --company retail --scenario realiste --through 1450 --base-revenue 125000

# Toutes les entreprises et tous les scénarios, avec ce même revenu de base
python -m enterprise_ui.warmup --all --through 1450 --base-revenue 125000
```

Utilisez dans la commande le même montant que dans le dashboard. `--base-revenue` vaut
85 000 par défaut. Ce préchauffage complet est facultatif : sans lui, le dashboard calcule
les prévisions du profil sélectionné en arrière-plan. Les caches des autres montants ne sont
ni écrasés ni supprimés.

**Combinaison précise, une par une** (si vous préférez contrôler) :

```powershell
python -m enterprise_ui.warmup --company retail    --scenario realiste   --through 1450
python -m enterprise_ui.warmup --company retail    --scenario pessimiste --through 1450
python -m enterprise_ui.warmup --company retail    --scenario optimiste  --through 1450
python -m enterprise_ui.warmup --company saas      --scenario realiste   --through 1450
python -m enterprise_ui.warmup --company saas      --scenario pessimiste --through 1450
python -m enterprise_ui.warmup --company saas      --scenario optimiste  --through 1450
python -m enterprise_ui.warmup --company services  --scenario realiste   --through 1450
python -m enterprise_ui.warmup --company services  --scenario pessimiste --through 1450
python -m enterprise_ui.warmup --company services  --scenario optimiste  --through 1450
python -m enterprise_ui.warmup --company industrie --scenario realiste   --through 1450
python -m enterprise_ui.warmup --company industrie --scenario pessimiste --through 1450
python -m enterprise_ui.warmup --company industrie --scenario optimiste  --through 1450
```

**À propos de `--through` (important) :**

- Sans `--through`, le warmup ne fait **que le choix des modèles** (pas de points de contrôle).
  Le dashboard calculera ensuite les courbes **à la demande** (~150 jours devant le curseur) :
  c'est utilisable, mais sauter loin en avant du curseur affiche l'heuristique en attendant.
- Avec `--through 1450`, le warmup calcule les courbes **jusqu'au jour 1450** : lecture fluide
  sur toute la timeline, y compris +180 j et +270 j.
- C'est **long** (chaque point de contrôle entraîne 7 modèles). Prévoyez de le lancer sur un
  serveur ou avant une démonstration. `--all` réchauffe les 12 combinaisons d'un coup.

### 2.7 Vérifier l'installation et la connexion Groq

```powershell
# 1) Intégrité de la livraison (fichiers livrés, CSS/JS inattendus, doublons)
python -m enterprise_ui.check_install

# 2) Diagnostic Groq (fait de VRAIS appels à l'API)
python -m enterprise_ui.check_llm
```

`check_llm` affiche un verdict ligne par ligne :

- `langchain-groq installed`, `.env file`, `key in use`, `model` ;
- `minimal call` (clé + modèle + réseau) ;
- `real chat path` (le vrai prompt du dashboard, avec tout le contexte) ;
- `model list` : **la liste des modèles disponibles sur votre compte** → copiez-en un dans
  `GROQ_MODEL_NAME` si le vôtre n'est pas listé.

Verdict attendu si tout va bien : `Groq is connected: the chat will use it.`

### 2.8 Lancer l'API REST (optionnel)

```powershell
uvicorn main:app --reload
# Swagger : http://127.0.0.1:8000/docs   —   ReDoc : http://127.0.0.1:8000/redoc
```

L'API de **lecture** (`/api/v1/model-forecast/*`) lit le **même cache** que le dashboard :
lancez d'abord un warmup (§2.6) pour qu'elle réponde.

### 2.9 Checklist « je viens de cloner, tout doit marcher »

- [ ] Python 3.10+ et `.venv` activé.
- [ ] `pip install -r requirements.txt` sans erreur.
- [ ] `.env` créé avec `GROQ_API_KEY` (et éventuellement `GROQ_MODEL_NAME`).
- [ ] `python -m enterprise_ui.check_llm` → *Groq is connected*.
- [ ] `python -m enterprise_ui.warmup --company retail --scenario realiste --through 1450`
      (ou `--all` pour les 12 combinaisons).
- [ ] `python -m enterprise_ui.app` → <http://127.0.0.1:8050>, badge `MODEL · …` visible.
- [ ] (Optionnel) `uvicorn main:app` → <http://127.0.0.1:8000/docs>.

---

## 3. Génération de données (`enterprise_generator/`)

Simulation événementielle complète du schéma Entreprise :

```
Entreprise → Filiale → Client → Commande → Ligne de commande
          → Facture → Paiement (direct / différé / tranches)
          + friction : Incident de livraison, SAV, Retour, Avoir
          + marketing : Campagnes + dépense par canal (Hill + Adstock)
```

- **Quatre profils d'entreprise** : `retail`, `saas`, `services`, `industrie`
  (paramètres *structurels* : part produit/service, acquisition, churn, panier moyen,
  applicabilité des incidents de livraison).
- **Trois scénarios** : `pessimiste`, `realiste`, `optimiste`. Un scénario est un **delta
  appliqué par-dessus un profil**, jamais un remplacement : le même profil tourne dans les
  3 scénarios (voir `enterprise_generator/config.py`, `SCENARIOS`).
- **Bascule de scénario en cours d'horizon** : `generate_with_schedule(profile, schedule)`.
- **Reproductibilité stricte** : graine fixée (`seed=42`).

Points d'entrée : `generate(profile)` et `generate_with_schedule(profile, schedule)`
(`enterprise_generator/engine.py`) → objet `EnterpriseDataset` (16 tables).

Réutilise sans modification `synthetic/regimes.py` (chaîne de Markov),
`synthetic/seasonality.py` (Fourier), `synthetic/marketing.py` (Hill + Adstock).

---

## 4. Feature engineering (`enterprise_features/`)

Transforme les tables transactionnelles en **indicateurs exploitables par le modèle**.

- **Table journalière** (`FeatureSet.daily`) : familles **Revenu**, **Commandes**,
  **Paiements**, **Clients** (partiels), fusionnées par date.
- **Résumés** : catalogue (`catalogue_summary`), clients (`clients_summary`),
  **Géographie** (`geographie`, `concentration_geographique`, `divergence_momentum_filiale`).
- **Trois sources** interchangeables, même contrat de sortie :
  `FeatureInputs.from_dataset()` (en mémoire), `from_csv_dir()`, `from_postgres()`.

**Discipline anti-fuite temporelle** : toute fonction « au jour J » n'utilise que des données
de date ≤ J ; les fenêtres glissantes exigent une **fenêtre pleine** (NaN tant qu'elles ne
sont pas remplies) — pas de valeur partielle silencieuse.

---

## 5. Prévision (forecasting)

Deux niveaux :

- `forecasting/` — briques **pures** réutilisables ;
- `enterprise_forecasting/` — orchestrateur branché sur le schéma Entreprise + le cache.

### 5.1 Cible et quantiles

- **Cible** : le CA *cash-basis* d'un **seul jour** `d + h` (net des frictions). Un modèle
  « à 90 jours » ne dit rien du jour +30 : **un modèle par horizon**.
- **7 niveaux quantiles** : `0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95`
  (`forecasting/quantile_models.py`). LightGBM/XGBoost n'entraînent pas plusieurs quantiles
  conjointement : **un modèle par niveau** (approche standard, coût négligeable à cette échelle).

### 5.2 Familles de modèles comparées

Trois familles, **même protocole** de comparaison (`forecasting/model_families.py`) :

| Famille | Implémentation | Notes |
|---|---|---|
| `lightgbm` | `LGBMRegressor(objective="quantile")` | `n_estimators=200`, `max_depth=4`, `num_leaves=15`, `lr=0.05` |
| `xgboost` | `XGBRegressor(objective="reg:quantileerror")` | même profondeur (comparaison équitable) |
| `gradient_boosting` | `GradientBoostingRegressor(loss="quantile")` | construction d'arbre différente (point de comparaison non redondant) |

Toutes les familles ont `random_state=42` (reproductibilité stricte : sans cela, le passage
de la porte de qualité variait d'une exécution à l'autre sur les mêmes données).

### 5.3 Validation croisée

**Expanding window, 6 folds** (`forecasting/cross_validation.py`) — le train de chaque fold
est un préfixe strict du suivant, jamais de fuite du futur vers le passé. Résumée par
`summarize_cv_results` (MASE moyen, couverture moyenne, etc.).

### 5.4 Calibration conforme

Après l'entraînement, les intervalles sont **recalibrés** (CQR,
`forecasting/conformal.py`) : on mesure l'écart des quantiles bas/hauts sur une fenêtre de
calibration et on applique des **marges** (`margin_90_lower/upper`, `margin_80_lower/upper`).

### 5.5 Ordre des quantiles **par construction**

L'ordre `p05 ≤ p10 ≤ … ≤ p95` est garanti **mathématiquement** par une cascade en écarts
strictement positifs depuis P50 (`forecasting/monotonic_quantiles.py`), et non par une
correction a posteriori. Deux modes disponibles :
`cascade_softplus` (**défaut**) et `rearrange_chernozhukov`.

### 5.6 Point-in-time (pas de regard vers le futur)

`encours_a_recevoir_30j` est **exclu** des modèles : sa valeur au jour J dépend de factures
émises **après** J. Le retirer ne dégrade pas la qualité (MASE 0.762→0.756 / 0.759→0.764 /
0.775→0.774 à 30/60/90 j sur retail/730 j) — voir `enterprise_forecasting/precompute.py`.

---

## 6. Modèles, validation croisée et porte de qualité O-01

La **porte de qualité** décide si un modèle est *servi* ou non : un modèle qui n'apporte pas
de gain réel sur une baseline naïve ne doit **pas** être déployé (CDC Table 5.3).

**Critère** : `MASE < seuil` **ET** couverture de l'intervalle 90 % dans
`90 % ± tolérance` (`forecasting/metrics.py::coverage_within_tolerance`).

- **MASE** (Mean Absolute Scaled Error) : `< 1.0` = mieux qu'une baseline naïve ;
  le seuil de référence est `< 0.8` (vraie marge d'amélioration).

**Seuils PAR HORIZON** (`enterprise_forecasting/engine.py`, `HORIZON_GATE`) : les horizons
longs sont intrinsèquement plus difficiles (le modèle se rapproche du naïf, les bandes
conformes s'élargissent et sur-couvrent). On relâche donc le seuil par palier, en gardant
l'esprit O-01. Un horizon inconnu retombe sur le seuil de référence 30 j.

| Horizon | MASE max | Tolérance couverture (cible 90 %) | Fenêtre acceptée |
|---:|---:|---:|---:|
| +30 j | 0.80 | ±0.02 | 88–92 % |
| +60 j | 0.82 | ±0.03 | 87–93 % |
| +90 j | 0.85 | ±0.05 | 85–95 % |
| +180 j | 0.90 | ±0.08 | 82–98 % |
| +270 j | 0.92 | ±0.10 | 80–100 % |

### Comparaison mesurée des modèles par horizon

Valeurs enregistrées lors de la sélection sur **retail / realiste**, avec les données
disponibles jusqu'au jour 1200 (`selection.comparison` du cache SQLite). La couverture
indique la proportion de valeurs réelles contenues dans l'intervalle P05–P95. Le gagnant
est la meilleure famille retenue parmi les candidats qui passent la porte O-01.

| Horizon | Famille | MASE moyen | Couverture 90 % | Porte O-01 | Famille retenue |
|---:|---|---:|---:|:---:|:---:|
| +30 j | LightGBM | **0.774** | 88.64 % | Oui | **Oui** |
| +30 j | XGBoost | 0.778 | 88.20 % | Oui | |
| +30 j | Gradient Boosting | 0.779 | 88.53 % | Oui | |
| +60 j | LightGBM | 0.801 | 88.00 % | Oui | |
| +60 j | XGBoost | **0.798** | 86.89 % | Non¹ | |
| +60 j | Gradient Boosting | 0.799 | 87.11 % | Oui | **Oui** |
| +90 j | LightGBM | 0.820 | 87.47 % | Oui | |
| +90 j | XGBoost | 0.813 | 87.93 % | Oui | |
| +90 j | Gradient Boosting | **0.807** | 88.74 % | Oui | **Oui** |
| +180 j | LightGBM | 0.805 | 90.48 % | Oui | |
| +180 j | XGBoost | 0.805 | 89.97 % | Oui | |
| +180 j | Gradient Boosting | **0.801** | 91.10 % | Oui | **Oui** |
| +270 j | LightGBM | 0.854 | 90.56 % | Oui | |
| +270 j | XGBoost | 0.849 | 90.97 % | Oui | |
| +270 j | Gradient Boosting | **0.834** | 90.97 % | Oui | **Oui** |

¹ À +60 j, la couverture de XGBoost (86.89 %) reste juste sous la borne basse de 87 %.
Les chiffres sont propres à cette entreprise, ce scénario et cette fenêtre d'évaluation ;
ils ne garantissent pas les mêmes résultats pour les autres combinaisons. La porte utilise
les deux critères (MASE **et** couverture), puis la famille retenue est choisie parmi celles
qui passent.

### Synthèse par profil et scénario (12 combinaisons)

Famille retenue et métriques de sélection (MASE · couverture de l'intervalle 90 %), mesurées
au jour 1200 pour chacune des 12 combinaisons `profil × scénario`
(`python -m enterprise_ui.warmup --all`). `†` = porte O-01 **non franchie** → horizon **non
servi** (projection heuristique étiquetée affichée, §10). LGBM = LightGBM, XGB = XGBoost,
GB = Gradient Boosting.

| Profil / scénario | +30 j | +60 j | +90 j | +180 j | +270 j |
|---|---|---|---|---|---|
| retail / pessimiste | XGB 0.768 · 91.7 % | LGBM 0.769 · 91.6 % | XGB 0.779 · 90.0 % | LGBM 0.797 · 90.4 % | GB 0.781 · 88.6 % |
| retail / realiste | LGBM 0.774 · 88.6 % | GB 0.799 · 87.1 % | GB 0.807 · 88.7 % | GB 0.801 · 91.1 % | GB 0.834 · 91.0 % |
| retail / optimiste | XGB 0.798 · 88.7 % | XGB 0.799 · 89.7 % | XGB 0.810 · 89.7 % | LGBM 0.817 · 88.3 % | LGBM 0.820 · 88.2 % |
| saas / pessimiste | † XGB 0.789 · 94.8 % | † GB 0.861 · 92.0 % | LGBM 0.715 · 89.0 % | LGBM 0.897 · 89.2 % | XGB 0.738 · 93.5 % |
| saas / realiste | † GB 0.828 · 95.8 % | GB 0.806 · 90.0 % | LGBM 0.779 · 91.6 % | XGB 0.860 · 92.9 % | GB 0.850 · 93.0 % |
| saas / optimiste | † GB 0.692 · 99.0 % | † LGBM 0.878 · 91.7 % | † LGBM 0.810 · 96.7 % | XGB 0.808 · 90.5 % | XGB 0.725 · 93.4 % |
| services / pessimiste | † XGB 0.828 · 93.0 % | † GB 0.827 · 91.2 % | LGBM 0.815 · 89.8 % | XGB 0.848 · 90.5 % | LGBM 0.856 · 92.0 % |
| services / realiste | XGB 0.787 · 89.6 % | LGBM 0.780 · 88.3 % | LGBM 0.772 · 87.7 % | LGBM 0.819 · 91.6 % | GB 0.824 · 93.7 % |
| services / optimiste | LGBM 0.759 · 91.9 % | LGBM 0.750 · 92.6 % | XGB 0.777 · 94.8 % | XGB 0.755 · 90.8 % | LGBM 0.793 · 88.3 % |
| industrie / pessimiste | † XGB 0.732 · 94.8 % | † LGBM 0.763 · 96.0 % | GB 0.779 · 85.5 % | GB 0.876 · 94.6 % | XGB 0.657 · 93.5 % |
| industrie / realiste | XGB 0.727 · 90.9 % | XGB 0.806 · 92.5 % | GB 0.775 · 92.9 % | LGBM 0.811 · 93.8 % | GB 0.766 · 83.7 % |
| industrie / optimiste | † GB 0.839 · 98.0 % | † XGB 0.917 · 96.9 % | † XGB 0.867 · 85.9 % | GB 0.773 · 97.6 % | GB 0.777 · 96.1 % |

À lire : **aucune famille ne domine** (le gagnant change selon profil, scénario et horizon).
Les échecs de porte (`†`) se concentrent sur les **horizons courts** de `saas`, `services /
pessimiste` et `industrie` — là où la tolérance de couverture est la plus stricte (±2 % à
+30 j) — et sont dus soit à une **sur-couverture** des bandes conformes (ex. `saas / optimiste
+30 j` : MASE 0.692 excellent mais couverture 99 %), soit à un **MASE au-dessus du seuil**.
Le profil `retail` franchit la porte à tous les horizons et scénarios.

> **Honnêteté** : un horizon servi aux seuils relâchés a des bandes **larges** et
> **sur-couvrantes**. Le dashboard et le chat l'affichent comme `MODEL` mais indiquent
> toujours la famille et les métriques réalisées. Un horizon refusé n'est **jamais** présenté
> comme une prévision de modèle.

Si **aucune** famille ne passe la porte pour un horizon, celui-ci n'est **pas servi** : le
graphique affiche une projection heuristique étiquetée (§10).

Autres métriques calculées : CRPS (qualité de distribution), Winkler score (netteté des
intervalles), couverture 80/90/95 %.

---

## 7. Horizons et points de contrôle point-in-time

**Horizons du dashboard** : `+30, +60, +90, +180, +270` jours
(`enterprise_forecasting/precompute.py`, `DASHBOARD_HORIZONS`).

Le forecasting **ne s'entraîne pas à la volée** dans le dashboard. Un travailleur en
arrière-plan :

1. **choisit**, pour chaque horizon, la famille qui passe la porte de qualité — **une seule
   fois**, sur les 1200 premiers jours (`SELECTION_DAYS = 1200`) ;
2. calcule des **points de contrôle** (checkpoints) :

   - un point de contrôle daté `as_of` n'utilise **que** les données `≤ as_of` ;
   - il prédit, pour **chaque jour d'origine** qu'il couvre, le CA du jour `origine + horizon` ;
   - espacement : **7 jours** (28 pour GradientBoosting) ;
   - il faut `≥ 90` lignes d'entraînement (`MIN_ROWS_FOR_CHECKPOINT`), donc le premier point
     de contrôle d'un horizon `h` apparaît tard : `first_usable_row + h + 89`. D'où
     « **model starts day 211** » pour +30 j ;
   - le calcul reste ~150 jours devant le curseur de lecture.
3. range tout dans `.veris_cache/*.sqlite` (relu instantanément au redémarrage).

Conséquence : une courbe du modèle n'est **complète** que quand la fenêtre des `h` prochains
jours est entièrement couverte par des checkpoints. Sinon le dashboard indique le nombre de
jours couverts et affiche l'heuristique le temps que le travailleur rattrape.

---

## 8. Risque (`enterprise_risk/`)

Même logique que `risk/engine.py`, sans persistance. Réutilise **sans modification**
`risk/regime_hmm.py`, `risk/monte_carlo.py`, `risk/var_es.py`, `risk/drawdown.py`.

- **Détection de régime** : HMM à **4 états** — `croissance`, `stable`, `stress`,
  `recuperation` — avec probabilité a posteriori par état.
- **Monte Carlo** : **10 000 chemins** avec changement de régime.
- **VaR / ES** : VaR 95 %, VaR 99 %, Expected Shortfall 95 % à **30 jours**.
- **Drawdown** : maximum historique + durée.
- **4 scénarios prospectifs** (`base`, `optimiste`, `stress`, `choc`) à **90 jours**
  (percentiles p10/p50/p90).
- **Score de risque normalisé** (`normalize_revenue_risk`) : logistique du déficit de CA par
  rapport à une **baseline récente** (pas un pic historique), pour qu'un CA rétabli ne reste
  pas « risqué » à vie.

Spécificités : la source de CA est **la même** que le forecasting
(`enterprise_forecasting.data.load_total_ca_series`), donc risque et prévision regardent la
même vérité de terrain. Historique minimum : **60 jours**.

---

## 9. Assistant multi-agent LangGraph + Groq

`enterprise_multiagent/` : un graphe **LangGraph** (`StateGraph`) qui orchestre l'analyse
financière et le chat.

### 9.1 Architecture du graphe

Cinq nœuds (agents) reliés par des arêtes, avec **un seul routage conditionnel** (le
`forecast` ne s'exécute que si le risque est élevé). Fichier : `enterprise_multiagent/graph.py`
(`build_veris_graph`).

```text
                         ┌─────────┐
                         │  START  │
                         └────┬────┘
                              ▼
                    ┌────────────────────┐
                    │  monitor_node  #1  │   Monitor
                    │ tick → daily_data  │
                    └─────────┬──────────┘
                              ▼
                    ┌────────────────────┐
                    │    risk_node  #2   │   Risk
                    │ HMM/MC/VaR → score │
                    └─────────┬──────────┘
                              │
                     risk_score ≥ 0.60 ?
                         ┌────┴─────┐
                      oui│          │non
                         ▼          │
               ┌────────────────┐   │  (court-circuit :
               │ forecast_node  │   │   forecast ignoré)
               │      #3        │   │
               └───────┬────────┘   │
                       └──────┬─────┘
                              ▼
                    ┌────────────────────┐
                    │ orchestrator_node  │   Orchestrator
                    │        #4          │
                    └─────────┬──────────┘
                              ▼
                    ┌────────────────────┐
                    │    chat_node #5    │   Chat
                    └─────────┬──────────┘
                              ▼
                         ┌─────────┐
                         │   END   │
                         └─────────┘
```

**Arêtes** : `START → monitor_node → risk_node → (forecast_node si risque élevé) →
orchestrator_node → chat_node → END`.

**Les agents (nœuds) :**

| Nœud (agent) | Rôle | Entrées (état) | Sorties (état) |
|---|---|---|---|
| `monitor_node` (#1) — **Monitor** | Extrait le tick `StreamSimulator` (lignes insérées par table), normalise la date et le volume du jour, et lève une alerte si **aucune** transaction n'est insérée (`anomalie possible`). | `simulator_tick_result` / `daily_data` | `current_date`, `daily_data`, `alerts` |
| `risk_node` (#2) — **Risk** | Exécute le calcul de risque puis demande au LLM un résumé exécutif (repli chiffré si pas de LLM). Alerte si `risk_score ≥ 0.60` ou probabilité de régime *stress* ≥ 0.75. | `daily_data.ca_history` ou `risk_metrics` déjà fourni | `risk_metrics`, `risk_summary`, `alerts` |
| `forecast_node` (#3) — **Forecast** | *Conditionnel* (voir routage). Calcule une projection heuristique 30/60/90 j (tendance naïve) **ou** s'appuie sur `model_forecast` fourni par l'UI/API. Émet une alerte si le **modèle entraîné** à +30 j annonce une baisse ≥ 10 %. | `risk_metrics`, `daily_data`, `model_forecast` | `forecast_metrics`, `alerts` |
| `orchestrator_node` (#4) — **Orchestrator** | Agrège données du jour, synthèse risques, prévisions de modèle, forecast et alertes en **un rapport exécutif** (LLM, repli texte). | `daily_data`, `risk_summary`, `model_forecast`, `forecast_metrics`, `alerts` | `final_report` |
| `chat_node` (#5) — **Chat** | Q&R conversationnelle : injecte le rapport, le résumé risques, les prévisions de modèle et les alertes dans le *system prompt* de `ChatGroq`, puis répond. | `messages`, `user_question`, contexte ci-dessus | `chat_response`, `messages`, `chat_source`, `chat_error` |

**Routage conditionnel** (`_should_run_forecast`) : après `risk_node`, si
`risk_score ≥ MultiAgentConfig.risk_forecast_threshold` (défaut **0.60**) → `forecast_node`,
sinon `orchestrator_node` directement (le forecast est **courcircuité**, pas exécuté).

**État partagé** (`VerisAgentState`, `TypedDict` *total=False* → tous les champs optionnels) :
`messages`, `current_date`, `daily_data`, `risk_metrics`, `forecast_metrics`,
`model_forecast`, `alerts`, `final_report`, `risk_summary`, `user_question`, `chat_response`,
`chat_source`, `chat_error`. Le graphe peut donc être invoqué **partiellement** (ex. seulement
`chat_node` avec `messages` + un état minimal).

**Exécution linéaire de repli** (`VerisMultiAgentGraph._invoke_fallback`) : si `langgraph`
n'est **pas** installé, le même flux est rejoué **séquentiellement** en Python
(`monitor → risk → forecast? → orchestrator`), sans le moteur de graphe — le comportement
reste identique, ce qui garantit les tests CI et un fonctionnement minimal.

### 9.2 Configuration et comportement

- **Configuration** (`enterprise_multiagent/config.py`) :
  - `GROQ_API_KEY` (via `.env`, supporté par `python-dotenv`) ;
  - `GROQ_MODEL_NAME` (modèle principal) ; constante de repli `allam-2-7b` ;
  - `temperature=0.1`, `max_tokens=1024`, seuil d'alerte risque `0.60`.
- **Repli garanti** : sans clé (ou sans le paquet `langchain-groq`), chaque nœud tombe sur un
  **résumé textuel chiffré** — le graphe s'exécute quand même (essentiel pour les tests CI
  hors-ligne). La raison exacte de l'indisponibilité est rendue par `llm_unavailable_reason`.
- **Contexte du chat** : à chaque question, le chat reçoit un bloc « prévisions du modèle »
  (famille, horizon, jour de ré-entraînement, moyenne des médianes sur les `h` prochains
  jours, métriques **réalisées**, et surtout les horizons **non servis** avec leur raison).
  Consigne : citer le modèle et ses métriques, **ne jamais** présenter une projection comme
  une prévision de modèle, rappeler que la valeur d'un jour futur a été prédite plusieurs jours
  plus tôt et que les données sont **simulées**.
- **Alertes** : une alerte `FORECAST (modèle …)` est émise quand le modèle +30 j annonce une
  baisse d'au moins 10 %.
- **Diagnostic** : `python -m enterprise_ui.check_llm` (voir §2.7).

---

## 10. Dashboard (`enterprise_ui/`)

```powershell
python -m enterprise_ui.app        # http://127.0.0.1:8050
```

- **Démarrage non bloquant** : le serveur démarre tout de suite ; la simulation est générée
  en arrière-plan (`Generating data…` puis activation automatique).
- **Panneaux** : KPI financiers (régime, CA cumulé/journalier, VaR 95 %, ES, drawdown),
  **Revenue Forecast**, Risk Intelligence, Monte Carlo Stress Testing, **VERIS Intelligence**
  (alertes), et **VERIS AI Analyst** (chat).
- **Badge de prévision** :
  - `MODEL · <famille>` (vert) = prévision d'un **modèle entraîné**, une valeur par jour ;
  - `HEURISTIC · …` (gris/orange) = **projection saisonnière de repli** — historique réel +
    pointillé vert + motif hebdomadaire ; **ce n'est pas un modèle ML**. La raison est affichée
    (`selecting models n/5`, `model starts day 211`, `no model passes the gate`, ou couverture
    partielle `x/h d`).

![Dashboard au jour 133 : projection heuristique, aucun modèle encore servi](docs/screenshots/dashboard-heuristic.png)

- **Vues** : *Daily* (par défaut ; validée par la porte de qualité) et *Cumulative*
  (lissée par construction ; bande basée sur une hypothèse de bruit non validée).
- **Barre du haut** : `Company type`, `Scenario`, revenu mensuel de base (85 000 par défaut,
  modifiable avec le crayon), et **`Jump to…`** (saut direct au jour voulu).
- **Contrôle de lecture** autoritaire côté serveur (Play/Pause/Restart) : un tick en cours ne
  peut pas réécrire « en lecture » après un clic sur Pause.
- **Aucune dépendance à un CDN** : Bootstrap, icônes et police Inter sont dans `assets/`.
- Le tampon de bas de page indique la version UI et le fichier de cache utilisé.

---

## 11. API REST (`main.py`)

```powershell
uvicorn main:app --reload
```

**Deux familles d'endpoints :**

**(a) Pipeline « lourd »** — réexécute les étapes à chaque appel (HTTP sans état ; prévision =
plusieurs minutes) :

| Endpoint | Rôle |
|---|---|
| `POST /api/v1/generate` | Génération des données synthétiques. |
| `POST /api/v1/features` | Calcul des indicateurs. |
| `POST /api/v1/forecast` | Entraînement + évaluation (CV + porte) + prévision quantile. |
| `POST /api/v1/risk` | Régime, Monte Carlo, VaR/ES, drawdown, scénarios. |
| `POST /api/v1/pipeline/run-all` | Les 4 briques en séquence (réutilise chaque étape). |

**(b) Prévisions en cache — LECTURE SEULE (rapide, ≈ millisecondes)** :

| Endpoint | Rôle |
|---|---|
| `GET /api/v1/model-forecast/status` | Horizons servis/refusés, famille choisie, nb de checkpoints. |
| `GET /api/v1/model-forecast/curve?horizon=30&day=300` | CA réel + prédiction de chaque jour + métriques réalisées. |
| `GET /api/v1/model-forecast/summary?day=300` | Le résumé lu par le chat. |
| `POST /api/v1/model-forecast/precompute` | Lance le choix des modèles en arrière-plan (idempotent). |

Paramètres communs : `company`, `scenario`, `days` (défaut `retail`, `realiste`, `1500`) et
`base_revenue` (défaut `85000`, revenu mensuel de base; sélectionne le cache correspondant).
`day` est **0-based** (ou fournir `date=AAAA-MM-JJ`). Les champs d'affichage (`as_of_day`,
`retrained_day`) sont **1-based**, comme « Day N » dans le dashboard. Un horizon non servi
renvoie `available: false` avec la raison (**jamais une fausse courbe**) ; cache absent → 404
avec la commande à lancer ; cache d'une ancienne version → 409.

Métadonnées : `/`, `/health`, `/docs` (Swagger), `/redoc`.
L'API ne génère jamais de données et n'entraîne jamais de modèle dans une requête de lecture.

---

## 12. Le cache de prévisions (`.veris_cache/`)

### 12.1 Fonctionnement

- **Fichier** : `.veris_cache/forecasts_{company}_{scenario}_{days}d_seed42_sel1200_v2.sqlite`
  pour le revenu par défaut de 85 000; un revenu différent ajoute `_base{montant}` au nom.
- **Contenu** : la **sélection** des familles par horizon (porte de qualité) et les
  **points de contrôle** point-in-time.
- **Partagé** par le dashboard, le chat et l'API : **mêmes chiffres partout**.
- Les caches sont **locaux et ignorés par Git** (`.veris_cache/`). Un clone frais démarre
  donc **sans cache**; le suffixe de version distingue les caches générés avec des logiques
  différentes.

### 12.2 Réchauffer le cache

```powershell
python -m enterprise_ui.warmup --company retail --scenario realiste --through 1450   # une combinaison
python -m enterprise_ui.warmup --all --through 1450                                 # les 12 combinaisons
python -m enterprise_ui.warmup --all --through 1450 --base-revenue 125000           # autre revenu mensuel
```

`--days` permet de changer la longueur (défaut `1500`). `--through D` calcule les checkpoints
jusqu'au jour `D` ; sans lui, seul le choix des modèles est fait. `--base-revenue` (défaut
`85000`) doit correspondre à la valeur du dashboard. L'API accepte le paramètre de requête
`base_revenue` sur les endpoints de prévisions en cache et `/precompute`.

Codes de sortie du warmup, par horizon : `SERVED` (famille choisie + MASE + couverture) ou
`GATE_FAILED_NOT_SERVED` ; puis le nombre de checkpoints stockés.

### 12.3 Recalculer / invalider

- **Tout recalculer** (choix des modèles compris) : supprimer le dossier `.veris_cache/`,
  puis relancer le warmup.
- **Évolution des seuils O-01** : les métriques CV conservées sont revalidées automatiquement
  avec les seuils actuels. Si la famille passe à une autre famille, ses checkpoints sont
  invalidés puis recalculés. Si un ancien cache n'a pas les métriques de comparaison, la
  sélection est relancée.
- **Changement de logique de prévision** : incrémenter `CACHE_VERSION`
  (`enterprise_ui/state.py`) invalide proprement l'ancien cache (nouveau nom de fichier).

Les caches `v1` issus de l'ancienne clé d'identité des simulateurs ne sont pas réutilisés :
la version `v2` repart sur les profils et les scénarios correctement isolés. Les fichiers
`v1` restent présents sur disque et peuvent être supprimés après vérification du nouveau cache.

---

## 13. Tests

```powershell
python -m pytest tests/ -q                 # tout (238 tests)
python -m pytest tests/test_enterprise_forecasting.py -q
python -m pytest tests/test_ui_controls.py tests/test_ui_bridge.py -q
```

Un fichier par module. La suite tourne **hors-ligne** (le chat retombe sur le résumé local
sans clé Groq). Les tests de **persistance PostgreSQL** (`tests/test_enterprise_persist*.py`)
nécessitent une base joignable et créent/nettoyent leur propre base de test.

---

## 14. Variables d'environnement

| Variable | Défaut | Effet |
|---|---|---|
| `VERIS_SIM_DAYS` | `1500` | Longueur de la simulation (jours). |
| `VERIS_PLAY_MS` | `700` | Millisecondes par jour simulé en lecture (200 ≈ 3,5× plus rapide). |
| `VERIS_CHECKPOINT_EVERY` | auto (`7` ; `28` pour GradientBoosting) | Écart en jours entre deux points de contrôle. |
| `VERIS_CACHE_DIR` | `.veris_cache/` | Dossier du cache disque. |
| `GROQ_API_KEY` | — | Chat LLM. **Sans clé**, le chat répond en mode local (résumé chiffré). |
| `GROQ_MODEL_NAME` | (valeur interne) | Modèle Groq à utiliser ; doit exister sur votre compte. |

PowerShell : `$env:VERIS_SIM_DAYS=730; python -m enterprise_ui.app`.

---

## 15. Structure du dépôt

```
enterprise_generator/    Génération de données synthétiques
enterprise_features/     Feature engineering
enterprise_forecasting/  Orchestrateur de prévision + cache + précalcul
forecasting/             Briques pures (modèles, familles, CV, conforme, métriques)
enterprise_risk/         Orchestrateur du risque
risk/                    Briques pures (HMM, Monte Carlo, VaR/ES, drawdown)
simulation/              Lecture jour-par-jour (StreamSimulator)
enterprise_multiagent/   Assistant LangGraph + Groq
enterprise_ui/           Dashboard Dash + warmup + diagnostics (app.py, warmup.py, check_*.py)
api/, main.py            API REST FastAPI
synthetic/               Briques pures de génération (régimes, saisonnalité, marketing)
alembic/                 Migrations Postgres (persistance optionnelle)
tests/                   Suite de tests
.veris_cache/            Cache de prévisions (non versionné, créé au warmup)
```

> Le point d'entrée du dashboard est le **paquet** `enterprise_ui`
> (`python -m enterprise_ui.app`). 

---

## 16. Limites connues, honnêtement

- **Heuristique de repli** : quand aucun modèle n'est servi (ou pas encore de checkpoints),
  le graphique affiche une projection saisonnière (tendance + motif hebdomadaire estimé sur
  les encaissements observés). Elle est **clairement étiquetée** `HEURISTIC` — ce n'est pas un
  modèle ML.
- **Tolérance de couverture croissante** : la porte de couverture est plus souple aux horizons
  longs (±2 % à +30 j jusqu'à ±10 % à +270 j). Depuis l'élargissement de la fenêtre de sélection
  à 1200 jours, les couvertures réalisées restent proches de la cible de 90 % ; resserrer
  `HORIZON_GATE` (`enterprise_forecasting/engine.py`) pour des bandes plus étroites.
- **Sélection figée** : le choix de la famille utilise les 1200 premiers jours et n'est pas
  ré-évalué une fois en cache. Les checkpoints antérieurs reposent donc sur une famille
  choisie avec un peu de recul (le choix, pas les paramètres).
- **Un seul segment client** (`particulier`) dans le générateur.
- **Persistance** : les modules `enterprise_*` n'écrivent rien en base (le dashboard et l'API
  tournent sans PostgreSQL). La couche de persistance/alembic est **optionnelle**.
- **Vue *Cumulative*** : sa bande suppose un bruit quotidien indépendant et une erreur de
  niveau persistante — **hypothèse non validée**.
