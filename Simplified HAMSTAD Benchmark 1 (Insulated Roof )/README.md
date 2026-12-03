# Benchmark de Fonctions d'Activation pour PINNs — Mur Bicouche Couplé Thermo-Hydrique

Ce projet implémente un benchmark complet, modulaire et reproductible de **Physics-Informed Neural Networks (PINNs)** couplés (`net_heat` et `net_mass`) pour la résolution des transferts simultanés de **chaleur et d'humidité** dans un **mur bicouche** (Matériau A + Matériau B, épaisseur totale $L_{\text{tot}} = 0.15\text{ m}$ : $A_L = 0.10\text{ m}$ et $B_L = 0.05\text{ m}$) avec **curriculum temporel** sur $t_{\max} = 365\text{ jours}$.

Le framework évalue **36 combinaisons** de fonctions d'activation (6 activations pour le réseau thermique × 6 activations pour le réseau hydrique) avec équilibrage dynamique des pertes (**ReLoBRaLo**), raffinement adaptatif de points d'ancrage (**RAR**) et filtrage médian par phase.

---

## Modèle Physique, Formulation & Données de Référence

Le domaine spatial adimensionnel $x^* \in [0, 1]$ correspond à une paroi bicouche de longueur totale $L_{\text{tot}} = A_L + B_L = 0.15\text{ m}$ (interface à $x_{\text{int}} = A_L / L_{\text{tot}}$), simulée sur un horizon temporel normalisé $t^* \in [0, 1]$ représentant $365\text{ jours}$ ($t_{\text{max}}$ de base fixé à $30\text{ jours}$ dans les nombres adimensionnels, puis mis à l'échelle sur $365\text{ jours}$).

### Architecture Couplée & Zones
* **Réseaux Heaviside par zone (`MultiOutputHeavisideNet`)** : un sous-réseau par matériau (`net_A` et `net_B`, architecture `[2, 64, 64, 64, 64, 3]`) combiné selon la position relative à l'interface $x_{\text{int}}$ :
  * `net_heat` : prédit $(T^*, q_{\text{cond}}, q_{\text{vap}})$.
  * `net_mass` : prédit $(\varphi, J_{\text{liq}}, J_{\text{vap}})$ avec pénalisation hors bornes et conditions de continuité (pression de vapeur $P_v$, flux) et de flux total à l'interface et aux frontières.
* **Propriétés & conditions** :
  * **Matériau A** : $\rho_0 c_0 = 1.824 \times 10^6$, $A_L = 0.1\text{ m}$, $A_h = 25$, courbe de sorption $w(\varphi)$, conductivité thermique effective, diffusivité liquide $D_w(w)$ et perméabilité à la vapeur $\delta_p(w)$.
  * **Matériau B** : $\rho_0 c_0 = 0.0739 \times 10^6$, $B_L = 0.05\text{ m}$, $B_\beta = 2 \times 10^{-8}$, $B_h = 7$, diffusivité liquide nulle ($B_{D_w} = 0$).
  * **Conditions aux limites & initiales** : $T_e = 30^\circ\text{C}$ ($303.15\text{ K}$), $T_i = 20^\circ\text{C}$ ($293.15\text{ K}$), $\varphi_i = 0.5$.

### Fichiers de Référence (`MonUniv_Profil_*.txt`)
L'évaluation des erreurs $L^2$ et l'export des profils s'appuient sur **3 fichiers texte** placés à la racine du projet (`BASE_DIR`) :

| Fichier de référence | Échéance physique | Temps adimensionnel $t^*$ | Usage |
| :--- | :--- | :--- | :--- |
| `MonUniv_Profil_1mois.txt` | $30\text{ jours}$ | $30 / 365$ | Évaluation Phase 1, métriques $L^2$, Excel (`30_days`) & plots |
| `MonUniv_Profil_6mois.txt` | $180\text{ jours}$ | $180 / 365$ | Évaluation Phase 2, métriques $L^2$, Excel (`180_days`) & plots |
| `MonUniv_Profil_1an.txt` | $365\text{ jours}$ | $1.0$ | Évaluation Phase 3 / finale, métriques $L^2$, Excel (`365_days`) & plots |

> **Format attendu :** Chaque fichier `MonUniv_Profil_Xmois.txt` / `MonUniv_Profil_1an.txt` est lu via `np.loadtxt(..., comments="#")` et contient au moins 3 colonnes : `x` (`[m]`), `T` (`[°C]`) et `phi` (`[-]`). Si l'un des 3 fichiers est absent lors d'un entraînement, `load_reference_data(strict=True)` lève une `FileNotFoundError`.

---

## Méthodologie d'Entraînement

* **Grille des 36 combinaisons d'activations** :
  * Produit cartésien `activations_heat × activations_mass` parmi : `tanh`, `swish`, `gelu`, `sin`, `LAAF-10 tanh`, `LAAF-10 swish` (avec `("tanh", "tanh")` testé en premier).
* **Équilibrage dynamique des pertes** : Callback **ReLoBRaLo** (`alpha=0.999`, `temperature=0.1`, `rho=0.9999`) réinitialisé à chaque changement de phase du curriculum.
* **Curriculum temporel en 3 phases (Adam) + raffinement L-BFGS** :
  1. **Phase 1 (`[0 -> 30j]`)** : entraînement alterné de `nh` et `nm` sous Adam (`lr_h = 1e-4`, `lr_m = 2e-4`) par blocs (`1000` itérations par défaut, `20000` itérations par phase par défaut) avec ajout adaptatif d'ancres (`data_m.add_anchors`) toutes les `4000` itérations.
  2. **Phase 2 (`[0 -> 180j]`)** : extension de l'horizon actif à $180\text{ jours}$.
  3. **Phase 3 (`[0 -> 365j]`)** : extension de l'horizon actif à $365\text{ jours}$.
  4. **Phase finale (`L-BFGS`)** : raffinement sur le domaine complet `[0, 365j]` avec les poids ReLoBRaLo finaux et restauration automatique des poids de fin d'Adam en cas de divergence (`NaN`/`Inf`).
* **Filtre médian (Top-6 par phase)** : À l'issue de chaque phase Adam, le score `l2_mean` (moyenne des erreurs relatives moyennes sur $T$ et $\varphi$ évaluées face aux profils de référence) est comparé à `1.25 × médiane` du Top-6 de la phase (sauf si `--no_filter` est activé).
* **Isolation mémoire & reprise automatique** : `benchmark_master.py` n'importe pas PyTorch et lance chaque paire dans un sous-processus dédié (`run_one_combo.py`), libérant la mémoire (MPS, CUDA ou CPU) à chaque fin de combinaison et reprenant automatiquement via `benchmark_results_all.json` et `top6_state.json`.

---

## Installation & Prérequis

Installez les dépendances Python nécessaires via :

```bash
pip install -r requirements.txt
```

---

## Utilisation

### 1. Lancer le benchmark complet (avec sauvegarde Excel et génération des PDF)
```bash
python benchmark_master.py --save --plot
```

### 2. Options disponibles en ligne de commande (`benchmark_master.py`)

| Commande | Description |
| :--- | :--- |
| `python benchmark_master.py` | Lance le benchmark complet (`20000` itérations Adam par phase + L-BFGS) sans export Excel/PDF. |
| `python benchmark_master.py --iters 200` | Test rapide avec `200` itérations Adam par phase. |
| `python benchmark_master.py --max_combos 3` | Limite l'exécution aux `N` premières combinaisons. |
| `python benchmark_master.py --no_filter` | Désactive le filtre médian Top-6 (toutes les combinaisons vont jusqu'à L-BFGS). |
| `python benchmark_master.py --save --plot` | Sauvegarde les classeurs Excel dans `results_data/` et génère les figures PDF dans `plots/`. |
| `python benchmark_master.py --plot_saved` | Régénère les graphiques PDF depuis `results_data/` sans ré-entraîner. |
| `python benchmark_master.py --fresh` | Supprime l'état précédent (`top6_state.json`, `benchmark_results_all.json`, `last_run_result.json`, `benchmark_summary.csv`) et le dossier `results_data/`. |

### 3. Tester une seule combinaison manuellement
```bash
python run_one_combo.py --act_h tanh --act_m tanh --idx 1 --total 1 --no_filter --save --plot
```

---

## Structure des Fichiers & Résultats Générés

* `benchmark_master.py` : Orchestrateur des 36 combinaisons, reprise sur interruption, écriture de `benchmark_results_all.json` / `benchmark_summary.csv` et affichage du Top 5.
* `run_one_combo.py` : Entraînement couplé `(nh, nm)` sur les 3 phases du curriculum + L-BFGS, filtrage médian, évaluation sur les profils de référence et exports.
* `pinn_common.py` : Propriétés des matériaux A et B, normalisation, `MultiOutputHeavisideNet`, `ReLoBRaLoCallback`, chargement et évaluation $L^2$ sur `MonUniv_Profil_1mois.txt`, `MonUniv_Profil_6mois.txt` et `MonUniv_Profil_1an.txt`, exports Excel et tracés PDF (backend `Agg`).
* `MonUniv_Profil_1mois.txt`, `MonUniv_Profil_6mois.txt`, `MonUniv_Profil_1an.txt` : Données de référence à 30, 180 et 365 jours.
* `requirements.txt` : Liste des bibliothèques Python requises.

### Sorties générées
* `benchmark_summary.csv` & `benchmark_results_all.json` : Résultats et métriques (`act_heat`, `act_mass`, `mean_curve_T`, `mean_curve_phi`, `l2_mean`, `l2_mean_adam`, `l2_T`, `l2_phi`, `total_loss`, `time_s`, `completed`, `phase_reached`, `status`, chemins Excel).
* `top6_state.json` & `last_run_result.json` : État du filtre médian par phase et résultat du dernier sous-processus exécuté.
* `results_data/Resultats_PINN_Heat-<act_h>_Mass-<act_m>.xlsx` : Profils spatiaux `x [m]`, `T_Ref [°C]`, `T_PINN [°C]`, `phi_Ref [-]` et `phi_PINN [-]` répartis sur les onglets `30_days`, `180_days` et `365_days`.
* `results_data/valeurs_losses_coupled_Heat-<act_h>_Mass-<act_m>.xlsx` : Historique des pertes (`Step`, `Loss_1`..`Loss_k`, `Total_Loss`, `Total_Loss_All`) dans les onglets `Heat` et `Mass`.
* `plots/` : Figures vectorielles (`.pdf`) générées lorsque `--plot` (ou `--plot_saved`) est utilisé :
  1. `comparaison_pinn_<30|180|365>_days_Heat-<act_h>_Mass-<act_m>.pdf` : Comparaison côte à côte de $T(x)$ et $\varphi(x)$ entre PINN et référence à chaque échéance (avec repère vertical à $x = 0.1\text{ m}$).
  2. `total_loss_curriculum_Heat-<act_h>_Mass-<act_m>.pdf` : Évolution des pertes totales (`Moisture` et `Heat`) sur les 3 phases du curriculum (`[0–30 d]`, `[0–180 d]`, `[0–365 d]`) et la phase `L-BFGS`.
  3. `erreur_L2_spatiale_PINN_Heat-<act_h>_Mass-<act_m>.pdf` : Courbes d'erreur relative spatiale (`%`) pour $T$ et $\varphi$ aux 3 échéances ainsi que la moyenne `l2 mean`.