# Benchmark de Fonctions d'Activation pour PINNs — Diffusion d'Humidité 1D (Cas 2)

Ce dépôt implémente un benchmark complet et reproductible de **Physics-Informed Neural Networks (PINNs)** appliqués à la résolution de l'équation de diffusion d'humidité 1D transitoire à travers une paroi. 

Le framework compare plusieurs fonctions d'activation standards et adaptatives (**ReLoBRaLo**, **LAAF**), tout en validant les prédictions face à une **solution analytique exacte** (série de Fourier) et un **solveur par Éléments Finis (FEM P1)**.

---

## Modèle Physique & Formulation Mathématique

Le transfert d'humidité unidimensionnel dans un mur d'épaisseur $L = 0.2\text{ m}$ sur une durée de $t_{\max} = 1000\text{ h}$ est régi par la seconde loi de Fick :

$$\frac{\partial w}{\partial t} = D_m \frac{\partial^2 w}{\partial x^2}, \quad x \in [0, L], \quad t \in [0, t_{\max}]$$

### Paramètres & Conditions aux Limites
* **Diffusivité massique ($D_m$)** : $6 \times 10^{-10}\text{ m}^2/\text{s}$
* **Condition initiale ($t = 0$)** : $w(x, 0) = w_0 = 84.769\text{ kg/m}^3$
* **Condition limite gauche ($x = 0$)** : $w(0, t) = w_e = 19.536\text{ kg/m}^3$
* **Condition limite droite ($x = L$)** : $w(L, t) = w_i = 30.506\text{ kg/m}^3$

Les variables d'entrée $(x, t)$ et de sortie $w$ sont adimensionnées sur $[0, 1]$ avant l'entraînement du réseau.

---

## Architecture & Méthodologie

* **Réseau de neurones (FNN)** : 4 couches cachées de 64 neurones chacune (`[2, 64, 64, 64, 64, 1]`), initialisation *Glorot uniform*.
* **Fonctions d'activation testées** :
  * `tanh`
  * `swish`
  * `gelu`
  * `sin`
  * `LAAF-10 tanh` *(Locally Adaptive Activation Functions)*
  * `LAAF-10 swish`
* **Équilibrage dynamique des pertes** : Implémentation du callback **ReLoBRaLo** (*Relative Loss Balancing with Random Lookback*) ajustant dynamiquement les poids entre la perte EDP, la condition initiale et les conditions aux limites.
* **Stratégie d'optimisation hybride** :
  1. **Phase 1 (Adam)** : 10 cycles de 1000 itérations ($lr = 10^{-3}$).
  2. **Filtre médian** : Élimination automatique des activations dont l'erreur $L^2$ relative dépasse $1.25 \times \text{médiane(Top-3)}$ à l'issue d'Adam.
  3. **Phase 2 (L-BFGS)** : Raffinement quasi-Newton avec les poids ReLoBRaLo figés.
* **Gestion mémoire & Reprise automatique** : Chaque activation est exécutée dans un sous-processus isolé (`run_one_combo.py`), garantissant la libération totale de la RAM/VRAM (CPU, CUDA ou Apple MPS) et permettant de reprendre un benchmark interrompu (`Ctrl+C`).

---

## Installation

1. **Cloner le dépôt** :
   ```bash
   git clone https://github.com/<ton-utilisateur>/pinn-1d-moisture-diffusion.git
   cd pinn-1d-moisture-diffusion
   ```

2. **Créer un environnement virtuel et installer les dépendances** :
   ```bash
   python -m venv venv
   source venv/bin/activate  # Sous Windows : venv\Scripts\activate
   pip install -r requirements.txt
   ```

---

## Utilisation

### 1. Lancer le benchmark complet (avec sauvegarde Excel et génération des graphiques PDF)
```bash
python benchmark_master.py --save --plot
```

### 2. Options disponibles en ligne de commande

| Commande | Description |
| :--- | :--- |
| `python benchmark_master.py` | Exécute le benchmark complet (10 cycles × 1000 itérations Adam + L-BFGS) sans export Excel/PDF. |
| `python benchmark_master.py --iters 200` | Test rapide avec 200 itérations Adam par cycle. |
| `python benchmark_master.py --no_filter` | Désactive le filtre médian (toutes les activations vont jusqu'à L-BFGS). |
| `python benchmark_master.py --save --plot` | Sauvegarde les données dans `results_data/*.xlsx` et génère les figures dans `plots/*.pdf`. |
| `python benchmark_master.py --plot_saved` | Régénère uniquement les graphiques PDF à partir des fichiers Excel existants (sans réentraîner). |
| `python benchmark_master.py --fresh` | Efface l'état précédent (`top3_state.json`, résultats) et repart de zéro. |

### 3. Tester une seule fonction d'activation manuellement
```bash
python run_one_combo.py --act gelu --no_filter --save --plot
```

---

## Structure des Fichiers & Résultats Générés

* `benchmark_master.py` : Orchestrateur principal (gestion des sous-processus, reprise sur interruption, classement final).
* `run_one_combo.py` : Entraînement d'un modèle PINN pour une activation donnée, validation et export.
* `pinn_common.py` : Définition de l'EDP, callback ReLoBRaLo, solution analytique, solveur FEM P1, métriques $L^2$ et fonctions de tracé Matplotlib.

### Sorties générées
* `benchmark_summary.csv` & `benchmark_results_all.json` : Tableau comparatif global (erreurs $L^2$ vs Analytique et FEM, temps de calcul, statut).
* `results_data/Resultats_PINN_<act>_N1001.xlsx` : Profils spatiaux $w(x)$ à $t \in \{100, 300, 700, 1000\}\text{ h}$ (Analytique, FEM, PINN, erreur spatiale).
* `results_data/historique_losses_<act>.xlsx` : Historique complet des pertes (PDE, IC, BC gauche/droite, Total) au fil des itérations.
* `plots/` : 3 figures vectorielles haute résolution (`.pdf`) par activation (comparaison des profils, erreur spatiale $L^2$, convergence des pertes).
