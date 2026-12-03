# Benchmark de Fonctions d'Activation pour PINNs — Paroi Semi-Infinie Couplée Thermo-Hydrique (EN 15026)

Ce sous-projet implémente un benchmark complet et reproductible de **Physics-Informed Neural Networks (PINNs)** couplés pour la résolution des transferts simultanés de **chaleur et d'humidité** dans un mur semi-infini en béton, conformément au cas de validation de la norme **EN 15026** (*Hygrothermal performance of building components and building elements*).

Le framework évalue **36 combinaisons** de fonctions d'activation (6 activations pour le réseau thermique × 6 activations pour le réseau hydrique) avec équilibrage dynamique des pertes (**ReLoBRaLo**) et fonctions d'activation adaptatives (**LAAF**).

---

## Modèle Physique & Formulation Mathématique (EN 15026)

Le domaine étudié est une paroi en béton de longueur $L = 20.0\text{ m}$ (modélisant un milieu semi-infini sur la durée d'observation) simulée sur $t_{\max} = 365\text{ jours}$ ($1\text{ an}$).

### Equations Couplées (Formulation Mixte)
Le système résout simultanément les équations de conservation de l'énergie et de la masse (liquide + vapeur) sous forme adimensionnée :

1. **Transfert thermique** (flux conductif + chaleur latente de changement de phase) :
   $$C_{p,\text{eff}}(w)\frac{\partial T}{\partial t} = \frac{\partial}{\partial x}\left(k_{\text{eff}}(w)\frac{\partial T}{\partial x}\right) + L_v \frac{\partial}{\partial x}\left(\delta_p(w)\frac{\partial (\varphi p_{\text{sat}}(T))}{\partial x}\right)$$

2. **Transfert d'humidité** (diffusion capillaire liquide + diffusion de vapeur) :
   $$\frac{\partial w}{\partial t} = \frac{\partial}{\partial x}\left(D_w(w)\frac{\partial w}{\partial x}\right) + \frac{\partial}{\partial x}\left(\delta_p(w)\frac{\partial (\varphi p_{\text{sat}}(T))}{\partial x}\right)$$

### Propriétés du Béton & Conditions aux Limites
* **Matériau** : Béton ($ho_s = 2145.88\text{ kg/m}^3$, $C_{p,s} = 850\text{ J/(kg}\cdot\text{K)}$), courbes de sorption $w(\varphi)$, diffusivité liquide $D_w(w)$ et perméabilité à la vapeur $\delta_p(w)$ issues de la norme **EN 15026**.
* **Condition initiale ($t = 0$)** : $T_0 = 20^\circ\text{C}$ ($293.15\text{ K}$), $\varphi_0 = 50\%$ ($w_0 = 42.9\text{ kg/m}^3$).
* **Condition limite extérieure ($x = 0$)** : $T_e = 30^\circ\text{C}$ ($303.15\text{ K}$), $\varphi_e = 95\%$ ($w_e = 129.016\text{ kg/m}^3$), imposée par *hard constraint* sur le réseau hydrique.
* **Condition limite intérieure ($x = L$)** : $T_i = 20^\circ\text{C}$, $\varphi_i = 50\%$.

---

## Architecture & Méthodologie

* **Double réseau de neurones (PINNs couplés)** :
  * `net_heat` : `[2, 64, 64, 64, 64, 3]` prédisant $(T^*, q_{\text{cond}}, q_{\text{vap}})$.
  * `net_mass` : `[2, 64, 64, 64, 64, 3]` prédisant $(\varphi, J_{\text{liq}}, J_{\text{vap}})$ avec contrainte dure en $x = 0$.
* **Grille des 36 combinaisons d'activations** :
  * Produit cartésien `activations_heat × activations_mass` parmi : `tanh`, `swish`, `gelu`, `sin`, `LAAF-10 tanh`, `LAAF-10 swish` (avec `("tanh", "tanh")` évalué en premier comme référence).
* **Équilibrage dynamique des pertes** : Callback **ReLoBRaLo** (Bischof & Kraus, 2025) ajustant les poids des 6 pertes thermiques et 5 pertes hydriques.
* **Optimisation hybride & Filtre médian (Top-6)** :
  1. **Phase 1 (Adam)** : 20 cycles de 1000 itérations ($lr = 10^{-4}$, soit $20\,000$ itérations).
  2. **Filtre médian** : Après Adam, seules les combinaisons dont l'erreur $L^2$ moyenne $\frac{1}{2}(L^2_T + L^2_w)$ est inférieure ou égale à la médiane du Top-6 poursuivent vers L-BFGS.
  3. **Phase 2 (L-BFGS)** : Raffinement quasi-Newton avec poids ReLoBRaLo figés.
* **Isolation mémoire & Reprise automatique** : Chaque paire `(act_heat, act_mass)` tourne dans un sous-processus dédié (`run_one_combo.py`), libérant la RAM/VRAM (CPU, CUDA ou Apple MPS) entre chaque test.

---

## Utilisation

> **Note :** Assure-toi que les 3 scripts Python sont bien renommés `benchmark_master.py`, `run_one_combo.py` et `pinn_common.py` dans ce dossier.

### 1. Lancer le benchmark complet (avec sauvegarde Excel et génération des PDF)
```bash
python benchmark_master.py --save --plot
```

### 2. Options disponibles en ligne de commande

| Commande | Description |
| :--- | :--- |
| `python benchmark_master.py` | Exécute les 36 combinaisons (20 cycles × 1000 itérations Adam + L-BFGS) sans export Excel/PDF. |
| `python benchmark_master.py --iters 200` | Test rapide avec 200 itérations Adam par cycle. |
| `python benchmark_master.py --no_filter` | Désactive le filtre médian Top-6 (toutes les combinaisons vont jusqu'à L-BFGS). |
| `python benchmark_master.py --save --plot` | Sauvegarde les données dans `results_data/*.xlsx` et génère les figures dans `plots/*.pdf`. |
| `python benchmark_master.py --plot_saved` | Régénère les graphiques PDF depuis les fichiers Excel existants sans réentraîner. |
| `python benchmark_master.py --fresh` | Efface l'état précédent (`top6_state.json`, résultats) et repart de zéro. |

### 3. Tester une seule combinaison manuellement
```bash
python run_one_combo.py --act_h tanh --act_m swish --no_filter --save --plot
```

---

## Structure des Fichiers & Résultats Générés

* `benchmark_master.py` : Orchestrateur des 36 combinaisons, gestion de la reprise (`top6_state.json`) et classement Top 5.
* `run_one_combo.py` : Entraînement couplé `(net_heat, net_mass)` pour une paire d'activations, évaluation EN 15026 et export.
* `pinn_common.py` : Lois matériaux EN 15026, nombres adimensionnels, callback ReLoBRaLo, validation $L^2$ aux temps $t \in \{7, 30, 365\}\text{ jours}$ et fonctions de tracé PDF.

### Sorties générées
* `benchmark_summary.csv` & `benchmark_results_all.json` : Classement complet des 36 paires (`l2_T`, `l2_w`, `l2_mean`, temps d'exécution, statut).
* `results_data/Resultats_PINN_Heat-<act_h>_Mass-<act_m>_N1001.xlsx` : Profils spatiaux de température $T(x)$ sur $[0, 6\text{ m}]$ et teneur en eau $w(x)$ sur $[0, 0.1\text{ m}]$ à 7, 30 et 365 jours.
* `results_data/valeurs_losses_coupled_Heat-<act_h>_Mass-<act_m>.xlsx` : Historique des pertes (onglets `Heat` et `Mass`).
* `plots/` : 3 figures vectorielles (`.pdf`) par combinaison :
  1. `comparaison_EN15026_pinn_*.pdf` : Profils $T(x)$ et $w(x)$ comparés aux points de référence et barres d'incertitude EN 15026.
  2. `erreur_L2_spatiale_hybride_*.pdf` : Erreurs relatives spatiales $L^2_T$ et $L^2_w$ (%) et moyenne spatiale.
  3. `total_loss_coupled_*.pdf` : Évolution comparée des pertes totales (`Heat` vs `Mass`) avec marqueur de transition `Adam -> L-BFGS`.
