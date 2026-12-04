"""
pinn_common.py
==============
Code commun importé par run_one_combo.py (jamais par benchmark_master.py) :
constantes physiques, propriétés du béton (EN 15026), normalisation, domaine,
nombres adimensionnels, conditions aux limites, callback ReLoBRaLo, évaluation L2,
filtre médian, exports Excel (.xlsx) et les 3 fonctions exactes de tracé PDF.

Aucun plt.show() ici : matplotlib est forcé en backend "Agg" (pas de fenêtre).
"""
import os
os.environ["DDE_BACKEND"] = "pytorch"

import copy
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend non interactif : aucun sous-processus ne reste bloqué
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import torch
import torch.nn.functional as F
import deepxde as dde

BASE_DIR = Path(__file__).resolve().parent

# ==============================================================================
# 1. Device, seed et style global Matplotlib
# ==============================================================================
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
torch.set_default_device(DEVICE)

SEED = 42


def seed_everything(seed: int = SEED) -> None:
    """Fixe toutes les sources d'aléatoire pertinentes."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


seed_everything(SEED)

plt.rcParams.update({
    "figure.figsize": (10, 7),
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "font.weight": "bold",
    "font.size": 20,
    "axes.labelweight": "bold",
    "axes.linewidth": 4.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 3.0,
    "ytick.major.width": 3.0,
    "xtick.top": True,
    "ytick.right": True,
    "axes.grid": False,
})

LBL_SIZE = 28
TICK_SIZE = 22
TITLE_SIZE = 30

# ==============================================================================
# 2. Constantes et paramètres physiques (Semi-Infinite Wall - EN 15026)
# ==============================================================================
T_ref = 293.15      # Température intérieure (20°C)
phi_i = 0.5         # Humidité relative intérieure (50%)
T_e = 303.15        # Température extérieure (30°C)
phi_e = 0.95        # Humidité relative extérieure (95%)

# Propriétés du béton
rho_s = 2145.88     # Densité du matériau sec (kg/m3)
Cp_s = 850.0        # Capacité thermique massique (J/kg/K)
Cp_w = 4182.0       # [J/(kg·K)]
L = 20.0            # Longueur du domaine semi-infini [m]

# Temps de simulation (1 an)
t_max = 365 * 24 * 3600

# Constantes physiques
Lv = 2.5e6          # Chaleur latente de vaporisation
R_H2O = 462.0       # Constante des gaz pour vapeur d'eau
rho_w = 1000.0      # Densité de l'eau
R_wv = 462.0        # [J/(kg·K)]
M_w = 1.0

# Échelles de normalisation
x_scale = L
t_scale = t_max
T_min, T_max = T_ref, T_e
phi_min, phi_max = phi_i, phi_e


# ==============================================================================
# 3. Propriétés physiques du matériau (EN 15026)
# ==============================================================================
def get_w_torch(phi):
    """Fonction de stockage d'humidité w (kg/m3)."""
    if not torch.is_tensor(phi):
        phi = torch.tensor(phi, dtype=torch.float32)
    phi = torch.clamp(phi, 1e-6, 1.0)
    RH2O = torch.as_tensor(R_H2O, dtype=phi.dtype, device=phi.device)
    Tref = torch.as_tensor(T_ref, dtype=phi.dtype, device=phi.device)
    rho = torch.as_tensor(rho_w, dtype=phi.dtype, device=phi.device)
    term = -8e-8 * RH2O * Tref * rho * torch.log(phi)
    w = 146.0 / (1.0 + term ** 1.6) ** 0.375
    return w


def thermal_conductivity_k_torch(w):
    """Conductivité thermique effective (W/(m*K))."""
    return 1.5 + (15.8 / 1000.0) * w


def K_torch(w):
    w_s = w - 73.0
    K = (-39.2619 + 0.0704 * w_s - 1.742e-4 * w_s ** 2 - 2.7953e-6 * w_s ** 3
         - 1.1566e-7 * w_s ** 4 + 2.5969e-9 * w_s ** 5)
    return torch.exp(K)


def ds_dw(x):
    A = 0.125e8
    B = 146.0
    P = 1.0 / 0.375
    U = 0.625
    return A * U * (-P * (B ** P) * x ** (-P - 1.0)) * ((B / x) ** P - 1.0) ** (U - 1.0)


def Dw_torch(w):
    """Diffusivité liquide Dw (m2/s) calculée selon la norme EN 15026 : Dw = -K * ds/dw."""
    return -K_torch(w) * ds_dw(w)


def delta_p_torch(w):
    Mw = torch.as_tensor(M_w, dtype=w.dtype, device=w.device)
    RH2O = torch.as_tensor(R_H2O, dtype=w.dtype, device=w.device)
    Tref = torch.as_tensor(T_ref, dtype=w.dtype, device=w.device)
    c1 = torch.as_tensor(26.1e-6 / 200.0, dtype=w.dtype, device=w.device)
    term = 1.0 - w / 146.0
    return (Mw / (RH2O * Tref)) * c1 * (term / (0.503 * term ** 2 + 0.497))


def p_sat(T):
    p0 = torch.as_tensor(610.7, dtype=T.dtype, device=T.device)
    t_freeze = torch.as_tensor(273.15, dtype=T.dtype, device=T.device)
    t_offset = torch.as_tensor(35.85, dtype=T.dtype, device=T.device)
    exponent = 7.5 * (T - t_freeze) / (T - t_offset)
    return p0 * torch.pow(10.0, exponent)


def Cp_eff_torch(w: torch.Tensor) -> torch.Tensor:
    return rho_s * Cp_s + w * Cp_w


# ==============================================================================
# 4. Normalisation, domaine, nombres adimensionnels et conditions aux limites
# ==============================================================================
T_0, T_f = 20.0 + 273.15, 30.0 + 273.15
phi_0, phi_f = 0.5, 0.95

T_min, T_max = min(T_0, T_f), max(T_0, T_f)
phi_min, phi_max = min(phi_0, phi_f), max(phi_0, phi_f)

w_0, w_f = get_w_torch(phi_0), get_w_torch(phi_f)
w_min, w_max = min(w_0, w_f), max(w_0, w_f)

p_sat_0, p_sat_f = p_sat(torch.tensor(T_0)), p_sat(torch.tensor(T_f))
p_sat_min, p_sat_max = min(p_sat_0, p_sat_f), max(p_sat_0, p_sat_f)

delta_T = T_max - T_min
delta_w = w_max - w_min
w_ref = 146.0
delta_Psat = p_sat_max - p_sat_min
delta_phi = phi_e - phi_i
pv_min, pv_max = p_sat_min * phi_min, p_sat_max * phi_max


def denorm_T(T_star):
    return T_star * delta_T + T_min


def denorm_phi(phi_star):
    return phi_star * delta_phi + phi_i


k_ref = 1.5
Cp_ref = rho_s * Cp_s
Dw_ref = 1e-8
dp_ref = 2e-10
psat_ref = 611.2 * np.exp(17.67 * (T_ref - 273.15) / (T_ref - 29.65))

# Nombres adimensionnels
Fo_heat = k_ref * t_max / (Cp_ref * L ** 2)
Fo_mass_liq = Dw_ref * t_max / (L ** 2)
Fo_mass_vap = dp_ref * psat_ref * t_max / (w_ref * L ** 2)
Pi_latent = Lv * dp_ref * psat_ref * t_max / (Cp_ref * delta_T * L ** 2)

# Domaine spatio-temporel normalisé
geom = dde.geometry.Interval(0, 1)
timedomain = dde.geometry.TimeDomain(0, 1)
geomtime = dde.geometry.GeometryXTime(geom, timedomain)


def boundary_left(x, on_boundary):
    return on_boundary and np.isclose(x[0], 0.0)


def boundary_right(x, on_boundary):
    return on_boundary and np.isclose(x[0], 1.0)


# Conditions Thermique (component=0 : T*)
ic_T = dde.icbc.IC(
    geomtime, lambda x: 0.0,
    lambda _, on_initial: on_initial, component=0
)
bc_T_left = dde.icbc.DirichletBC(
    geomtime, lambda x: np.ones((len(x), 1)),
    boundary_left, component=0
)
bc_T_right = dde.icbc.DirichletBC(
    geomtime, lambda x: np.zeros((len(x), 1)),
    boundary_right, component=0
)

# Conditions Masse (component=0 : phi*)
ic_phi = dde.icbc.IC(
    geomtime, lambda x: 0.5,
    lambda _, on_initial: on_initial, component=0
)
bc_phi_left = dde.icbc.DirichletBC(
    geomtime, lambda x: 0.95, boundary_left, component=0
)
bc_phi_right = dde.icbc.DirichletBC(
    geomtime, lambda x: 0.5, boundary_right, component=0
)


# ==============================================================================
# 5. Callback ReLoBRaLo (Bischof & Kraus 2025)
# ==============================================================================
class ReLoBRaLoCallback(dde.callbacks.Callback):
    """
    Implémentation fidèle à l'Équation (11) de Bischof & Kraus (2025) sans somme cible :
    - lambda_bal(t, t') = m * softmax( L_i(t) / (T * L_i(t')) )
    - lambda_hist(t)    = rho_bern * lambda(t-1) + (1 - rho_bern) * lambda_bal(t, 0)
    - lambda(t)         = alpha * lambda_hist(t) + (1 - alpha) * lambda_bal(t, t-1)
    """

    def __init__(self, num_losses, alpha=0.95, temperature=0.1, rho=0.999, display_every=1000):
        super().__init__()
        self.num_losses = num_losses
        self.alpha = alpha
        self.temperature = temperature
        self.expected_saudade = rho
        self.display_every = display_every
        self.epochs = 0
        self.L0 = None
        self.L_prev = None
        self.lambdas = np.ones(num_losses, dtype=np.float64)

    def _lambda_bal(self, L_curr, L_ref):
        logits = L_curr / (self.temperature * (L_ref + 1e-12))
        logits = logits - np.max(logits)
        exp_logits = np.exp(logits)
        return self.num_losses * (exp_logits / np.sum(exp_logits))

    def on_train_begin(self):
        self.model.loss_weights = self.lambdas.tolist()

    def on_epoch_end(self):
        self.epochs += 1
        weighted_losses = np.array(self.model.train_state.loss_train, dtype=np.float64)
        current_weights = np.array(self.model.loss_weights, dtype=np.float64)
        raw_losses = weighted_losses / np.maximum(current_weights, 1e-12) + 1e-8

        if np.any(np.isnan(raw_losses)) or np.any(np.isinf(raw_losses)):
            return

        if self.L0 is None:
            self.L0 = raw_losses.copy()
            self.L_prev = raw_losses.copy()
            return

        lambda_bal_prev = self._lambda_bal(raw_losses, self.L_prev)
        lambda_bal_0 = self._lambda_bal(raw_losses, self.L0)

        rho_bern = 1.0 if np.random.rand() < self.expected_saudade else 0.0

        lambda_hist = rho_bern * self.lambdas + (1.0 - rho_bern) * lambda_bal_0
        self.lambdas = self.alpha * lambda_hist + (1.0 - self.alpha) * lambda_bal_prev

        self.L_prev = raw_losses.copy()
        self.model.loss_weights = self.lambdas.tolist()

        if self.display_every > 0 and self.epochs % self.display_every == 0:
            print(f"   [ReLoBRaLo] Poids : {np.round(self.lambdas, 2)}")


def raw_loss(model) -> float:
    lt = np.asarray(model.train_state.loss_train, dtype=float)
    lw = np.asarray(model.loss_weights, dtype=float)
    return float(np.sum(lt / np.maximum(lw, 1e-12)))


def finite_or_inf(v: float) -> float:
    v = float(v)
    return v if np.isfinite(v) else float("inf")


# ==============================================================================
# 6. Évaluation L2 (EN 15026) & Filtre médian (Top-6)
# ==============================================================================
def compute_l2_relative_error(pred_coords, pred_values, ref_coords, ref_values):
    """
    Calcule la L2 relative error (en %) après interpolation sur (x, t) (2D)
    ou sur x seul (1D si t est constant sur une coupe temporelle).
    """
    pred_x, pred_t = pred_coords
    ref_x, ref_t = ref_coords

    pred_x = np.asarray(pred_x, dtype=float)
    pred_t = np.asarray(pred_t, dtype=float)
    pred_values = np.asarray(pred_values, dtype=float)
    ref_x = np.asarray(ref_x, dtype=float)
    ref_t = np.asarray(ref_t, dtype=float)
    ref_values = np.asarray(ref_values, dtype=float)

    # Cas 1D : temps constant sur une même coupe (évite QhullError sur points colinéaires)
    if np.ptp(pred_t) == 0.0 and np.ptp(ref_t) == 0.0:
        order = np.argsort(pred_x)
        pred_interp = np.interp(ref_x, pred_x[order], pred_values[order])
    else:
        pts_pred = np.column_stack((pred_x, pred_t))
        pts_ref = np.column_stack((ref_x, ref_t))
        pred_interp = griddata(pts_pred, pred_values, pts_ref, method="linear")
        if np.any(np.isnan(pred_interp)):
            pred_nearest = griddata(pts_pred, pred_values, pts_ref, method="nearest")
            pred_interp = np.where(np.isnan(pred_interp), pred_nearest, pred_interp)

    mask = ~np.isnan(pred_interp)
    if not np.any(mask):
        return float("inf")

    num = np.sqrt(np.sum((ref_values[mask] - pred_interp[mask]) ** 2))
    denom = np.sqrt(np.sum(ref_values[mask] ** 2))
    l2 = num / denom if denom > 0 else float("inf")
    return finite_or_inf(l2 * 100.0)

def evaluate_l2_models(model_heat, model_mass, t_days=[7, 30, 365]):
    """
    Évalue les erreurs L2 relatives (en %) pour T et w par rapport aux tables EN 15026
    (même grille de 10 000 points sur [0, 20m] que dans le notebook).
    """
    coords_h = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1]
    coords_t = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

    val_data = {
        7: {
            "t_max": [30.0, 26.64, 23.84, 21.91, 20.82, 20.30, 20.09, 20.01, 20.00],
            "w_ref": [129.0160, 52.4, 43.4, 42.9, 42.9, 42.9, 42.9, 42.9, 42.9],
        },
        30: {
            "t_max": [30.0, 28.35, 26.75, 25.29, 24.01, 22.93, 22.07, 20.92, 20.35],
            "w_ref": [129.0160, 83.1, 53.3, 45.7, 43.6, 43.0, 42.9, 42.9, 42.9],
        },
        365: {
            "t_max": [30.0, 29.54, 29.06, 28.58, 28.11, 27.64, 27.19, 26.30, 25.47],
            "w_ref": [129.0160, 119.7, 106.6, 90.8, 75.7, 64.9, 57.8, 50.0, 46.3],
        },
    }

    L_plot = 20.0
    SECONDS_PER_DAY = 86400

    x_phys = np.linspace(0, L_plot, 10000).reshape(-1, 1)
    x_star = x_phys / L

    pred_x_list, pred_t_list = [], []
    pred_T_list, pred_w_list = [], []
    ref_x_T, ref_t_T, ref_val_T = [], [], []
    ref_x_w, ref_t_w, ref_val_w = [], [], []

    default_dtype = torch.get_default_dtype()

    for day in t_days:
        t_seconds = day * SECONDS_PER_DAY
        t_star = t_seconds / t_max
        X_input = np.hstack((x_star, np.full_like(x_star, t_star)))

        pred_heat = model_heat.predict(X_input)
        T_phys = (pred_heat[:, 0:1] * delta_T + T_min - 273.15).ravel()

        pred_mass = model_mass.predict(X_input)
        phi_phys = pred_mass[:, 0:1]
        with torch.no_grad():
            w_phys = get_w_torch(torch.tensor(phi_phys, dtype=default_dtype)).cpu().numpy().ravel()

        if not (np.all(np.isfinite(T_phys)) and np.all(np.isfinite(w_phys))):
            return float("inf"), float("inf")

        pred_x_list.append(x_phys.ravel())
        pred_t_list.append(np.full(x_phys.shape[0], float(day)))
        pred_T_list.append(T_phys)
        pred_w_list.append(w_phys)

        if day in val_data:
            ref_x_T.extend(coords_t)
            ref_t_T.extend([float(day)] * len(coords_t))
            ref_val_T.extend(val_data[day]["t_max"])

            ref_x_w.extend(coords_h)
            ref_t_w.extend([float(day)] * len(coords_h))
            ref_val_w.extend(val_data[day]["w_ref"])

    pred_coords = (np.concatenate(pred_x_list), np.concatenate(pred_t_list))

    l2_T = compute_l2_relative_error(
        pred_coords=pred_coords,
        pred_values=np.concatenate(pred_T_list),
        ref_coords=(np.array(ref_x_T), np.array(ref_t_T)),
        ref_values=np.array(ref_val_T),
    )
    l2_w = compute_l2_relative_error(
        pred_coords=pred_coords,
        pred_values=np.concatenate(pred_w_list),
        ref_coords=(np.array(ref_x_w), np.array(ref_t_w)),
        ref_values=np.array(ref_val_w),
    )
    return l2_T, l2_w


TOP_K = 6


def check_median_filter(top_per_stage: dict, stage_key: str, score: float,
                        act_h: str, act_m: str, use_filter: bool = True):
    """
    Décide si la combinaison poursuit vers L-BFGS après Adam.

    - Tant que le top-6 n'est pas plein : la combinaison passe.
    - Ensuite : elle passe seulement si son score (L2 moyen en %) <= médiane du top-6.
    - Si elle passe, elle remplace la pire valeur du top-6.
    """
    top = top_per_stage.setdefault(stage_key, [])
    scores = sorted(e["l2_mean"] for e in top)
    median = float(np.median(scores)) if len(scores) >= TOP_K else None

    keep_going = True
    if not np.isfinite(score):
        keep_going = False
    elif use_filter and median is not None and score > median:
        keep_going = False

    if np.isfinite(score) and keep_going:
        top.append({"act_heat": act_h, "act_mass": act_m, "l2_mean": float(score)})
        top.sort(key=lambda e: e["l2_mean"])
        del top[TOP_K:]
    return keep_going, median


# ==============================================================================
# 7. Sauvegarde des 2 fichiers Excel (.xlsx)
# ==============================================================================
def export_pinn_1001pts_excel(
    model_heat,
    model_mass,
    act_h,
    act_m,
    t_days=[7, 30, 365],
    L_plot_T=6.0,
    L_plot_w=0.10,
    N_pts=1001,
    out_dir=None,
):
    """
    Évalue les réseaux Heat (sur [0, 6m]) et Mass (sur [0, 0.1m]) avec 1001 points
    pour 7d, 30d et 365d, et sauvegarde l'onglet général + synthèses + coupes.
    """
    SECONDS_PER_DAY = 86400
    default_dtype = torch.get_default_dtype()

    x_phys_T = np.linspace(0.0, L_plot_T, N_pts).reshape(-1, 1)
    x_star_T = x_phys_T / L

    x_phys_w = np.linspace(0.0, L_plot_w, N_pts).reshape(-1, 1)
    x_star_w = x_phys_w / L

    target_dir = Path(out_dir) if out_dir is not None else BASE_DIR
    os.makedirs(target_dir, exist_ok=True)
    act_h_slug = act_h.replace(" ", "_")
    act_m_slug = act_m.replace(" ", "_")
    filename = target_dir / f"Resultats_PINN_Heat-{act_h_slug}_Mass-{act_m_slug}_N{N_pts}.xlsx"

    liste_df_coupes = []
    dict_synthese = {
        "x_Heat [m]": x_phys_T.ravel(),
        "x_Mass [m]": x_phys_w.ravel(),
    }

    for day in t_days:
        t_star = (day * SECONDS_PER_DAY) / t_max

        # 1. Température sur [0, 6m]
        X_in_T = np.hstack((x_star_T, np.full_like(x_star_T, t_star)))
        pred_heat = model_heat.predict(X_in_T)
        T_phys = (pred_heat[:, 0:1] * delta_T + T_min - 273.15).ravel()

        # 2. Humidité -> Teneur en eau w sur [0, 0.1m]
        X_in_w = np.hstack((x_star_w, np.full_like(x_star_w, t_star)))
        pred_mass = model_mass.predict(X_in_w)
        phi_phys = pred_mass[:, 0:1]
        with torch.no_grad():
            w_phys = (
                get_w_torch(torch.tensor(phi_phys, dtype=default_dtype))
                .cpu()
                .numpy()
                .ravel()
            )

        df_coupe = pd.DataFrame(
            {
                "Temps [jours]": np.full(N_pts, day),
                "Temps [h]": np.full(N_pts, day * 24.0),
                "x_Heat [m]": x_phys_T.ravel(),
                "T_PINN [°C]": T_phys,
                "x_Mass [m]": x_phys_w.ravel(),
                "phi_PINN [-]": phi_phys.ravel(),
                "w_PINN [kg/m3]": w_phys,
            }
        )
        liste_df_coupes.append((day, df_coupe))

        dict_synthese[f"T_{day}d [°C]"] = T_phys
        dict_synthese[f"w_{day}d [kg/m3]"] = w_phys

    with pd.ExcelWriter(str(filename), engine="openpyxl") as writer:
        # 1. Onglet Général (3003 lignes empilées)
        df_general = pd.concat([df for _, df in liste_df_coupes], ignore_index=True)
        df_general.to_excel(writer, sheet_name="General_Toutes_Coupes", index=False)

        # 2. Onglet Synthèse Côte à Côte
        pd.DataFrame(dict_synthese).to_excel(
            writer, sheet_name="Synthese_Cote_A_Cote", index=False
        )

        # 3. Onglets individuels (7d, 30d, 365d)
        for day, df_coupe in liste_df_coupes:
            df_coupe.to_excel(writer, sheet_name=f"Coupe_{day}d", index=False)

    print(f"  [Excel] Sauvegarde 1001 points terminée -> '{filename}'")
    return str(filename)


def export_losses_coupled_excel(model_heat, model_mass, act_name="", out_dir=None):
    """
    Sauvegarde les composantes de Loss filtrées (en ignorant PDE 1 et PDE 2, indices 0 et 1)
    dans un fichier Excel (2 feuilles : Heat et Mass) :
    `valeurs_losses_coupled_<act_name>.xlsx`.
    """
    models = [
        (model_heat, "Heat"),
        (model_mass, "Mass"),
    ]
    loss_labels = [
        "PDE (Domain)",      # Ancien PDE 3 (indice 2)
        "IC (t = 0)",        # Indice 3
        "BC Left (x = 0)",   # Indice 4
        "BC Right (x = L)",  # Indice 5
    ]

    target_dir = Path(out_dir) if out_dir is not None else BASE_DIR
    os.makedirs(target_dir, exist_ok=True)
    suffix = f"_{act_name.replace(' ', '_')}" if act_name else ""
    excel_filename = target_dir / f"valeurs_losses_coupled{suffix}.xlsx"

    with pd.ExcelWriter(str(excel_filename), engine="openpyxl") as writer:
        for model, sheet_name in models:
            losshistory = model.losshistory
            steps = np.array(losshistory.steps, dtype=int)

            # Filtrage : on exclut les colonnes 0 (PDE 1) et 1 (PDE 2) en prenant [:, 2:]
            loss_train_filtered = np.array(losshistory.loss_train)[:, 2:]
            total_loss = np.sum(loss_train_filtered, axis=1)

            loss_cols = [
                loss_labels[i] if i < len(loss_labels) else f"Loss_{i+3}"
                for i in range(loss_train_filtered.shape[1])
            ]

            df = pd.DataFrame(loss_train_filtered, columns=loss_cols)
            df.insert(0, "Step", steps)
            df["Total_Loss"] = total_loss

            df.to_excel(writer, sheet_name=sheet_name, index=False)

    print(f"  [Excel] Sauvegarde losses terminée -> '{excel_filename}'")
    return str(excel_filename)


# ==============================================================================
# 8. Les 3 fonctions exactes de tracé PDF depuis les fichiers Excel sauvegardés
# ==============================================================================
def plot_results_from_excel(
    excel_file="Resultats_PINN_Heat-tanh_Mass-tanh_N1001.xlsx",
    sheet_name="General_Toutes_Coupes",
    COORDS_T=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]),
    COORDS_H=np.array([0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]),
    title_prefix="",
    t_days=[7, 30, 365],
    act_name="",
    show_plot=False,
    out_dir=None,
):
    """
    Graphique 1 : Trace la Température et la Teneur en eau à partir du fichier Excel,
    affiche le tableau de métriques (MSE & L2) dans la console,
    sauvegarde en PDF et retourne (l2_T, l2_w).
    """
    LBL_SIZE = 28
    TICK_SIZE = 22
    TITLE_SIZE = 30

    # Données de référence EN 15026 complètes (valeurs + incertitudes)
    VAL_DATA_EN15026 = {
        7: {
            "t_max": np.array([30.0, 26.64, 23.84, 21.91, 20.82, 20.30, 20.09, 20.01, 20.00]),
            "t_err": np.array([0.0] + [0.27] * 8),
            "w_ref": np.array([129.0160, 52.4, 43.4, 42.9, 42.9, 42.9, 42.9, 42.9, 42.9]),
            "w_err": np.array([0.0] + [1.2] * 8),
        },
        30: {
            "t_max": np.array([30.0, 28.35, 26.75, 25.29, 24.01, 22.93, 22.07, 20.92, 20.35]),
            "t_err": np.array([0.0] + [0.25] * 8),
            "w_ref": np.array([129.0160, 83.1, 53.3, 45.7, 43.6, 43.0, 42.9, 42.9, 42.9]),
            "w_err": np.array([0.0] + [1.5] * 8),
        },
        365: {
            "t_max": np.array([30.0, 29.54, 29.06, 28.58, 28.11, 27.64, 27.19, 26.30, 25.47]),
            "t_err": np.array([0.0] + [0.30] * 8),
            "w_ref": np.array([129.0160, 119.7, 106.6, 90.8, 75.7, 64.9, 57.8, 50.0, 46.3]),
            "w_err": np.array([0.0] + [2.5] * 8),
        },
    }

    colors = ["blue", "red", "lime"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 7))

    # Chargement du fichier Excel
    try:
        df_excel = pd.read_excel(excel_file, sheet_name=sheet_name)
    except FileNotFoundError:
        print(f"Erreur : Le fichier {excel_file} est introuvable.")
        return None, None
    except ValueError:
        print(f"Erreur : L'onglet '{sheet_name}' est introuvable dans le fichier.")
        return None, None

    all_pinn_T, all_ref_T = [], []
    all_pinn_w, all_ref_w = [], []
    table_data = []

    for day, col in zip(t_days, colors):
        df_day = df_excel[df_excel["Temps [jours]"] == day]
        if df_day.empty:
            print(f"Attention : Aucune donnée trouvée pour le jour {day}.")
            continue

        # 1. Extraction directe depuis l'Excel (déjà en unités physiques °C et kg/m³)
        x_heat = df_day["x_Heat [m]"].values
        T_phys = df_day["T_PINN [°C]"].values

        x_mass = df_day["x_Mass [m]"].values
        w_phys = df_day["w_PINN [kg/m3]"].values

        # Tracé des courbes PINN
        ax1.plot(x_heat, T_phys, "-", color=col, linewidth=3.5, label=f"PINN {day}d")
        ax2.plot(x_mass, w_phys, "-", color=col, linewidth=3.5, label=f"PINN {day}d")

        # 2. Points de référence EN 15026 et métriques par coupe
        if day in VAL_DATA_EN15026:
            t_ref_val = VAL_DATA_EN15026[day]["t_max"]
            w_ref_val = VAL_DATA_EN15026[day]["w_ref"]

            ax1.errorbar(
                COORDS_T,
                t_ref_val,
                yerr=VAL_DATA_EN15026[day]["t_err"],
                fmt="o",
                color=col,
                markersize=8,
                capsize=5,
                elinewidth=2.5,
                label=f"Ref {day}d",
            )
            ax2.errorbar(
                COORDS_H,
                w_ref_val,
                yerr=VAL_DATA_EN15026[day]["w_err"],
                fmt="s",
                color=col,
                markersize=8,
                capsize=5,
                elinewidth=2.5,
                label=f"Ref {day}d",
            )

            # Interpolation sur les capteurs EN 15026 pour le tableau console
            T_pinn_on_ref = np.interp(COORDS_T, x_heat, T_phys)
            w_pinn_on_ref = np.interp(COORDS_H, x_mass, w_phys)

            mse_T = np.mean((T_pinn_on_ref - t_ref_val) ** 2)
            l2_T_day = np.linalg.norm(T_pinn_on_ref - t_ref_val) / (
                np.linalg.norm(t_ref_val) + 1e-12
            )

            mse_w = np.mean((w_pinn_on_ref - w_ref_val) ** 2)
            l2_w_day = np.linalg.norm(w_pinn_on_ref - w_ref_val) / (
                np.linalg.norm(w_ref_val) + 1e-12
            )

            table_data.append(
                [
                    f"{day}d",
                    f"{mse_T:.2e}",
                    f"{l2_T_day:.2e}",
                    f"{mse_w:.2e}",
                    f"{l2_w_day:.2e}",
                ]
            )

            all_pinn_T.extend(T_pinn_on_ref)
            all_ref_T.extend(t_ref_val)
            all_pinn_w.extend(w_pinn_on_ref)
            all_ref_w.extend(w_ref_val)

    # 3. Calcul de la L2 relative error globale sur l'ensemble des coupes
    all_pinn_T = np.array(all_pinn_T)
    all_ref_T = np.array(all_ref_T)
    all_pinn_w = np.array(all_pinn_w)
    all_ref_w = np.array(all_ref_w)

    l2_T = np.linalg.norm(all_pinn_T - all_ref_T) / (np.linalg.norm(all_ref_T) + 1e-12)
    l2_w = np.linalg.norm(all_pinn_w - all_ref_w) / (np.linalg.norm(all_ref_w) + 1e-12)

    # --- MISE EN FORME AXE 1 (TEMPÉRATURE) ---
    ax1.set_xlabel("Position x [m]", fontsize=LBL_SIZE, labelpad=12)
    ax1.set_ylabel("T [°C]", fontsize=LBL_SIZE, labelpad=12)
    ax1.tick_params(axis="both", which="major", labelsize=TICK_SIZE)
    ax1.set_xlim(0, 6)
    ax1.set_ylim(19, 31)
    ax1.grid(True, linestyle="-", alpha=0.7)

    # --- MISE EN FORME AXE 2 (TENEUR EN EAU w) ---
    ax2.set_xlabel("Position x [m]", fontsize=LBL_SIZE, labelpad=12)
    ax2.set_ylabel("w [kg/m³]", fontsize=LBL_SIZE, labelpad=12)
    ax2.tick_params(axis="both", which="major", labelsize=TICK_SIZE)
    ax2.set_xlim(0, 0.1)
    ax2.set_ylim(38, 135)
    ax2.grid(True, linestyle="-", alpha=0.7)

    # --- LÉGENDE UNIQUE HORIZONTALE EN BAS (ORDRE : PINN 7d, Ref 7d, ...) ---
    handles, labels = ax1.get_legend_handles_labels()

    ordre_voulu = ["PINN 7d", "Ref 7d", "PINN 30d", "Ref 30d", "PINN 365d", "Ref 365d"]
    label_to_handle = dict(zip(labels, handles))

    handles_ordonnes = [label_to_handle[lbl] for lbl in ordre_voulu if lbl in label_to_handle]
    labels_ordonnes = [lbl for lbl in ordre_voulu if lbl in label_to_handle]

    fig.legend(
        handles_ordonnes,
        labels_ordonnes,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=6,
        fontsize=20,
        frameon=False,
        handlelength=2.8,
        columnspacing=2.0,
    )

    if title_prefix:
        fig.suptitle(title_prefix, fontsize=TITLE_SIZE, fontweight="bold", y=1.02)

    # --- AFFICHAGE DU TABLEAU DANS LA CONSOLE ---
    print(f"\n--- Métriques comparatives PINN vs EN 15026 ({act_name}) ---")
    header_str = f"{'Coupe':<8} | {'MSE_T':<12} | {'L2_T_rel':<12} | {'MSE_w':<12} | {'L2_w_rel':<12}"
    print(header_str)
    print("-" * len(header_str))
    for row in table_data:
        print(
            f"{row[0]:<8} | {row[1]:<12} | {row[2]:<12} | {row[3]:<12} | {row[4]:<12}"
        )

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    suffix = f"_{act_name.replace(' ', '_')}" if act_name else ""
    target_dir = Path(out_dir) if out_dir is not None else BASE_DIR
    os.makedirs(target_dir, exist_ok=True)
    out_pdf = target_dir / f"comparaison_EN15026_pinn{suffix}.pdf"

    plt.savefig(
        str(out_pdf),
        format="pdf",
        dpi=300,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        edgecolor="none",
    )

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return l2_T, l2_w, str(out_pdf)


def plot_spatial_l2_error_hybrid(
    COORDS_T=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]),
    COORDS_H=np.array([0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]),
    excel_file="Resultats_PINN_Heat-tanh_Mass-tanh_N1001.xlsx",
    sheet_name="General_Toutes_Coupes",
    t_days=[7, 30, 365],
    act_name="",
    show_plot=False,
    out_dir=None,
):
    """
    Graphique 2 : Trace l'erreur relative spatiale (%) en échelle linéaire avec la moyenne (l2 mean)
    et la légende unique centrée en bas de la figure.
    """
    val_data = {
        7: {
            "t_max": [30.0, 26.64, 23.84, 21.91, 20.82, 20.30, 20.09, 20.01, 20.00],
            "w_ref": [129.0160, 52.4, 43.4, 42.9, 42.9, 42.9, 42.9, 42.9, 42.9],
        },
        30: {
            "t_max": [30.0, 28.35, 26.75, 25.29, 24.01, 22.93, 22.07, 20.92, 20.35],
            "w_ref": [129.0160, 83.1, 53.3, 45.7, 43.6, 43.0, 42.9, 42.9, 42.9],
        },
        365: {
            "t_max": [30.0, 29.54, 29.06, 28.58, 28.11, 27.64, 27.19, 26.30, 25.47],
            "w_ref": [129.0160, 119.7, 106.6, 90.8, 75.7, 64.9, 57.8, 50.0, 46.3],
        },
    }

    styles = [
        {"color": "blue", "marker": "o"},
        {"color": "red",  "marker": "s"},
        {"color": "lime", "marker": "^"},
    ]
    LBL_SIZE = 26
    TICK_SIZE = 22

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 7))

    # Chargement du fichier Excel
    try:
        df_excel = pd.read_excel(excel_file, sheet_name=sheet_name)
    except FileNotFoundError:
        print(f"Erreur : Le fichier {excel_file} est introuvable.")
        return None
    except ValueError:
        print(f"Erreur : L'onglet '{sheet_name}' est introuvable dans le fichier.")
        return None

    all_err_T = []
    all_err_w = []

    for day, st in zip(t_days, styles):
        df_day = df_excel[df_excel["Temps [jours]"] == day]
        if df_day.empty:
            print(f"Attention : Aucune donnée trouvée pour le jour {day}.")
            continue

        # 1. Extraction des profils PINN denses depuis l'Excel
        x_heat_dense = df_day["x_Heat [m]"].values
        T_pinn_dense = df_day["T_PINN [°C]"].values

        x_mass_dense = df_day["x_Mass [m]"].values
        w_pinn_dense = df_day["w_PINN [kg/m3]"].values

        # 2. Interpolation aux 9 coordonnées EN 15026
        T_pinn_interp = np.interp(COORDS_T, x_heat_dense, T_pinn_dense)
        w_pinn_interp = np.interp(COORDS_H, x_mass_dense, w_pinn_dense)

        # 3. Calcul des erreurs relatives (en %)
        T_ref_val = np.array(val_data[day]["t_max"])
        w_ref_val = np.array(val_data[day]["w_ref"])

        err_rel_T = (np.abs(T_pinn_interp - T_ref_val) / (np.abs(T_ref_val) + 1e-12)) * 100.0
        err_rel_w = (np.abs(w_pinn_interp - w_ref_val) / (np.abs(w_ref_val) + 1e-12)) * 100.0

        all_err_T.append(err_rel_T)
        all_err_w.append(err_rel_w)

        # 4. Tracé de chaque jour
        ax1.plot(
            COORDS_T, err_rel_T,
            linestyle="-", marker=st["marker"], color=st["color"],
            linewidth=3, markersize=8, label=rf"$t$ = {day} d"
        )
        ax2.plot(
            COORDS_H, err_rel_w,
            linestyle="-", marker=st["marker"], color=st["color"],
            linewidth=3, markersize=8, label=rf"$t$ = {day} d"
        )

    # 5. Calcul et tracé de la moyenne spatiale
    if all_err_T and all_err_w:
        mean_err_T = np.mean(all_err_T, axis=0)
        mean_err_w = np.mean(all_err_w, axis=0)

        ax1.plot(
            COORDS_T, mean_err_T,
            linestyle="--", marker="D", color="black",
            linewidth=3, markersize=8, label=r"$L^2$ mean"
        )
        ax2.plot(
            COORDS_H, mean_err_w,
            linestyle="--", marker="D", color="black",
            linewidth=3, markersize=8, label=r"$L^2$ mean"
        )

    ax1.set_ylabel(r"$L_T^2$ error [%]", fontsize=LBL_SIZE, labelpad=10)
    ax2.set_ylabel(r"$L_w^2$ error [%]", fontsize=LBL_SIZE, labelpad=10)

    # 6. Mise en forme des deux axes
    for ax in (ax1, ax2):
        ax.set_xlabel("Position x [m]", fontsize=LBL_SIZE, labelpad=10)
        ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE)
        ax.grid(True, linestyle="-", alpha=0.6)

    # 7. Légende unique horizontale en bas
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=4,
        fontsize=20,
        frameon=False,
        handlelength=3.0,
        columnspacing=2.5
    )

    plt.tight_layout(rect=[0, 0.08, 1, 1])

    suffix = f"_{act_name.replace(' ', '_')}" if act_name else ""
    target_dir = Path(out_dir) if out_dir is not None else BASE_DIR
    os.makedirs(target_dir, exist_ok=True)
    out_pdf = target_dir / f"erreur_L2_spatiale_hybride{suffix}.pdf"

    plt.savefig(
        str(out_pdf),
        format="pdf",
        dpi=300,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        edgecolor="none",
    )

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return str(out_pdf)


def plot_total_loss_from_excel(
    excel_file="valeurs_losses_coupled_Heat-tanh_Mass-tanh.xlsx",
    act_name="",
    transition_step=20000,
    show_plot=False,
    out_dir=None,
):
    """
    Graphique 3 : Trace uniquement la Total_Loss pour Moisture (bleu) et Heat (rouge)
    avec exactement la même mise en forme que le premier graphique.
    """
    try:
        df_heat = pd.read_excel(excel_file, sheet_name="Heat")
        df_mass = pd.read_excel(excel_file, sheet_name="Mass")
    except FileNotFoundError:
        print(f"Erreur : Le fichier '{excel_file}' est introuvable.")
        return None
    except ValueError as e:
        print(f"Erreur lors de la lecture des feuilles Excel : {e}")
        return None

    fig, ax = plt.subplots()

    # 1. Tracé des Total_Loss (Moisture en bleu, Heat en rouge)
    ax.plot(
        df_mass["Step"].to_numpy(),
        df_mass["Total_Loss"].to_numpy(),
        "-",
        color="blue",
        linewidth=2.5,
        alpha=0.85,
        label="Moisture",
    )
    ax.plot(
        df_heat["Step"].to_numpy(),
        df_heat["Total_Loss"].to_numpy(),
        "-",
        color="red",
        linewidth=2.5,
        alpha=0.85,
        label="Heat",
    )

    max_step = max(df_heat["Step"].max(), df_mass["Step"].max())

    # 2. Ligne verticale de transition (Switch Opt.) et labels Adam / L-BFGS
    if transition_step is not None:
        ax.axvline(
            x=transition_step,
            color="black",
            linestyle=":",
            linewidth=3.0,
            label="Switch Opt.",
        )

        x_adam = transition_step / 2.0
        x_lbfgs = (transition_step + max_step) / 2.0

        ax.text(
            x_adam, 0.04, "Adam",
            transform=ax.get_xaxis_transform(),
            ha="center", va="bottom",
            fontsize=20, fontweight="bold", color="black"
        )
        ax.text(
            x_lbfgs, 0.04, "L-BFGS",
            transform=ax.get_xaxis_transform(),
            ha="center", va="bottom",
            fontsize=20, fontweight="bold", color="black"
        )

    # 3. Paramètres d'affichage identiques au 1er graphique
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xlabel("Iterations", fontsize=LBL_SIZE, labelpad=12)
    ax.set_ylabel("Loss", fontsize=LBL_SIZE, labelpad=12)
    ax.set_ylim(bottom=1e-4, top=1e0)
    ax.grid(True, linestyle="-", alpha=0.7)

    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE, length=8, pad=8)
    ax.set_xlim(left=0, right=max_step)

    # 4. Légende identique au 1er graphique
    ax.legend(
        fontsize=15,
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.5,
    )

    plt.tight_layout()
    suffix = f"_{act_name.replace(' ', '_')}" if act_name else ""
    target_dir = Path(out_dir) if out_dir is not None else BASE_DIR
    os.makedirs(target_dir, exist_ok=True)
    out_pdf = target_dir / f"total_loss_coupled{suffix}.pdf"

    plt.savefig(
        str(out_pdf),
        format="pdf",
        dpi=300,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        edgecolor="none",
    )

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return str(out_pdf)


# ==============================================================================
# 9. Utilitaires (JSON atomique, mémoire)
# ==============================================================================
def atomic_json_dump(obj, path) -> None:
    """Écriture JSON atomique (pas de fichier à moitié écrit si le process est tué)."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def free_memory() -> None:
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    elif DEVICE.type == "cuda":
        torch.cuda.empty_cache()

def evaluate_l2_by_day(model_heat, model_mass, t_days=[7, 30, 365]):
    """
    Évalue les erreurs L2 relatives (en %) pour T et w globalement et par jour (7d, 30d, 365d).
    """
    coords_h = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1]
    coords_t = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

    val_data = {
        7: {
            "t_max": [30.0, 26.64, 23.84, 21.91, 20.82, 20.30, 20.09, 20.01, 20.00],
            "w_ref": [129.0160, 52.4, 43.4, 42.9, 42.9, 42.9, 42.9, 42.9, 42.9],
        },
        30: {
            "t_max": [30.0, 28.35, 26.75, 25.29, 24.01, 22.93, 22.07, 20.92, 20.35],
            "w_ref": [129.0160, 83.1, 53.3, 45.7, 43.6, 43.0, 42.9, 42.9, 42.9],
        },
        365: {
            "t_max": [30.0, 29.54, 29.06, 28.58, 28.11, 27.64, 27.19, 26.30, 25.47],
            "w_ref": [129.0160, 119.7, 106.6, 90.8, 75.7, 64.9, 57.8, 50.0, 46.3],
        },
    }

    L_plot = 20.0
    SECONDS_PER_DAY = 86400

    x_phys = np.linspace(0, L_plot, 10000).reshape(-1, 1)
    x_star = x_phys / L
    default_dtype = torch.get_default_dtype()

    pred_x_all, pred_t_all, pred_T_all, pred_w_all = [], [], [], []
    ref_x_T_all, ref_t_T_all, ref_val_T_all = [], [], []
    ref_x_w_all, ref_t_w_all, ref_val_w_all = [], [], []
    per_day = {}

    for day in t_days:
        t_seconds = day * SECONDS_PER_DAY
        t_star = t_seconds / t_max
        X_input = np.hstack((x_star, np.full_like(x_star, t_star)))

        pred_heat = model_heat.predict(X_input)
        T_phys = (pred_heat[:, 0:1] * delta_T + T_min - 273.15).ravel()

        pred_mass = model_mass.predict(X_input)
        phi_phys = pred_mass[:, 0:1]
        with torch.no_grad():
            w_phys = get_w_torch(torch.tensor(phi_phys, dtype=default_dtype)).cpu().numpy().ravel()

        if not (np.all(np.isfinite(T_phys)) and np.all(np.isfinite(w_phys))):
            return {
                "l2_T_global": float("inf"),
                "l2_w_global": float("inf"),
                "l2_mean_global": float("inf"),
                "per_day": {
                    d: {"l2_T": float("inf"), "l2_w": float("inf"), "l2_mean": float("inf")}
                    for d in t_days
                },
            }

        x_flat = x_phys.ravel()
        t_flat = np.full(x_phys.shape[0], float(day))

        pred_x_all.append(x_flat)
        pred_t_all.append(t_flat)
        pred_T_all.append(T_phys)
        pred_w_all.append(w_phys)

        if day in val_data:
            ref_x_T = np.array(coords_t)
            ref_t_T = np.full(len(coords_t), float(day))
            ref_val_T = np.array(val_data[day]["t_max"])

            ref_x_w = np.array(coords_h)
            ref_t_w = np.full(len(coords_h), float(day))
            ref_val_w = np.array(val_data[day]["w_ref"])

            l2_T_day = compute_l2_relative_error(
                (x_flat, t_flat), T_phys, (ref_x_T, ref_t_T), ref_val_T
            )
            l2_w_day = compute_l2_relative_error(
                (x_flat, t_flat), w_phys, (ref_x_w, ref_t_w), ref_val_w
            )
            l2_mean_day = (
                0.5 * (l2_T_day + l2_w_day)
                if np.isfinite(l2_T_day) and np.isfinite(l2_w_day)
                else float("inf")
            )
            per_day[day] = {
                "l2_T": finite_or_inf(l2_T_day),
                "l2_w": finite_or_inf(l2_w_day),
                "l2_mean": finite_or_inf(l2_mean_day),
            }

            ref_x_T_all.extend(coords_t)
            ref_t_T_all.extend([float(day)] * len(coords_t))
            ref_val_T_all.extend(val_data[day]["t_max"])

            ref_x_w_all.extend(coords_h)
            ref_t_w_all.extend([float(day)] * len(coords_h))
            ref_val_w_all.extend(val_data[day]["w_ref"])

    pred_coords_all = (np.concatenate(pred_x_all), np.concatenate(pred_t_all))
    l2_T_global = compute_l2_relative_error(
        pred_coords_all,
        np.concatenate(pred_T_all),
        (np.array(ref_x_T_all), np.array(ref_t_T_all)),
        np.array(ref_val_T_all),
    )
    l2_w_global = compute_l2_relative_error(
        pred_coords_all,
        np.concatenate(pred_w_all),
        (np.array(ref_x_w_all), np.array(ref_t_w_all)),
        np.array(ref_val_w_all),
    )
    l2_mean_global = (
        0.5 * (l2_T_global + l2_w_global)
        if np.isfinite(l2_T_global) and np.isfinite(l2_w_global)
        else float("inf")
    )

    return {
        "l2_T_global": finite_or_inf(l2_T_global),
        "l2_w_global": finite_or_inf(l2_w_global),
        "l2_mean_global": finite_or_inf(l2_mean_global),
        "per_day": per_day,
    }
