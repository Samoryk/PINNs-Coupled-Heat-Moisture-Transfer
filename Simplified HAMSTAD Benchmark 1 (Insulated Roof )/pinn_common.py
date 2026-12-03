"""
pinn_common.py
==============
Code commun importé par run_one_combo.py (jamais par benchmark_master.py) :
constantes physiques, propriétés des matériaux A et B, normalisation, domaine,
fonctions de zone, classes PINN, callback ReLoBRaLo, évaluation L2 (T et phi uniquement),
filtre médian, sauvegarde Excel et génération des 3 graphiques PDF.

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
# 2. Constantes et paramètres physiques
# ==============================================================================
T_ref = 293.15      # Température intérieure (20°C)

# Matériau A
A_rho0_c0 = 1.824e6
A_L = 0.1
A_beta = 0
A_h = 25
Te = 30 + 273.15

# Matériau B
B_rho0_c0 = 0.0739e6
B_L = 0.05
B_beta = 2e-8
B_h = 7
Ti = 20 + 273.15
phi_i = 0.5

# Temps de simulation (base 30 jours : t* = 1 <-> 30 j dans les nombres adimensionnels)
t_max = 30 * 24 * 3600

# Constantes physiques
Lv = 2.5e6          # Chaleur latente de vaporisation
R = 8.314           # Constante des gaz [J/(mol·K)]
M_w = 0.018         # Masse molaire de l'eau [kg/mol]
Rv = R / M_w        # Constante vapeur d'eau [J/(kg·K)]
rho_w = 1000.0      # Densité de l'eau
Cp_w = 4187         # [J/(kg·K)]


# ==============================================================================
# 3. Propriétés physiques — matériau A
# ==============================================================================
def A_w_from_phi(phi):
    """Fonction de stockage d'humidité w (kg/m3) — sorption."""
    phi = torch.as_tensor(phi)
    phi = torch.clamp(phi, 1e-6, 1.0)
    term = -8e-8 * Rv * T_ref * rho_w * torch.log(phi)
    w = 146 / (1 + (term ** 1.6)) ** 0.375
    return w


def A_thermal_conductivity_k(w):
    """Conductivité thermique effective (W/(m*K))"""
    return 1.5 + (15.8 / 1000) * w


def A_K_water(w):
    w_s = w - 73
    K = (-39.2619 + 0.0704 * w_s - 1.742e-4 * w_s ** 2 - 2.7953e-6 * w_s ** 3
         - 1.1566e-7 * w_s ** 4 + 2.5969e-9 * w_s ** 5)
    K = torch.exp(K)
    return K


def dPsuc_dw(x):
    A = 0.125e8
    B = 146
    P = 1 / 0.375
    U = 0.625
    return A * U * (-P * (B ** P) * x ** (-P - 1)) * ((B / x) ** P - 1) ** (U - 1)


def A_Dw(w):
    """Diffusivité liquide Dw (m2/s) selon EN 15026 : Dw = -K * ds/dw"""
    Dw = -A_K_water(w) * dPsuc_dw(w)
    return Dw


def A_delta_p(w):
    c1 = 26.1e-6 / 200
    term = 1 - w / 146
    delta_p = (M_w / (R * T_ref)) * c1 * (term / (0.503 * term ** 2 + 0.497))
    return delta_p


def A_Cp_eff(w):
    """Capacité thermique volumique effective [J/(m³·K)]"""
    return A_rho0_c0 + w * Cp_w


# ==============================================================================
# 4. Propriétés physiques — matériau B
# ==============================================================================
def B_w_from_phi(phi):
    """Fonction de stockage d'humidité w (kg/m3) — sorption."""
    phi = torch.as_tensor(phi)
    phi = torch.clamp(phi, 1e-6, 1.0)
    term = -2e-4 * Rv * T_ref * rho_w * torch.log(phi)
    w = 900 / (1 + (term ** 2)) ** 0.5
    return w


def B_thermal_conductivity_k(w):
    """Conductivité thermique effective (W/(m*K))"""
    return 0.033 + (0.59 / 1000) * w


def B_delta_p(w):
    c1 = 26.1e-6 / 9.6
    term = 1 - w / 900
    delta_p = (M_w / (R * T_ref)) * c1 * (term / (0.503 * term ** 2 + 0.497))
    return delta_p


def B_Cp_eff(w):
    """Capacité thermique volumique effective [J/(m³·K)]"""
    return B_rho0_c0 + w * Cp_w


# ==============================================================================
# 5. Pression de vapeur saturante
# ==============================================================================
def p_sat(T):
    p0 = torch.as_tensor(610.7, dtype=T.dtype, device=T.device)
    t_freeze = torch.as_tensor(273.15, dtype=T.dtype, device=T.device)
    t_offset = torch.as_tensor(35.85, dtype=T.dtype, device=T.device)
    exponent = 7.5 * (T - t_freeze) / (T - t_offset)
    return p0 * torch.pow(10.0, exponent)


# ==============================================================================
# 6. Normalisation
# ==============================================================================
T_min = 10 + 273.15
T_max = 30 + 273.15

A_w_max = 146 - 1e-4
B_w_max = 900 - 1e-4
A_w_min = 1e-4
B_w_min = 1e-4

delta_T = T_max - T_min
A_delta_w = 146 - 1e-4
B_delta_w = 900 - 1e-4


def denorm_T(T_star):
    return T_star * delta_T + T_ref


def normalized_T(T):
    return (T - T_min) / delta_T


# Références matériau A
A_k_ref = A_thermal_conductivity_k(0)
A_Cp_ref = A_Cp_eff(0)
A_Dw_ref = 1e-8
A_dp_ref = 1e-12

# Références matériau B
B_k_ref = B_thermal_conductivity_k(0)
B_Cp_ref = B_Cp_eff(0)
B_Dw_ref = 0
B_dp_ref = 1e-11

psat_ref = p_sat(torch.as_tensor(T_ref))

# ==============================================================================
# 7. Domaine, frontières, interface
# ==============================================================================
geom = dde.geometry.Interval(0, 1)
timedomain = dde.geometry.TimeDomain(0, 1)
geomtime = dde.geometry.GeometryXTime(geom, timedomain)


def bc_left(x, on_boundary):    # x*=0 côté extérieur
    return np.isclose(x[0], 0.0)


def bc_right(x, on_boundary):   # x*=1 côté intérieur
    return np.isclose(x[0], 1.0)


L_tot = A_L + B_L
x_int = A_L / L_tot  # position normalisée de l'interface

# ==============================================================================
# 8. Nombres adimensionnels par matériau
# ==============================================================================
A_Fo_heat = A_k_ref * t_max / (A_Cp_ref * A_L ** 2)
A_Fo_mass_liq = A_Dw_ref * t_max / (A_L ** 2)
A_Fo_mass_vap = A_dp_ref * psat_ref * t_max / (A_w_max * A_L ** 2)
A_Pi_latent = Lv * A_dp_ref * psat_ref * t_max / (A_Cp_ref * delta_T * A_L ** 2)

B_Fo_heat = B_k_ref * t_max / (B_Cp_ref * B_L ** 2)
B_Fo_mass_liq = B_Dw_ref * t_max / (B_L ** 2)
B_Fo_mass_vap = B_dp_ref * psat_ref * t_max / (B_w_max * B_L ** 2)
B_Pi_latent = Lv * B_dp_ref * psat_ref * t_max / (B_Cp_ref * delta_T * B_L ** 2)


# ==============================================================================
# 9. Fonctions de propriétés selon la zone spatiale
# ==============================================================================
def _in_A(x_star):
    """Booléen : le point est-il dans le matériau A ?"""
    return (x_star * L_tot) < (A_L + 1e-10)


def w_from_phi_zone(phi, x_star):
    in_a = _in_A(x_star)
    return torch.where(in_a, A_w_from_phi(phi), B_w_from_phi(phi))


def w_from_phi_zone_n(phi, x_star):
    in_a = _in_A(x_star)
    return torch.where(in_a, A_w_from_phi(phi) / A_w_max, B_w_from_phi(phi) / B_w_max)


def k_eff_zone_n(w, x_star):
    in_a = _in_A(x_star)
    kA = A_thermal_conductivity_k(w) / A_k_ref
    kB = B_thermal_conductivity_k(w) / B_k_ref
    return torch.where(in_a, kA, kB)


def Cp_eff_zone_n(w, x_star):
    in_a = _in_A(x_star)
    return torch.where(in_a, A_Cp_eff(w) / A_Cp_ref, B_Cp_eff(w) / B_Cp_ref)


def delta_p_zone_n(w, x_star):
    in_a = _in_A(x_star)
    return torch.where(in_a, A_delta_p(w) / A_dp_ref, B_delta_p(w) / B_dp_ref)


def Dw_zone_n(w, x_star):
    """Diffusivité liquide (B_Dw = 0)."""
    in_a = _in_A(x_star)
    return torch.where(in_a, A_Dw(w) / A_Dw_ref, torch.zeros_like(w))


# ==============================================================================
# 10. Condition initiale en humidité
# ==============================================================================
def ic_phi_func(x):
    x_star = x[:, 0:1]
    in_a = (x_star * L_tot) < (A_L + 1e-10)
    return np.where(in_a, 0.9924, 0.6)


# ==============================================================================
# 11. Classes : réseau Heaviside et callback ReLoBRaLo
# ==============================================================================
class MultiOutputHeavisideNet(dde.nn.NN):
    def __init__(self, layer_size, activation, kernel_initializer,
                 x_interface, output_type="heat"):
        super().__init__()
        self.x_int = x_interface
        self.output_type = output_type

        self.net_A = dde.nn.pytorch.FNN(layer_size, activation, kernel_initializer)
        self.net_B = dde.nn.pytorch.FNN(layer_size, activation, kernel_initializer)

    def forward(self, inputs):
        x = inputs[:, 0:1]
        y_neg = self.net_A(inputs)
        y_pos = self.net_B(inputs)
        return torch.where(x <= self.x_int, y_neg, y_pos)


class ReLoBRaLoCallback(dde.callbacks.Callback):
    """ReLoBRaLo compatible avec reset des références à chaque phase du curriculum."""

    def __init__(self, num_losses, alpha=0.95, temperature=0.1, rho=0.999,
                 target_sum=None, display_every=1000):
        super().__init__()
        self.num_losses = num_losses
        self.alpha = alpha
        self.temperature = temperature
        self.expected_saudade = rho
        self.scale = float(target_sum) if target_sum is not None else float(num_losses)
        self.display_every = display_every
        self.epochs = 0
        self.L0 = None
        self.L_prev = None
        self.lambdas = np.full(num_losses, self.scale / num_losses, dtype=np.float64)

    def _lambda_bal(self, L_curr, L_ref):
        logits = L_curr / (self.temperature * (L_ref + 1e-12))
        logits = logits - np.max(logits)
        exp_logits = np.exp(logits)
        return self.scale * (exp_logits / np.sum(exp_logits))

    def reset_references(self):
        """Réinitialise L0 lors d'un changement d'horizon du curriculum."""
        self.L0 = None
        self.L_prev = None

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


# ==============================================================================
# 12. Données de référence et évaluation L2 (T et phi uniquement)
# ==============================================================================
T_MAX_DAYS = 365.0
RATIO_1Y = T_MAX_DAYS / 30.0   # = 12.1667 (passage de la base 30j à la base 365j)
T_IS_KELVIN = False

REF_PROFILES_ALL = {
    "1 mois": (30.0,  "MonUniv_Profil_1mois.txt"),
    "6 mois": (180.0, "MonUniv_Profil_6mois.txt"),
    "1 an":   (365.0, "MonUniv_Profil_1an.txt"),
}

REF_DATA_ALL = {}


def load_reference_data(strict: bool = True) -> dict:
    """Charge les 3 profils de référence (dossier du script). strict=True : erreur si un fichier manque."""
    missing = []
    for name, (_, fname) in REF_PROFILES_ALL.items():
        path = BASE_DIR / fname
        if path.exists():
            REF_DATA_ALL[name] = np.loadtxt(path, comments="#")
        else:
            missing.append(str(path))
    if missing and strict:
        raise FileNotFoundError("Fichiers de référence introuvables : " + ", ".join(missing))
    return REF_DATA_ALL


def to_x_star_coord(x_m):
    """Convertit x en mètres [0, 0.15] vers la coordonnée exacte attendue par geomtime."""
    x_max_phys = float(A_L + B_L)  # 0.15 m
    if np.isclose(float(x_int), 1.0):
        return np.where(x_m <= float(A_L),
                        x_m / float(A_L),
                        1.0 + (x_m - float(A_L)) / float(B_L))
    elif float(x_int) > 0.2:
        return x_m / x_max_phys
    else:
        return x_m


def calc_l2(ref_values, pred_values, mask=None):
    """Erreur L2 relative. Une prédiction non finie donne inf (jamais 0 par masquage)."""
    ref_values = np.asarray(ref_values, dtype=float)
    pred_values = np.asarray(pred_values, dtype=float)
    if mask is None:
        mask = np.ones_like(ref_values, dtype=bool)
    mask = mask & np.isfinite(ref_values)
    if not np.any(mask):
        return float("nan")
    if not np.all(np.isfinite(pred_values[mask])):
        return float("inf")
    num = np.sqrt(np.sum((ref_values[mask] - pred_values[mask]) ** 2))
    denom = np.sqrt(np.sum(ref_values[mask] ** 2))
    return float(num / denom) if denom > 0 else float("nan")


def evaluate_l2_single_net(nh, nm, max_days: float = None, verbose: bool = False) -> dict:
    """
    Évalue pour chaque profil de référence dont l'échéance est <= max_days (None = tous) :
    - L2_T, L2_phi : erreur L2 relative (fraction)
    - mean_curve_T, mean_curve_phi : moyenne de la courbe d'erreur relative spatiale (%)
    """
    nh.eval(); nm.eval()
    out = {}
    try:
        with torch.no_grad():
            for name, (t_days, _) in REF_PROFILES_ALL.items():
                if name not in REF_DATA_ALL:
                    continue
                if max_days is not None and t_days > max_days + 1e-9:
                    continue

                ref = REF_DATA_ALL[name]
                x_ref, T_ref_p, phi_ref = ref[:, 0], ref[:, 1], ref[:, 2]
                x_star = to_x_star_coord(x_ref)
                t_star = t_days / T_MAX_DAYS

                X = np.column_stack([x_star, np.full_like(x_star, t_star)])
                X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)

                T_pred = nh(X_t)[:, 0:1] * float(delta_T) + float(T_min) - 273.15
                if T_IS_KELVIN:
                    T_pred = T_pred - 273.15
                phi_t = nm(X_t)[:, 0:1]

                T_pred = T_pred.cpu().numpy().ravel()
                phi_pred = phi_t.cpu().numpy().ravel()

                mask_all = np.ones_like(x_ref, dtype=bool)
                mask_A = x_ref <= float(A_L)
                mask_B = x_ref > float(A_L)

                entry = {}
                for key, ref_v, pred_v in (("T", T_ref_p, T_pred),
                                           ("phi", phi_ref, phi_pred)):
                    entry[f"L2_{key}"] = calc_l2(ref_v, pred_v, mask_all)
                    entry[f"L2_{key}_A"] = calc_l2(ref_v, pred_v, mask_A)
                    entry[f"L2_{key}_B"] = calc_l2(ref_v, pred_v, mask_B)
                    if np.all(np.isfinite(pred_v)):
                        err_rel = (np.abs(pred_v - ref_v) / (np.abs(ref_v) + 1e-12)) * 100.0
                        entry[f"mean_curve_{key}"] = float(np.mean(err_rel))
                    else:
                        entry[f"mean_curve_{key}"] = float("inf")
                out[name] = entry

                if verbose:
                    print(f"  [L2 {name:<7}] T={entry['L2_T']*100:8.3f}% (courbe={entry['mean_curve_T']:7.3f}%) | "
                          f"phi={entry['L2_phi']*100:8.3f}% (courbe={entry['mean_curve_phi']:7.3f}%)")
    finally:
        nh.train(); nm.train()
    return out


def finite_or_inf(v: float) -> float:
    v = float(v)
    return v if np.isfinite(v) else float("inf")


def aggregate_l2_percent(l2_dict: dict) -> dict:
    """
    Calcule :
    - l2_T, l2_phi : moyenne (en %) de la norme L2 relative sur les profils évalués
    - mean_curve_T, mean_curve_phi : moyenne de la courbe l2 mean (%) sur les profils évalués
    - l2_mean : moyenne des deux courbes l2 mean (0.5 * (mean_curve_T + mean_curve_phi))
      utilisée pour le filtre médian et le classement final du meilleur modèle.
    """
    if not l2_dict:
        return {
            "l2_T": float("inf"), "l2_phi": float("inf"),
            "mean_curve_T": float("inf"), "mean_curve_phi": float("inf"),
            "l2_mean": float("inf"),
        }
    l2_T = finite_or_inf(np.mean([v["L2_T"] for v in l2_dict.values()]) * 100.0)
    l2_phi = finite_or_inf(np.mean([v["L2_phi"] for v in l2_dict.values()]) * 100.0)
    mean_curve_T = finite_or_inf(np.mean([v["mean_curve_T"] for v in l2_dict.values()]))
    mean_curve_phi = finite_or_inf(np.mean([v["mean_curve_phi"] for v in l2_dict.values()]))
    l2_mean = finite_or_inf(0.5 * (mean_curve_T + mean_curve_phi))
    return {
        "l2_T": l2_T,
        "l2_phi": l2_phi,
        "mean_curve_T": mean_curve_T,
        "mean_curve_phi": mean_curve_phi,
        "l2_mean": l2_mean,
    }


# ==============================================================================
# 13. Filtre médian (top-6 par phase, partagé entre sous-processus via un JSON)
# ==============================================================================
TOP_K = 6


def check_median_filter(top_6_per_phase: dict, phase_key: str, score: float,
                        act_h: str, act_m: str, use_filter: bool = True):
    """
    Décide si la combinaison poursuit après la phase `phase_key`.

    - Tant que le top-6 de la phase n'est pas plein : la combinaison passe.
    - Ensuite : elle passe seulement si son score (L2 moyen en %) <= 1.25 * médiane du top-6.
    - Le score (s'il est fini) est ensuite inséré dans le top-6 (on garde les 6 meilleurs).

    Retourne (continuer: bool, mediane_avant_insertion: float | None).
    """
    top = top_6_per_phase.setdefault(phase_key, [])
    scores = sorted(e["l2_mean"] for e in top)
    median = float(np.median(scores)) if len(scores) >= TOP_K else None

    keep_going = True
    if not np.isfinite(score):
        keep_going = False
    elif use_filter and median is not None and score > 1.25 * median:
        keep_going = False

    if np.isfinite(score):
        top.append({"act_heat": act_h, "act_mass": act_m, "l2_mean": float(score)})
        top.sort(key=lambda e: e["l2_mean"])
        del top[TOP_K:]
    return keep_going, median


# ==============================================================================
# 14. Sauvegarde Excel (prédictions + pertes) et les 3 fonctions exactes de tracé PDF
# ==============================================================================
def export_profiles_to_excel(nh, nm, excel_path: str) -> str:
    """
    Sauvegarde les profils prédits (T et phi) vs référence aux 3 échéances
    (1 mois = 30d, 6 mois = 180d, 1 an = 365d) dans un fichier Excel multi-feuilles.
    """
    os.makedirs(os.path.dirname(os.path.abspath(excel_path)), exist_ok=True)
    nh.eval()
    nm.eval()
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        with torch.no_grad():
            for name, (t_days, _) in REF_PROFILES_ALL.items():
                if name not in REF_DATA_ALL:
                    continue
                ref = REF_DATA_ALL[name]
                x_ref, T_ref_p, phi_ref = ref[:, 0], ref[:, 1], ref[:, 2]
                x_star = to_x_star_coord(x_ref)
                t_star = t_days / T_MAX_DAYS

                X = np.column_stack([x_star, np.full_like(x_star, t_star)])
                X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)

                T_pred = nh(X_t)[:, 0:1] * float(delta_T) + float(T_min) - 273.15
                if T_IS_KELVIN:
                    T_pred = T_pred - 273.15
                phi_pred = nm(X_t)[:, 0:1]

                T_pred = T_pred.cpu().numpy().ravel()
                phi_pred = phi_pred.cpu().numpy().ravel()

                df_cut = pd.DataFrame({
                    "x [m]": x_ref,
                    "T_Ref [°C]": T_ref_p,
                    "T_PINN [°C]": T_pred,
                    "phi_Ref [-]": phi_ref,
                    "phi_PINN [-]": phi_pred,
                })
                sheet_name = f"{int(t_days)}_days"
                df_cut.to_excel(writer, sheet_name=sheet_name, index=False)
    nh.train()
    nm.train()
    print(f"  [Excel] Sauvegarde profils terminée -> '{excel_path}'")
    return excel_path


def export_losses_to_excel(mh, mm, excel_path: str) -> str:
    """
    Sauvegarde l'historique des pertes (Adam curriculum + L-BFGS) pour Heat et Mass
    dans un fichier Excel (feuilles `Heat` et `Mass` avec `Step`, composantes et `Total_Loss_All`).
    """
    os.makedirs(os.path.dirname(os.path.abspath(excel_path)), exist_ok=True)
    models = [(mh, "Heat"), (mm, "Mass")]
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for model, sheet_name in models:
            steps = np.array(model.losshistory.steps, dtype=int)
            loss_train = np.array(model.losshistory.loss_train, dtype=np.float64)
            total_loss_all = np.sum(loss_train, axis=1)

            cols = [f"Loss_{i+1}" for i in range(loss_train.shape[1])]
            df = pd.DataFrame(loss_train, columns=cols)
            df.insert(0, "Step", steps)
            df["Total_Loss"] = total_loss_all
            df["Total_Loss_All"] = total_loss_all
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    print(f"  [Excel] Sauvegarde losses terminée -> '{excel_path}'")
    return excel_path


def evaluate_and_plot_all(
    nh,
    nm,
    verbose: bool = True,
    plot: bool = True,
    save_pdf: bool = True,
    act_name: str = "",
    out_dir=None,
) -> dict:
    """
    Plot 1 : Évalue le réseau unique (nh, nm) à 30 days, 180 days et 365 days,
    avec un affichage séparé par pas de temps au format publication (sans titre).
    """
    LBL_SIZE = 28
    TICK_SIZE = 22

    nh.eval()
    nm.eval()
    per_profile, preds = {}, {}
    rm = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))

    with torch.no_grad():
        for name, (t_days, _) in REF_PROFILES_ALL.items():
            if name not in REF_DATA_ALL:
                continue
            ref = REF_DATA_ALL[name]
            x_ref, T_ref_p, phi_ref = ref[:, 0], ref[:, 1], ref[:, 2]

            x_star = to_x_star_coord(x_ref)
            t_star = t_days / T_MAX_DAYS

            X = np.column_stack([x_star, np.full_like(x_star, t_star)])
            X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)

            T_pred = nh(X_t)[:, 0:1] * float(delta_T) + float(T_min) - 273.15
            if T_IS_KELVIN:
                T_pred = T_pred - 273.15
            phi_pred = nm(X_t)[:, 0:1]

            T_pred = T_pred.cpu().numpy().ravel()
            phi_pred = phi_pred.cpu().numpy().ravel()

            label_days = f"{int(t_days)} days"
            preds[label_days] = (int(t_days), x_ref, T_ref_p, T_pred, phi_ref, phi_pred)
            per_profile[label_days] = {"T": rm(T_pred, T_ref_p), "phi": rm(phi_pred, phi_ref)}

    if verbose and per_profile:
        print(f"\n{'Profile':<10} | {'RMSE T (°C)':>12} | {'RMSE phi (-)':>12}")
        print("-" * 40)
        for label_days, r in per_profile.items():
            print(f"{label_days:<10} | {r['T']:>12.4f} | {r['phi']:>12.4e}")

    if plot and preds:
        time_colors = {
            30: "blue",
            180: "red",
            365: "lime",
        }

        target_dir = Path(out_dir) if out_dir is not None else BASE_DIR
        os.makedirs(target_dir, exist_ok=True)
        act_suffix = f"_{act_name.replace(' ', '_')}" if act_name else ""

        for label_days, (t_int, x, T_ref_p, T_pr, phi_ref, phi_pr) in preds.items():
            col = time_colors.get(t_int, "blue")
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 7))

            # --- AXE 1 : TEMPÉRATURE ---
            ax1.plot(x, T_pr, "-", color=col, linewidth=3.5, label=f"PINN {label_days}")
            ax1.plot(x, T_ref_p, "--", color="black", linewidth=3.0, label=f"Ref {label_days}")

            ax1.axvline(0.1, color="gray", linestyle=":", linewidth=2.5)
            ax1.set_xlabel("x [m]", fontsize=LBL_SIZE, labelpad=12)
            ax1.set_ylabel("T [°C]", fontsize=LBL_SIZE, labelpad=12)
            ax1.minorticks_off()
            ax1.tick_params(axis="both", which="major", labelsize=TICK_SIZE, length=8, pad=8)
            ax1.grid(True, linestyle="-", alpha=0.7)

            # --- AXE 2 : HUMIDITÉ RELATIVE ---
            ax2.plot(x, phi_pr, "-", color=col, linewidth=3.5, label=f"PINN {label_days}")
            ax2.plot(x, phi_ref, "--", color="black", linewidth=3.0, label=f"Ref {label_days}")

            ax2.axvline(0.1, color="gray", linestyle=":", linewidth=2.5)
            ax2.set_xlabel("x [m]", fontsize=LBL_SIZE, labelpad=12)
            ax2.set_ylabel("φ [-]", fontsize=LBL_SIZE, labelpad=12)
            ax2.minorticks_off()
            ax2.tick_params(axis="both", which="major", labelsize=TICK_SIZE, length=8, pad=8)
            ax2.grid(True, linestyle="-", alpha=0.7)

            # --- LÉGENDE UNIQUE HORIZONTALE EN BAS ---
            handles, labels = ax1.get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.01),
                ncol=2,
                fontsize=20,
                frameon=False,
                handlelength=2.8,
                columnspacing=2.5,
            )

            plt.tight_layout(rect=[0, 0.09, 1, 1])

            if save_pdf:
                clean_name = label_days.replace(" ", "_")
                out_pdf = target_dir / f"comparaison_pinn_{clean_name}{act_suffix}.pdf"
                plt.savefig(
                    str(out_pdf),
                    format="pdf",
                    dpi=300,
                    bbox_inches="tight",
                    facecolor=fig.get_facecolor(),
                    edgecolor="none",
                )
                print(f"  [PDF] Sauvegardé -> '{out_pdf}'")

            plt.close(fig)

    nh.train()
    nm.train()
    return per_profile


def plot_curriculum_total_loss_from_excel(
    excel_file="valeurs_losses_coupled_tanh_4x128.xlsx",
    act_name="Curriculum_1an",
    phase_steps=(20000, 40000, 60000),
    loss_col="Total_Loss_All",
    ylim=(1e-4, 1e1),
    show_plot=False,
    out_dir=None,
):
    """
    Plot 2 : Trace la Total Loss (Moisture en bleu, Heat en rouge) en matérialisant
    les 3 paliers du curriculum causal (30d, 180d, 365d) et la transition L-BFGS.
    """
    LBL_SIZE = 28
    TICK_SIZE = 22

    df_heat = pd.read_excel(excel_file, sheet_name="Heat")
    df_mass = pd.read_excel(excel_file, sheet_name="Mass")

    col_h = loss_col if loss_col in df_heat.columns else "Total_Loss"
    col_m = loss_col if loss_col in df_mass.columns else "Total_Loss"

    steps_m, loss_m = df_mass["Step"].to_numpy(), df_mass[col_m].to_numpy()
    steps_h, loss_h = df_heat["Step"].to_numpy(), df_heat[col_h].to_numpy()
    max_step = max(steps_h.max(), steps_m.max())

    p1, p2, p3 = phase_steps

    fig, ax = plt.subplots(figsize=(12, 7))

    # 1. Bandes de fond discrètes pour chaque phase
    ax.axvspan(0,  p1,       color="#f0f4f8", alpha=0.6, zorder=0)
    ax.axvspan(p1, p2,       color="#e2eaf2", alpha=0.6, zorder=0)
    ax.axvspan(p2, p3,       color="#d4e0ec", alpha=0.6, zorder=0)
    ax.axvspan(p3, max_step, color="#f7efe5", alpha=0.7, zorder=0)

    # 2. Courbes Total Loss (Moisture en bleu, Heat en rouge)
    ax.plot(steps_m, loss_m, "-", color="blue", linewidth=2.5, alpha=0.9, label="Moisture", zorder=3)
    ax.plot(steps_h, loss_h, "-", color="red",  linewidth=2.5, alpha=0.9, label="Heat",     zorder=3)

    # 3. Lignes verticales de séparation
    ax.axvline(x=p1, color="dimgray", linestyle="--", linewidth=2.2, label="Curriculum", zorder=2)
    ax.axvline(x=p2, color="dimgray", linestyle="--", linewidth=2.2, zorder=2)
    ax.axvline(x=p3, color="black",   linestyle=":",  linewidth=3.0, label="Switch Opt.", zorder=4)

    # 4. Annotations des zones (en bas du graphique)
    zones = [
        (0,  p1,       "Adam\n[0–30 d]"),
        (p1, p2,       "Adam\n[0–180 d]"),
        (p2, p3,       "Adam\n[0–365 d]"),
        (p3, max_step, "L-BFGS\n[0–365 d]"),
    ]
    for x_start, x_end, txt in zones:
        if x_end > x_start:
            ax.text(
                (x_start + x_end) / 2.0, 0.04, txt,
                transform=ax.get_xaxis_transform(),
                ha="center", va="bottom",
                fontsize=15, fontweight="bold", color="black",
            )

    # 5. Mise en forme des axes
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xlabel("Iterations", fontsize=LBL_SIZE, labelpad=12)
    ax.set_ylabel("Loss", fontsize=LBL_SIZE, labelpad=12)
    ax.set_xlim(left=0, right=max_step)
    if ylim is not None:
        ax.set_ylim(bottom=ylim[0], top=ylim[1])
    ax.grid(True, linestyle="-", alpha=0.5, zorder=1)
    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE, length=8, pad=8)

    # 6. Légende
    ax.legend(
        fontsize=15,
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.75,
        ncol=2,
    )

    plt.tight_layout()
    target_dir = Path(out_dir) if out_dir is not None else BASE_DIR
    os.makedirs(target_dir, exist_ok=True)
    suffix = f"_{act_name.replace(' ', '_')}" if act_name else ""
    pdf_out = target_dir / f"total_loss_curriculum{suffix}.pdf"
    plt.savefig(str(pdf_out), format="pdf", dpi=300, bbox_inches="tight")
    print(f"  [PDF] Sauvegardé -> '{pdf_out}'")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    return str(pdf_out)


def plot_spatial_l2_error_all(
    nh,
    nm,
    title_prefix: str = "",
    verbose: bool = True,
    save_pdf: bool = True,
    show_plot: bool = False,
    act_name: str = "",
    out_dir=None,
) -> dict:
    """
    Plot 3 : Trace l'erreur relative spatiale (%) pour T (à gauche) et phi (à droite)
    sur tous les pas de temps de REF_PROFILES_ALL, affiche et retourne les erreurs
    globales (norme L2 relative globale et moyenne des erreurs relatives en %).
    """
    LBL_SIZE = 26
    TICK_SIZE = 22
    TITLE_SIZE = 30

    nh.eval()
    nm.eval()

    styles = [
        {"color": "blue", "marker": "o"},
        {"color": "red",  "marker": "s"},
        {"color": "lime", "marker": "^"},
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 7))

    all_err_T, all_err_phi = [], []
    all_T_pred, all_T_ref = [], []
    all_phi_pred, all_phi_ref = [], []
    x_common = None
    metrics = {"par_profil": {}}

    with torch.no_grad():
        for (name, (t_days, _)), st in zip(REF_PROFILES_ALL.items(), styles):
            if name not in REF_DATA_ALL:
                continue

            ref = REF_DATA_ALL[name]
            x_ref, T_ref_p, phi_ref = ref[:, 0], ref[:, 1], ref[:, 2]

            x_star = to_x_star_coord(x_ref)
            t_star = t_days / T_MAX_DAYS

            X = np.column_stack([x_star, np.full_like(x_star, t_star)])
            X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)

            T_pred = nh(X_t)[:, 0:1] * float(delta_T) + float(T_min) - 273.15
            if T_IS_KELVIN:
                T_pred = T_pred - 273.15
            phi_pred = nm(X_t)[:, 0:1]

            T_pred = T_pred.cpu().numpy().ravel()
            phi_pred = phi_pred.cpu().numpy().ravel()

            all_T_pred.extend(T_pred)
            all_T_ref.extend(T_ref_p)
            all_phi_pred.extend(phi_pred)
            all_phi_ref.extend(phi_ref)

            err_rel_T = (np.abs(T_pred - T_ref_p) / (np.abs(T_ref_p) + 1e-12)) * 100.0
            err_rel_phi = (np.abs(phi_pred - phi_ref) / (np.abs(phi_ref) + 1e-12)) * 100.0

            l2_T_prof = float(np.linalg.norm(T_pred - T_ref_p) / (np.linalg.norm(T_ref_p) + 1e-12))
            l2_phi_prof = float(np.linalg.norm(phi_pred - phi_ref) / (np.linalg.norm(phi_ref) + 1e-12))

            metrics["par_profil"][name] = {
                "l2_rel_T": l2_T_prof,
                "l2_rel_phi": l2_phi_prof,
                "mean_err_T_%": float(np.mean(err_rel_T)),
                "mean_err_phi_%": float(np.mean(err_rel_phi)),
            }

            if x_common is None:
                x_common = x_ref
                all_err_T.append(err_rel_T)
                all_err_phi.append(err_rel_phi)
            else:
                all_err_T.append(np.interp(x_common, x_ref, err_rel_T))
                all_err_phi.append(np.interp(x_common, x_ref, err_rel_phi))

            markevery = max(1, len(x_ref) // 15)

            ax1.plot(
                x_ref, err_rel_T,
                linestyle="-", color=st["color"],
                linewidth=3, markersize=8, markevery=markevery,
                label=f"D={int(t_days)}"
            )
            ax2.plot(
                x_ref, err_rel_phi,
                linestyle="-", color=st["color"],
                linewidth=3, markersize=8, markevery=markevery,
                label=f"D={int(t_days)}"
            )

    all_T_pred, all_T_ref = np.array(all_T_pred), np.array(all_T_ref)
    all_phi_pred, all_phi_ref = np.array(all_phi_pred), np.array(all_phi_ref)

    global_l2_T = float(np.linalg.norm(all_T_pred - all_T_ref) / (np.linalg.norm(all_T_ref) + 1e-12))
    global_l2_phi = float(np.linalg.norm(all_phi_pred - all_phi_ref) / (np.linalg.norm(all_phi_ref) + 1e-12))

    mean_err_T = np.mean(all_err_T, axis=0)
    mean_err_phi = np.mean(all_err_phi, axis=0)

    global_mean_T_pct = float(np.mean(mean_err_T))
    global_mean_phi_pct = float(np.mean(mean_err_phi))

    metrics["global_l2_T"] = global_l2_T
    metrics["global_l2_phi"] = global_l2_phi
    metrics["global_mean_T_%"] = global_mean_T_pct
    metrics["global_mean_phi_%"] = global_mean_phi_pct

    if verbose:
        print(f"\n{'Profil':<10} | {'L2_T_rel':<12} | {'L2_phi_rel':<12}")
        print("-" * 40)
        for name, m in metrics["par_profil"].items():
            print(f"{name:<10} | {m['l2_rel_T']:<12.4e} | {m['l2_rel_phi']:<12.4e}")
        print("-" * 40)
        print(f"Global L2_T   : {global_l2_T:.4e}  (Moyenne courbe l2 mean T   : {global_mean_T_pct:.4f} %)")
        print(f"Global L2_phi : {global_l2_phi:.4e}  (Moyenne courbe l2 mean phi : {global_mean_phi_pct:.4f} %)")

    if all_err_T and all_err_phi and x_common is not None:
        markevery = max(1, len(x_common) // 15)

        ax1.plot(
            x_common, mean_err_T,
            linestyle="--", color="black",
            linewidth=3, markersize=8, markevery=markevery,
            label=f"l2 mean ({global_mean_T_pct:.2f}%)"
        )
        ax2.plot(
            x_common, mean_err_phi,
            linestyle="--", color="black",
            linewidth=3, markersize=8, markevery=markevery,
            label=f"l2 mean ({global_mean_phi_pct:.2f}%)"
        )

    ax1.axvline(0.1, color="gray", linestyle=":", linewidth=2.5)
    ax2.axvline(0.1, color="gray", linestyle=":", linewidth=2.5)

    for ax in (ax1, ax2):
        ax.set_xlabel("Position x [m]", fontsize=LBL_SIZE, labelpad=10)
        ax.set_ylabel("l2 error [%]", fontsize=LBL_SIZE, labelpad=10)
        ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE)
        ax.grid(True, linestyle="-", alpha=0.6)

    if title_prefix:
        fig.suptitle(title_prefix, fontsize=TITLE_SIZE, fontweight="bold", y=1.02)

    handles, labels = ax1.get_legend_handles_labels()
    labels[-1] = "l2 mean"
    fig.legend(
        handles, labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=len(labels),
        fontsize=20,
        frameon=False,
        handlelength=3.0,
        columnspacing=2.5
    )

    plt.tight_layout(rect=[0, 0.08, 1, 1])

    if save_pdf:
        target_dir = Path(out_dir) if out_dir is not None else BASE_DIR
        os.makedirs(target_dir, exist_ok=True)
        act_suffix = f"_{act_name.replace(' ', '_')}" if act_name else ""
        out_pdf = target_dir / f"erreur_L2_spatiale_PINN{act_suffix}.pdf"
        plt.savefig(
            str(out_pdf),
            format="pdf",
            dpi=300,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
            edgecolor="none",
        )
        print(f"  [PDF] Sauvegardé -> '{out_pdf}'")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    nh.train()
    nm.train()
    return metrics


def plot_profiles_and_spatial_from_excel(
    excel_file: str,
    act_name: str = "",
    out_dir=None,
) -> None:
    """
    Régénère Plot 1 (comparaison_pinn_<X>_days_<act>.pdf) et Plot 3
    (erreur_L2_spatiale_PINN_<act>.pdf) à partir du fichier Excel sauvegardé.
    """
    LBL_SIZE = 28
    TICK_SIZE = 22
    target_dir = Path(out_dir) if out_dir is not None else BASE_DIR
    os.makedirs(target_dir, exist_ok=True)
    act_suffix = f"_{act_name.replace(' ', '_')}" if act_name else ""

    time_colors = {30: "blue", 180: "red", 365: "lime"}
    styles = [
        {"color": "blue", "marker": "o"},
        {"color": "red",  "marker": "s"},
        {"color": "lime", "marker": "^"},
    ]

    all_err_T, all_err_phi = [], []
    x_common = None
    fig_err, (ax_e1, ax_e2) = plt.subplots(1, 2, figsize=(20, 7))

    for (t_int, st) in zip((30, 180, 365), styles):
        sheet = f"{t_int}_days"
        try:
            df = pd.read_excel(excel_file, sheet_name=sheet)
        except Exception:
            continue

        x = df["x [m]"].to_numpy()
        T_ref_p = df["T_Ref [°C]"].to_numpy()
        T_pr = df["T_PINN [°C]"].to_numpy()
        phi_ref = df["phi_Ref [-]"].to_numpy()
        phi_pr = df["phi_PINN [-]"].to_numpy()

        # --- Plot 1 par pas de temps ---
        col = time_colors[t_int]
        label_days = f"{t_int} days"
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 7))

        ax1.plot(x, T_pr, "-", color=col, linewidth=3.5, label=f"PINN {label_days}")
        ax1.plot(x, T_ref_p, "--", color="black", linewidth=3.0, label=f"Ref {label_days}")
        ax1.axvline(0.1, color="gray", linestyle=":", linewidth=2.5)
        ax1.set_xlabel("x [m]", fontsize=LBL_SIZE, labelpad=12)
        ax1.set_ylabel("T [°C]", fontsize=LBL_SIZE, labelpad=12)
        ax1.minorticks_off()
        ax1.tick_params(axis="both", which="major", labelsize=TICK_SIZE, length=8, pad=8)
        ax1.grid(True, linestyle="-", alpha=0.7)

        ax2.plot(x, phi_pr, "-", color=col, linewidth=3.5, label=f"PINN {label_days}")
        ax2.plot(x, phi_ref, "--", color="black", linewidth=3.0, label=f"Ref {label_days}")
        ax2.axvline(0.1, color="gray", linestyle=":", linewidth=2.5)
        ax2.set_xlabel("x [m]", fontsize=LBL_SIZE, labelpad=12)
        ax2.set_ylabel("φ [-]", fontsize=LBL_SIZE, labelpad=12)
        ax2.minorticks_off()
        ax2.tick_params(axis="both", which="major", labelsize=TICK_SIZE, length=8, pad=8)
        ax2.grid(True, linestyle="-", alpha=0.7)

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(
            handles, labels,
            loc="lower center", bbox_to_anchor=(0.5, 0.01),
            ncol=2, fontsize=20, frameon=False, handlelength=2.8, columnspacing=2.5,
        )
        plt.tight_layout(rect=[0, 0.09, 1, 1])
        out_pdf1 = target_dir / f"comparaison_pinn_{t_int}_days{act_suffix}.pdf"
        plt.savefig(str(out_pdf1), format="pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  [PDF] Sauvegardé -> '{out_pdf1}'")

        # --- Accumulation Plot 3 ---
        err_rel_T = (np.abs(T_pr - T_ref_p) / (np.abs(T_ref_p) + 1e-12)) * 100.0
        err_rel_phi = (np.abs(phi_pr - phi_ref) / (np.abs(phi_ref) + 1e-12)) * 100.0

        if x_common is None:
            x_common = x
            all_err_T.append(err_rel_T)
            all_err_phi.append(err_rel_phi)
        else:
            all_err_T.append(np.interp(x_common, x, err_rel_T))
            all_err_phi.append(np.interp(x_common, x, err_rel_phi))

        markevery = max(1, len(x) // 15)
        ax_e1.plot(x, err_rel_T, linestyle="-", color=st["color"], linewidth=3, markersize=8, markevery=markevery, label=f"D={t_int}")
        ax_e2.plot(x, err_rel_phi, linestyle="-", color=st["color"], linewidth=3, markersize=8, markevery=markevery, label=f"D={t_int}")

    if all_err_T and all_err_phi and x_common is not None:
        mean_err_T = np.mean(all_err_T, axis=0)
        mean_err_phi = np.mean(all_err_phi, axis=0)
        markevery = max(1, len(x_common) // 15)
        ax_e1.plot(x_common, mean_err_T, linestyle="--", color="black", linewidth=3, markersize=8, markevery=markevery, label="l2 mean")
        ax_e2.plot(x_common, mean_err_phi, linestyle="--", color="black", linewidth=3, markersize=8, markevery=markevery, label="l2 mean")

        ax_e1.axvline(0.1, color="gray", linestyle=":", linewidth=2.5)
        ax_e2.axvline(0.1, color="gray", linestyle=":", linewidth=2.5)
        for ax in (ax_e1, ax_e2):
            ax.set_xlabel("Position x [m]", fontsize=26, labelpad=10)
            ax.set_ylabel("l2 error [%]", fontsize=26, labelpad=10)
            ax.tick_params(axis="both", which="major", labelsize=22)
            ax.grid(True, linestyle="-", alpha=0.6)

        handles, labels = ax_e1.get_legend_handles_labels()
        fig_err.legend(
            handles, labels,
            loc="lower center", bbox_to_anchor=(0.5, 0.03),
            ncol=len(labels), fontsize=20, frameon=False, handlelength=3.0, columnspacing=2.5,
        )
        plt.tight_layout(rect=[0, 0.08, 1, 1])
        out_pdf3 = target_dir / f"erreur_L2_spatiale_PINN{act_suffix}.pdf"
        plt.savefig(str(out_pdf3), format="pdf", dpi=300, bbox_inches="tight")
        print(f"  [PDF] Sauvegardé -> '{out_pdf3}'")
    plt.close(fig_err)


# ==============================================================================
# 15. Utilitaires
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
