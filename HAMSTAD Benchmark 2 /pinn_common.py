"""
pinn_common.py
==============
Code commun importé par run_one_combo.py (jamais par benchmark_master.py) :
constantes physiques, normalisation, domaine, EDP et conditions aux limites,
callback ReLoBRaLo, solution analytique, solveur FEM, évaluation L2,
sauvegarde Excel (.xlsx) et génération des 3 graphiques PDF depuis les fichiers Excel.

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
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import RegularGridInterpolator
import torch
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
# 2. Constantes, paramètres physiques et normalisation
# ==============================================================================
L_phys = 0.2                    # Largeur du mur en mètres
t_max_h = 1000.0                # Temps max (heures)
t_max_phys = t_max_h * 3600.0   # Temps max (secondes)
W_ref = 84.769                  # Teneur en eau de référence [kg/m³] (teneur initiale)

w0 = 84.769                     # Humidité initiale [kg/m³]
we = 19.536                     # Humidité à gauche (x = 0) [kg/m³]
wi = 30.506                     # Humidité à droite (x = L) [kg/m³]

Dm = 6e-10                      # Diffusivité massique [m²/s]
Dw_norm = Dm * t_max_phys / (L_phys ** 2)  # Diffusivité de l'eau normalisée

w0_n = 1.0                      # Valeur initiale normalisée
w_left_n = we / W_ref           # Valeur limite gauche normalisée
w_right_n = wi / W_ref          # Valeur limite droite normalisée

temps_coupe = [100, 300, 700, 1000]
couleurs = ["blue", "red", "lime", "black"]


def w_to_phys(w_pred_norm):
    """Convertit la sortie normalisée du réseau en valeur physique w(x, t) en kg/m³."""
    return w_pred_norm * W_ref


# ==============================================================================
# 3. Domaine, EDP et conditions aux limites
# ==============================================================================
geom = dde.geometry.Interval(0, 1)
timedomain = dde.geometry.TimeDomain(0, 1)
geomtime = dde.geometry.GeometryXTime(geom, timedomain)


def pde(x, w):
    """EDP de diffusion 1D adimensionnée : dw/dt - Dw_norm * d²w/dx² = 0."""
    dw_dt = dde.grad.jacobian(w, x, i=0, j=1)
    dw_xx = dde.grad.hessian(w, x, i=0, j=0)
    return dw_dt - Dw_norm * dw_xx


ic = dde.icbc.IC(geomtime, lambda x: w0_n, lambda _, on: on)
bc_l = dde.icbc.DirichletBC(geomtime, lambda x: w_left_n,
                            lambda x, on: on and np.isclose(x[0], 0))
bc_r = dde.icbc.DirichletBC(geomtime, lambda x: w_right_n,
                            lambda x, on: on and np.isclose(x[0], 1))


# ==============================================================================
# 4. Callback ReLoBRaLo (poids adaptatifs)
# ==============================================================================
class ReLoBRaLoCallback(dde.callbacks.Callback):
    """
    Implémentation fidèle à l'Équation (11) de Bischof & Kraus (2025) :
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


# ==============================================================================
# 5. Solutions de référence (Analytique et FEM) & évaluation L2
# ==============================================================================
def w_analytique(x_phys, t_sec, N=50):
    """Calcule la solution analytique exacte pour un vecteur x_phys (m) à t_sec (s)."""
    w_lin = we + (wi - we) / L_phys * x_phys
    v = np.zeros_like(x_phys, dtype=np.float64)
    for n in range(1, N + 1):
        Bn = 2.0 * (
            (w0 - we) / (n * np.pi) * (1.0 - np.cos(n * np.pi))
            + (wi - we) / (n * np.pi) * np.cos(n * np.pi)
        )
        v += Bn * np.sin(n * np.pi * x_phys / L_phys) * np.exp(-Dm * (n * np.pi / L_phys) ** 2 * t_sec)
    return w_lin + v


def solve_fem_reference(nx=1001, dt=360.0, save_every=10):
    """Résout le problème 1D par éléments finis P1 + Euler implicite."""
    x_fem = np.linspace(0, L_phys, nx)
    nel = nx - 1
    h = L_phys / nel

    Me = (h / 6.0) * np.array([[2, 1], [1, 2]])
    Ke = (Dm / h) * np.array([[1, -1], [-1, 1]])

    M = sp.lil_matrix((nx, nx))
    K = sp.lil_matrix((nx, nx))
    for e in range(nel):
        idx_e = [e, e + 1]
        for a in range(2):
            for b in range(2):
                M[idx_e[a], idx_e[b]] += Me[a, b]
                K[idx_e[a], idx_e[b]] += Ke[a, b]
    M = M.tocsr()
    K = K.tocsr()

    nsteps = int(round(t_max_phys / dt))
    A = (M + dt * K).tolil()
    A[0, :] = 0; A[0, 0] = 1
    A[-1, :] = 0; A[-1, -1] = 1
    A = A.tocsr()
    A_lu = spla.splu(A.tocsc())

    w = w0 * np.ones(nx)
    w[0] = we
    w[-1] = wi

    t_fem_h_list = [0.0]
    W_fem_list = [w.copy()]

    for n in range(1, nsteps + 1):
        b = M.dot(w)
        b[0] = we
        b[-1] = wi
        w = A_lu.solve(b)
        if n % save_every == 0:
            t_fem_h_list.append(n * dt / 3600.0)
            W_fem_list.append(w.copy())

    return x_fem, np.array(t_fem_h_list), np.array(W_fem_list)


def finite_or_inf(v: float) -> float:
    v = float(v)
    return v if np.isfinite(v) else float("inf")


def compute_predictions_and_l2(model, fem_interp=None) -> dict:
    """
    Calcule l'erreur L2 relative globale (%) sur la grille espace-temps 1001 x 200
    et les profils aux temps de coupe (100h, 300h, 700h, 1000h) :
    - x_phys [m]
    - w_Analytique [kg/m3]
    - w_FEM [kg/m3]
    - w_PINN [kg/m3]
    - Erreur_L2_Spatiale (fraction relative : |w_Analytique - w_PINN| / (|w_Analytique| + 1e-12))
    - l2_cuts_pct : dictionnaire {t_h: L2 relative (%) sur la coupe}
    """
    nx_eval, nt_eval = 1001, 200
    x_norm_grid = np.linspace(0, 1, nx_eval)
    t_norm_grid = np.linspace(0.01, 1, nt_eval)  # évite t=0 strict pour la série de Fourier

    X_n, T_n = np.meshgrid(x_norm_grid, t_norm_grid)
    XT_norm = np.column_stack((X_n.ravel(), T_n.ravel()))

    w_pred_norm = model.predict(XT_norm)
    x_phys_grid = x_norm_grid * L_phys

    if not np.all(np.isfinite(w_pred_norm)):
        return {
            "l2_error_pct": float("inf"),
            "l2_error_fem_pct": float("inf"),
            "x_phys_grid": x_phys_grid,
            "cuts": {},
            "l2_cuts_pct": {t_h: float("inf") for t_h in temps_coupe},
        }

    w_pred_phys = w_to_phys(w_pred_norm).reshape(nt_eval, nx_eval)

    t_phys_grid = t_norm_grid * t_max_phys
    W_exact_phys = np.zeros((nt_eval, nx_eval))
    for i, t_s in enumerate(t_phys_grid):
        W_exact_phys[i, :] = w_analytique(x_phys_grid, t_s)

    l2_error = finite_or_inf(
        dde.metrics.l2_relative_error(W_exact_phys.ravel(), w_pred_phys.ravel()) * 100.0
    )

    l2_fem = float("nan")
    if fem_interp is not None:
        T_h_grid = t_norm_grid * t_max_h
        X_p, T_h = np.meshgrid(x_phys_grid, T_h_grid)
        W_fem_eval = fem_interp(np.column_stack((T_h.ravel(), X_p.ravel()))).reshape(nt_eval, nx_eval)
        l2_fem = finite_or_inf(
            dde.metrics.l2_relative_error(W_fem_eval.ravel(), w_pred_phys.ravel()) * 100.0
        )

    cuts = {}
    l2_cuts_pct = {}
    for t_h in temps_coupe:
        t_c_s = t_h * 3600.0
        t_c_norm = t_h / t_max_h

        w_ex = w_analytique(x_phys_grid, t_c_s)
        xt_cut = np.column_stack((x_norm_grid, np.full_like(x_norm_grid, t_c_norm)))
        w_pinn = w_to_phys(model.predict(xt_cut)).ravel()

        if fem_interp is not None:
            w_fem_cut = fem_interp(np.column_stack((np.full_like(x_phys_grid, float(t_h)), x_phys_grid))).ravel()
        else:
            w_fem_cut = np.full_like(x_phys_grid, np.nan)

        err_l2_spatiale = np.abs(w_ex - w_pinn) / (np.abs(w_ex) + 1e-12)
        denom = np.linalg.norm(w_ex)
        l2_cut_val = float(100.0 * np.linalg.norm(w_pinn - w_ex) / denom) if denom > 0 else float("inf")
        l2_cuts_pct[t_h] = finite_or_inf(l2_cut_val)

        cuts[t_h] = {
            "x_phys [m]": x_phys_grid,
            "w_Analytique [kg/m3]": w_ex,
            "w_FEM [kg/m3]": w_fem_cut,
            "w_PINN [kg/m3]": w_pinn,
            "Erreur_L2_Spatiale": err_l2_spatiale,
        }

    return {
        "l2_error_pct": l2_error,
        "l2_error_fem_pct": l2_fem,
        "x_phys_grid": x_phys_grid,
        "cuts": cuts,
        "l2_cuts_pct": l2_cuts_pct,
    }


def save_results_to_excel(pred_dict: dict, excel_path: str) -> None:
    """
    Sauvegarde les coupes spatiales dans un fichier Excel multi-feuilles
    (`Resume`, `Coupe_t_100h`, `Coupe_t_300h`, `Coupe_t_700h`, `Coupe_t_1000h`).
    """
    os.makedirs(os.path.dirname(os.path.abspath(excel_path)), exist_ok=True)
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        summary_row = {}
        for t_h in temps_coupe:
            summary_row[f"L2_{t_h}h [%]"] = pred_dict.get("l2_cuts_pct", {}).get(t_h, float("nan"))
        summary_row["L2_Relative_Error_Globale_Pct"] = pred_dict["l2_error_pct"]
        summary_row["L2_Relative_Error_FEM_Pct"] = pred_dict["l2_error_fem_pct"]

        summary_df = pd.DataFrame([summary_row])
        summary_df.to_excel(writer, sheet_name="Resume", index=False)

        for t_h, cols_dict in pred_dict["cuts"].items():
            sheet_name = f"Coupe_t_{t_h}h"
            df_cut = pd.DataFrame(cols_dict)
            df_cut.to_excel(writer, sheet_name=sheet_name, index=False)


def save_loss_history_to_excel(model, excel_path: str) -> None:
    """
    Sauvegarde l'historique des pertes DeepXDE (Adam + L-BFGS) dans un fichier Excel
    avec les colonnes attendues par `plot_loss_history_from_excel` :
    Iterations, PDE (Domain), IC (t = 0), BC Left (x = 0), BC Right (x = L), Total Loss.
    """
    os.makedirs(os.path.dirname(os.path.abspath(excel_path)), exist_ok=True)
    steps = np.asarray(model.losshistory.steps, dtype=np.int64)
    loss_train = np.asarray(model.losshistory.loss_train, dtype=np.float64)

    loss_labels = ["PDE (Domain)", "IC (t = 0)", "BC Left (x = 0)", "BC Right (x = L)"]
    data_dict = {"Iterations": steps}
    for j, lbl in enumerate(loss_labels):
        if loss_train.ndim == 2 and loss_train.shape[1] > j:
            data_dict[lbl] = loss_train[:, j]

    if loss_train.ndim == 2:
        data_dict["Total Loss"] = np.sum(loss_train, axis=1)
    else:
        data_dict["Total Loss"] = loss_train

    df_loss = pd.DataFrame(data_dict)
    df_loss.to_excel(excel_path, index=False)


# ==============================================================================
# 6. Les 3 fonctions de tracé PDF depuis les fichiers Excel sauvegardés
# ==============================================================================
def plot_loss_history_from_excel(excel_path, act_name="gelu", transition_step=10000,
                                 show_plot=False, out_dir=None):
    """Graphique 3 : Affichage de l'évolution des Losses depuis le fichier Excel."""
    df = pd.read_excel(excel_path)
    steps = df["Iterations"].to_numpy()

    fig, ax = plt.subplots()
    loss_labels = ["PDE (Domain)", "IC (t = 0)", "BC Left (x = 0)", "BC Right (x = L)"]
    loss_colors = ["blue", "red", "lime", "orange"]

    # --- 1. Tracé des composantes de la Loss ---
    for lbl, col in zip(loss_labels, loss_colors):
        if lbl in df.columns:
            ax.plot(steps, df[lbl].to_numpy(), "-", color=col, linewidth=2.5, alpha=0.85, label=lbl)

    # Tracé de la Total Loss
    if "Total Loss" in df.columns:
        total_loss = df["Total Loss"].to_numpy()
    else:
        cols_present = [c for c in loss_labels if c in df.columns]
        total_loss = df[cols_present].sum(axis=1).to_numpy()

    ax.plot(steps, total_loss, "--", color="black", linewidth=3.5, label="Total Loss")

    # Ajout de la ligne verticale pour le passage à L-BFGS
    if transition_step is not None and len(steps) > 0 and steps[-1] > transition_step:
        ax.axvline(
            x=transition_step,
            color="black",
            linestyle=":",
            linewidth=3.0,
            label="Switch Opt."
        )
        # Calcul du milieu de chaque zone en X
        x_max = steps[-1]
        x_adam = transition_step / 2.0
        x_lbfgs = (transition_step + x_max) / 2.0

        # Placement en bas (y = 0.04 en hauteur relative de l'axe)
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

    # Paramètres d'affichage du graphique
    ax.set_yscale("log")
    ax.set_xlabel("Iterations", fontsize=LBL_SIZE, labelpad=12)
    ax.set_ylabel("Loss", fontsize=LBL_SIZE, labelpad=12)
    ax.grid(True, linestyle="-", alpha=0.7)

    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE, length=8, pad=8)
    ax.set_xlim(left=0, right=steps[-1])

    ax.legend(
        fontsize=15,
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.5
    )
    plt.tight_layout()

    suffix = f"_{act_name.replace(' ', '_')}" if act_name else ""
    target_dir = Path(out_dir) if out_dir is not None else BASE_DIR
    os.makedirs(target_dir, exist_ok=True)
    out_pdf = target_dir / f"historique_losses{suffix}.pdf"

    plt.savefig(
        str(out_pdf),
        format="pdf", dpi=300, bbox_inches="tight",
        facecolor=fig.get_facecolor(), edgecolor="none"
    )

    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    return str(out_pdf)


def plot_spatial_l2_error_from_excel(excel_path, act_name="gelu",
                                     show_plot=False, out_dir=None):
    """Graphique 2 : Erreur relative L2 en fonction de l'espace x depuis le fichier Excel."""
    fig, ax = plt.subplots()

    for t_h, col in zip(temps_coupe, couleurs):
        sheet_name = f"Coupe_t_{t_h}h"
        df = pd.read_excel(excel_path, sheet_name=sheet_name)

        x_phys_grid = df["x_phys [m]"].to_numpy()
        # Conversion en pourcentage [%] depuis la colonne déjà présente dans Excel
        l2_err_x = df["Erreur_L2_Spatiale"].to_numpy() * 100

        ax.plot(
            x_phys_grid, l2_err_x, "-", color=col, linewidth=3,
            label=rf"$t$ = {t_h} h"
        )

    ax.set_yscale("log")
    ax.set_xlabel("Position x [m]", fontsize=LBL_SIZE, labelpad=12)
    ax.set_ylabel(r"$L^2$ error [%]", fontsize=LBL_SIZE, labelpad=12)
    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE, length=8, pad=8)
    ax.grid(True, linestyle="-", alpha=0.7)
    ax.set_xlim(0, L_phys)

    ax.legend(
        fontsize=15,
        loc="best",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.5
    )
    plt.tight_layout()

    suffix = f"_{act_name.replace(' ', '_')}" if act_name else ""
    target_dir = Path(out_dir) if out_dir is not None else BASE_DIR
    os.makedirs(target_dir, exist_ok=True)
    out_pdf = target_dir / f"erreur_L2_spatiale{suffix}.pdf"

    plt.savefig(
        str(out_pdf),
        format="pdf", dpi=300, bbox_inches="tight",
        facecolor=fig.get_facecolor(), edgecolor="none"
    )
    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    return str(out_pdf)


def plot_comparison_anal_fem_pinn_from_excel(excel_path, act_name="gelu",
                                             show_plot=False, out_dir=None):
    """Graphique 1 : Comparaison Analytique + FEM + PINN à temps fixes depuis le fichier Excel."""
    fig, ax = plt.subplots()

    table_data = []

    for t_h, col in zip(temps_coupe, couleurs):
        sheet_name = f"Coupe_t_{t_h}h"
        df = pd.read_excel(excel_path, sheet_name=sheet_name)

        x_fem = df["x_phys [m]"].to_numpy()
        W_anal_coupe = df["w_Analytique [kg/m3]"].to_numpy()
        W_pinn_on_fem = df["w_PINN [kg/m3]"].to_numpy()

        mse_pinn = np.mean((W_pinn_on_fem - W_anal_coupe) ** 2)
        l2_pinn_rel = np.linalg.norm(W_pinn_on_fem - W_anal_coupe) / (np.linalg.norm(W_anal_coupe) + 1e-12)

        table_data.append([
            f"{t_h}",
            f"{mse_pinn:.2e}",
            f"{l2_pinn_rel:.2e}"
        ])

        # Tracé des courbes sur le graphique
        ax.plot(x_fem, W_anal_coupe, "-", color=col, linewidth=3, label=rf"Analytical $t$ = {t_h} h")
        ax.plot(x_fem, W_pinn_on_fem, "o", markevery=(10, 20), color=col, linewidth=3, label=rf"PINN $t$ = {t_h} h")

    ax.set_xlabel("Position x [m]", fontsize=LBL_SIZE, labelpad=12)
    ax.set_ylabel("w [kg/m³]", fontsize=LBL_SIZE, labelpad=12)
    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE, length=8, pad=8)
    ax.set_xlim(0, L_phys)
    ax.grid(True, linestyle="-", alpha=0.7)

    ax.legend(
        fontsize=14,
        loc="lower center",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.5,
        ncol=2
    )

    # --- Affichage du tableau uniquement dans la console ---
    print(f"\n--- Métriques comparatives (Activation: {act_name}) ---")
    header_str = f"{'t [h]':<8} | {'MSE_PINN':<12} | {'L2_PINN_rel':<12}"
    print(header_str)
    print("-" * len(header_str))
    for row in table_data:
        print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<12} ")

    plt.tight_layout()

    suffix = f"_{act_name.replace(' ', '_')}" if act_name else ""
    target_dir = Path(out_dir) if out_dir is not None else BASE_DIR
    os.makedirs(target_dir, exist_ok=True)
    out_pdf = target_dir / f"comparaison_analytique_fem_pinn{suffix}.pdf"

    plt.savefig(
        str(out_pdf),
        format="pdf", dpi=300, bbox_inches="tight",
        facecolor=fig.get_facecolor(), edgecolor="none"
    )
    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    return str(out_pdf)


# ==============================================================================
# 7. Filtre médian (top-3 partagé entre sous-processus via un JSON)
# ==============================================================================
TOP_K = 3


def check_median_filter(top_per_stage: dict, stage_key: str, score: float,
                        act: str, use_filter: bool = True):
    """
    Décide si l'activation poursuit vers L-BFGS après Adam.

    - Tant que le top-3 n'est pas plein : l'activation passe.
    - Ensuite : elle passe seulement si son score (L2 %) <= 1.25 * médiane du top-3.
    - Le score (s'il est fini) est ensuite inséré dans le top-3.

    Retourne (continuer: bool, mediane_avant_insertion: float | None).
    """
    top = top_per_stage.setdefault(stage_key, [])
    scores = sorted(e["l2_error_pct"] for e in top)
    median = float(np.median(scores)) if len(scores) >= TOP_K else None

    keep_going = True
    if not np.isfinite(score):
        keep_going = False
    elif use_filter and median is not None and score > 1.25 * median:
        keep_going = False

    if np.isfinite(score):
        top.append({"activation": act, "l2_error_pct": float(score)})
        top.sort(key=lambda e: e["l2_error_pct"])
        del top[TOP_K:]
    return keep_going, median


# ==============================================================================
# 8. Utilitaires (JSON atomique, mémoire)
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
