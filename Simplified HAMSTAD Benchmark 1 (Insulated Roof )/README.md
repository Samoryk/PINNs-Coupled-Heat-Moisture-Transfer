# Activation Function Benchmark for PINNs — Coupled Thermo-Hygrometric Bilayer Wall

This project implements a complete, modular, and reproducible benchmark of coupled **Physics-Informed Neural Networks (PINNs)** (`net_heat` and `net_mass`) for solving simultaneous **heat and moisture** transfer in a **bilayer wall** (Material A + Material B, total thickness $L_{\text{tot}} = 0.15\text{ m}$: $A_L = 0.10\text{ m}$ and $B_L = 0.05\text{ m}$) with a **temporal curriculum** over $t_{\max} = 365\text{ days}$.

The framework evaluates **36 combinations** of activation functions (6 activations for the thermal network × 6 activations for the moisture network) with dynamic loss balancing (**ReLoBRaLo**), residual-based adaptive refinement (**RAR**), and per-phase median filtering.

---

## Physical Model, Formulation & Reference Data

The nondimensionalized spatial domain $x^* \in [0, 1]$ represents a bilayer wall of total thickness $L_{\text{tot}} = A_L + B_L = 0.15\text{ m}$ (interface at $x_{\text{int}} = A_L / L_{\text{tot}}$), simulated over a normalized time horizon $t^* \in [0, 1]$ corresponding to $365\text{ days}$ (base $t_{\text{max}}$ set to $30\text{ days}$ in the dimensionless numbers, then scaled to $365\text{ days}$).

### Coupled Architecture & Zones
- **Zone-wise Heaviside networks (`MultiOutputHeavisideNet`):** One sub-network per material (`net_A` and `net_B`, architecture `[2, 64, 64, 64, 64, 3]`) combined according to position relative to the interface $x_{\text{int}}$:
  - `net_heat`: predicts $(T^*, q_{\text{cond}}, q_{\text{vap}})$.
  - `net_mass`: predicts $(\varphi, J_{\text{liq}}, J_{\text{vap}})$ with out-of-bounds penalization and continuity conditions (vapor pressure $P_v$, fluxes) as well as total flux conditions at the interface and boundaries.
- **Properties & conditions:**
  - **Material A:** $\rho_0 c_0 = 1.824 \times 10^6$, $A_L = 0.1\text{ m}$, $A_h = 25$, sorption curve $w(\varphi)$, effective thermal conductivity, liquid diffusivity $D_w(w)$, and vapor permeability $\delta_p(w)$.
  - **Material B:** $\rho_0 c_0 = 0.0739 \times 10^6$, $B_L = 0.05\text{ m}$, $B_\beta = 2 \times 10^{-8}$, $B_h = 7$, zero liquid diffusivity ($B_{D_w} = 0$).
  - **Boundary & initial conditions:** $T_e = 30^\circ\text{C}$ ($303.15\text{ K}$), $T_i = 20^\circ\text{C}$ ($293.15\text{ K}$), $\varphi_i = 0.5$.

### Reference Files (`MonUniv_Profil_*.txt`)
Evaluation of $L^2$ errors and profile exports rely on **3 text files** placed in the project root (`BASE_DIR`):

| Reference File | Physical Horizon | Dimensionless Time $t^*$ | Usage |
| :--- | :--- | :--- | :--- |
| `MonUniv_Profil_1mois.txt` | $30\text{ days}$ | $30 / 365$ | Phase 1 evaluation, $L^2$ metrics, Excel (`30_days`) & plots |
| `MonUniv_Profil_6mois.txt` | $180\text{ days}$ | $180 / 365$ | Phase 2 evaluation, $L^2$ metrics, Excel (`180_days`) & plots |
| `MonUniv_Profil_1an.txt` | $365\text{ days}$ | $1.0$ | Phase 3 / final evaluation, $L^2$ metrics, Excel (`365_days`) & plots |

> **Expected format:** Each `MonUniv_Profil_Xmois.txt` / `MonUniv_Profil_1an.txt` file is read via `np.loadtxt(..., comments="#")` and contains at least 3 columns: `x` (`[m]`), `T` (`[°C]`), and `phi` (`[-]`). If any of the 3 files is missing during training, `load_reference_data(strict=True)` raises a `FileNotFoundError`.

---

## Training Methodology

- **Grid of 36 activation combinations:**
  - Cartesian product `activations_heat × activations_mass` from: `tanh`, `swish`, `gelu`, `sin`, `LAAF-10 tanh`, `LAAF-10 swish` (with `("tanh", "tanh")` tested first).
- **Dynamic loss balancing:** **ReLoBRaLo** callback (`alpha=0.999`, `temperature=0.1`, `rho=0.9999`), reset at each curriculum phase transition.
- **3-phase temporal curriculum (Adam) + L-BFGS refinement:**
  1. **Phase 1 (`[0 -> 30d]`):** Alternating training of `nh` and `nm` with Adam (`lr_h = 1e-4`, `lr_m = 2e-4`) in blocks (`1000` iterations by default, `20000` iterations per phase by default) with adaptive anchor addition (`data_m.add_anchors`) every `4000` iterations.
  2. **Phase 2 (`[0 -> 180d]`):** Extends the active horizon to $180\text{ days}$.
  3. **Phase 3 (`[0 -> 365d]`):** Extends the active horizon to $365\text{ days}$.
  4. **Final phase (`L-BFGS`):** Refinement over the full domain `[0, 365d]` using the final ReLoBRaLo weights, with automatic restoration of end-of-Adam weights upon divergence (`NaN`/`Inf`).
- **Median filter (Top-6 per phase):** At the end of each Adam phase, the `l2_mean` score (average of mean relative errors on $T$ and $\varphi$ evaluated against the reference profiles) is compared against `1.25 × median` of the phase Top-6 (unless `--no_filter` is enabled).
- **Memory isolation & automatic resume:** `benchmark_master.py` does not import PyTorch and launches each pair in a dedicated subprocess (`run_one_combo.py`), freeing memory (MPS, CUDA, or CPU) after each combination and resuming automatically via `benchmark_results_all.json` and `top6_state.json`.

---

## Installation & Prerequisites

Install the required Python dependencies via:

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Run the full benchmark (with Excel export and PDF generation)
```bash
python benchmark_master.py --save --plot
```

### 2. Available command-line options (`benchmark_master.py`)

| Command | Description |
| :--- | :--- |
| `python benchmark_master.py` | Runs the full benchmark (`20000` Adam iterations per phase + L-BFGS) without Excel/PDF export. |
| `python benchmark_master.py --iters 200` | Quick test with `200` Adam iterations per phase. |
| `python benchmark_master.py --max_combos 3` | Limits execution to the first `N` combinations. |
| `python benchmark_master.py --no_filter` | Disables the Top-6 median filter (all combinations proceed to L-BFGS). |
| `python benchmark_master.py --save --plot` | Saves Excel workbooks in `results_data/` and generates PDF figures in `plots/`. |
| `python benchmark_master.py --plot_saved` | Regenerates PDF plots from `results_data/` without retraining. |
| `python benchmark_master.py --fresh` | Deletes previous state (`top6_state.json`, `benchmark_results_all.json`, `last_run_result.json`, `benchmark_summary.csv`) and the `results_data/` folder. |

### 3. Test a single combination manually
```bash
python run_one_combo.py --act_h tanh --act_m tanh --idx 1 --total 1 --no_filter --save --plot
```

---

## File Structure & Generated Results

- `benchmark_master.py`: Orchestrator for the 36 combinations, resume on interruption, writing `benchmark_results_all.json` / `benchmark_summary.csv`, and displaying the Top 5.
- `run_one_combo.py`: Coupled `(nh, nm)` training across the 3 curriculum phases + L-BFGS, median filtering, evaluation against reference profiles, and exports.
- `pinn_common.py`: Material A and B properties, normalization, `MultiOutputHeavisideNet`, `ReLoBRaLoCallback`, loading and $L^2$ evaluation on `MonUniv_Profil_1mois.txt`, `MonUniv_Profil_6mois.txt`, and `MonUniv_Profil_1an.txt`, Excel exports, and PDF plotting (`Agg` backend).
- `MonUniv_Profil_1mois.txt`, `MonUniv_Profil_6mois.txt`, `MonUniv_Profil_1an.txt`: Reference data at 30, 180, and 365 days.
- `requirements.txt`: List of required Python libraries.

### Generated outputs
- `benchmark_summary.csv` & `benchmark_results_all.json`: Results and metrics (`act_heat`, `act_mass`, `mean_curve_T`, `mean_curve_phi`, `l2_mean`, `l2_mean_adam`, `l2_T`, `l2_phi`, `total_loss`, `time_s`, `completed`, `phase_reached`, `status`, Excel paths).
- `top6_state.json` & `last_run_result.json`: Per-phase median filter state and result of the last executed subprocess.
- `results_data/Resultats_PINN_Heat-<act_h>_Mass-<act_m>.xlsx`: Spatial profiles `x [m]`, `T_Ref [°C]`, `T_PINN [°C]`, `phi_Ref [-]`, and `phi_PINN [-]` organized across `30_days`, `180_days`, and `365_days` sheets.
- `results_data/valeurs_losses_coupled_Heat-<act_h>_Mass-<act_m>.xlsx`: Loss history (`Step`, `Loss_1`..`Loss_k`, `Total_Loss`, `Total_Loss_All`) in the `Heat` and `Mass` sheets.
- `plots/`: Vector figures (`.pdf`) generated when `--plot` (or `--plot_saved`) is used:
  1. `comparaison_pinn_<30|180|365>_days_Heat-<act_h>_Mass-<act_m>.pdf`: Side-by-side comparison of $T(x)$ and $\varphi(x)$ between PINN and reference at each horizon (with a vertical marker at $x = 0.1\text{ m}$).
  2. `total_loss_curriculum_Heat-<act_h>_Mass-<act_m>.pdf`: Evolution of total losses (`Moisture` and `Heat`) across the 3 curriculum phases (`[0–30 d]`, `[0–180 d]`, `[0–365 d]`) and the `L-BFGS` phase.
  3. `erreur_L2_spatiale_PINN_Heat-<act_h>_Mass-<act_m>.pdf`: Spatial relative error curves (`%`) for $T$ and $\varphi$ across the 3 horizons as well as the `l2 mean` average.
