# Activation Function Benchmark for PINNs — Coupled Thermo-Hygrometric Semi-Infinite Wall (EN 15026)

This sub-project implements a complete and reproducible benchmark of coupled **Physics-Informed Neural Networks (PINNs)** for solving simultaneous **heat and moisture** transfer in a semi-infinite concrete wall, following the validation case of standard **EN 15026** (*Hygrothermal performance of building components and building elements*).

The framework evaluates **36 combinations** of activation functions (6 activations for the thermal network × 6 activations for the moisture network) with dynamic loss balancing (**ReLoBRaLo**) and adaptive activation functions (**LAAF**).

---

## Physical Model & Mathematical Formulation (EN 15026)

The studied domain is a concrete wall of length $L = 20.0\text{ m}$ (modeling a semi-infinite medium over the observation period) simulated over $t_{\max} = 365\text{ days}$ ($1\text{ year}$).

### Coupled Equations (Mixed Formulation)
The system simultaneously solves the energy and mass (liquid + vapor) conservation equations in nondimensionalized form:

1. **Heat transfer** (conductive flux + latent heat of phase change):
   $$C_{p,\text{eff}}(w)\frac{\partial T}{\partial t} = \frac{\partial}{\partial x}\left(k_{\text{eff}}(w)\frac{\partial T}{\partial x}\right) + L_v \frac{\partial}{\partial x}\left(\delta_p(w)\frac{\partial (\varphi p_{\text{sat}}(T))}{\partial x}\right)$$

2. **Moisture transfer** (liquid capillary diffusion + vapor diffusion):
   $$\frac{\partial w}{\partial t} = \frac{\partial}{\partial x}\left(D_w(w)\frac{\partial w}{\partial x}\right) + \frac{\partial}{\partial x}\left(\delta_p(w)\frac{\partial (\varphi p_{\text{sat}}(T))}{\partial x}\right)$$

### Concrete Properties & Boundary Conditions
- **Material:** Concrete ($\rho_s = 2145.88\text{ kg/m}^3$, $C_{p,s} = 850\text{ J/(kg}\cdot\text{K)}$), sorption curves $w(\varphi)$, liquid diffusivity $D_w(w)$, and vapor permeability $\delta_p(w)$ per **EN 15026**.
- **Initial condition ($t = 0$):** $T_0 = 20^\circ\text{C}$ ($293.15\text{ K}$), $\varphi_0 = 50\%$ ($w_0 = 42.9\text{ kg/m}^3$).
- **Exterior boundary condition ($x = 0$):** $T_e = 30^\circ\text{C}$ ($303.15\text{ K}$), $\varphi_e = 95\%$ ($w_e = 129.016\text{ kg/m}^3$), imposed via a *hard constraint* on the moisture network.
- **Interior boundary condition ($x = L$):** $T_i = 20^\circ\text{C}$, $\varphi_i = 50\%$.

---

## Architecture & Methodology

- **Dual neural networks (coupled PINNs):**
  - `net_heat`: `[2, 64, 64, 64, 64, 3]` predicting $(T^*, q_{\text{cond}}, q_{\text{vap}})$.
  - `net_mass`: `[2, 64, 64, 64, 64, 3]` predicting $(\varphi, J_{\text{liq}}, J_{\text{vap}})$ with a hard constraint at $x = 0$.
- **Grid of 36 activation combinations:**
  - Cartesian product `activations_heat × activations_mass` from: `tanh`, `swish`, `gelu`, `sin`, `LAAF-10 tanh`, `LAAF-10 swish` (with `("tanh", "tanh")` evaluated first as the baseline).
- **Dynamic loss balancing:** **ReLoBRaLo** callback (Bischof & Kraus, 2025) adjusting weights across the 6 thermal losses and 5 moisture losses.
- **Hybrid optimization & Top-6 median filter:**
  1. **Phase 1 (Adam):** 20 cycles of 1000 iterations ($lr = 10^{-4}$, i.e., $20\,000$ iterations).
  2. **Median filter:** After Adam, only combinations whose mean $L^2$ error $\frac{1}{2}(L^2_T + L^2_w)$ is less than or equal to the Top-6 median proceed to L-BFGS.
  3. **Phase 2 (L-BFGS):** Quasi-Newton refinement with frozen ReLoBRaLo weights.
- **Memory isolation & automatic resume:** Each `(act_heat, act_mass)` pair runs in a dedicated subprocess (`run_one_combo.py`), releasing RAM/VRAM (CPU, CUDA, or Apple MPS) between runs.

---

## Usage

> **Note:** Make sure the 3 Python scripts are named `benchmark_master.py`, `run_one_combo.py`, and `pinn_common.py` in this folder.

### 1. Run the full benchmark (with Excel export and PDF generation)
```bash
python benchmark_master.py --save --plot
```

### 2. Available command-line options

| Command | Description |
| :--- | :--- |
| `python benchmark_master.py` | Runs all 36 combinations (20 cycles × 1000 Adam iterations + L-BFGS) without Excel/PDF export. |
| `python benchmark_master.py --iters 200` | Quick test with 200 Adam iterations per cycle. |
| `python benchmark_master.py --no_filter` | Disables the Top-6 median filter (all combinations proceed to L-BFGS). |
| `python benchmark_master.py --save --plot` | Saves data to `results_data/*.xlsx` and generates figures in `plots/*.pdf`. |
| `python benchmark_master.py --plot_saved` | Regenerates PDF plots from existing Excel files without retraining. |
| `python benchmark_master.py --fresh` | Clears previous state (`top6_state.json`, results) and starts from scratch. |

### 3. Test a single combination manually
```bash
python run_one_combo.py --act_h tanh --act_m swish --no_filter --save --plot
```

---

## File Structure & Generated Results

- `benchmark_master.py`: Orchestrator for the 36 combinations, resume handling (`top6_state.json`), and Top-5 ranking.
- `run_one_combo.py`: Coupled `(net_heat, net_mass)` training for an activation pair, EN 15026 evaluation, and export.
- `pinn_common.py`: EN 15026 material laws, dimensionless numbers, ReLoBRaLo callback, $L^2$ validation at $t \in \{7, 30, 365\}\text{ days}$, and PDF plotting functions.

### Generated outputs
- `benchmark_summary.csv` & `benchmark_results_all.json`: Full ranking of the 36 pairs (`l2_T`, `l2_w`, `l2_mean`, runtime, status).
- `results_data/Resultats_PINN_Heat-<act_h>_Mass-<act_m>_N1001.xlsx`: Spatial profiles of temperature $T(x)$ over $[0, 6\text{ m}]$ and moisture content $w(x)$ over $[0, 0.1\text{ m}]$ at 7, 30, and 365 days.
- `results_data/valeurs_losses_coupled_Heat-<act_h>_Mass-<act_m>.xlsx`: Loss history (`Heat` and `Mass` sheets).
- `plots/`: 3 high-resolution vector figures (`.pdf`) per combination:
  1. `comparaison_EN15026_pinn_*.pdf`: $T(x)$ and $w(x)$ profiles compared against EN 15026 reference points and uncertainty bands.
  2. `erreur_L2_spatiale_hybride_*.pdf`: Relative spatial $L^2_T$ and $L^2_w$ errors (%) and spatial mean.
  3. `total_loss_coupled_*.pdf`: Comparison of total losses (`Heat` vs. `Mass`) with the `Adam -> L-BFGS` transition marker.
