# Activation Function Benchmark for PINNs — 1D Moisture Diffusion (Case 2)

This repository implements a complete and reproducible benchmark of **Physics-Informed Neural Networks (PINNs)** applied to solving the transient 1D moisture diffusion equation across a wall.

The framework compares several standard and adaptive activation functions (**ReLoBRaLo**, **LAAF**), while validating predictions against an **exact analytical solution** (Fourier series) and a **Finite Element Method solver (FEM P1)**.

---

## Physical Model & Mathematical Formulation

One-dimensional moisture transfer across a wall of thickness $L = 0.2\text{ m}$ over a duration of $t_{\max} = 1000\text{ h}$ is governed by Fick's second law:

$$\frac{\partial w}{\partial t} = D_m \frac{\partial^2 w}{\partial x^2}, \quad x \in [0, L], \quad t \in [0, t_{\max}]$$

### Parameters & Boundary Conditions
- **Mass diffusivity ($D_m$):** $6 \times 10^{-10}\text{ m}^2/\text{s}$
- **Initial condition ($t = 0$):** $w(x, 0) = w_0 = 84.769\text{ kg/m}^3$
- **Left boundary condition ($x = 0$):** $w(0, t) = w_e = 19.536\text{ kg/m}^3$
- **Right boundary condition ($x = L$):** $w(L, t) = w_i = 30.506\text{ kg/m}^3$

Input variables $(x, t)$ and output $w$ are nondimensionalized onto $[0, 1]$ prior to training the network.

---

## Architecture & Methodology

- **Neural network (FNN):** 4 hidden layers of 64 neurons each (`[2, 64, 64, 64, 64, 1]`), *Glorot uniform* initialization.
- **Tested activation functions:**
  - `tanh`
  - `swish`
  - `gelu`
  - `sin`
  - `LAAF-10 tanh` *(Locally Adaptive Activation Functions)*
  - `LAAF-10 swish`
- **Dynamic loss balancing:** Implementation of the **ReLoBRaLo** callback (*Relative Loss Balancing with Random Lookback*), dynamically adjusting weights across the PDE loss, initial condition, and boundary conditions.
- **Hybrid optimization strategy:**
  1. **Phase 1 (Adam):** 10 cycles of 1000 iterations ($lr = 10^{-3}$).
  2. **Median filter:** Automatic elimination of activations whose relative $L^2$ error exceeds $1.25 \times \text{median(Top-3)}$ after Adam.
  3. **Phase 2 (L-BFGS):** Quasi-Newton refinement with frozen ReLoBRaLo weights.
- **Memory management & automatic resume:** Each activation runs in an isolated subprocess (`run_one_combo.py`), ensuring full RAM/VRAM release (CPU, CUDA, or Apple MPS) and enabling recovery after an interrupted benchmark (`Ctrl+C`).

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/pinn-1d-moisture-diffusion.git
   cd pinn-1d-moisture-diffusion
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

---

## Usage

### 1. Run the full benchmark (with Excel export and PDF plot generation)
```bash
python benchmark_master.py --save --plot
```

### 2. Available command-line options

| Command | Description |
| :--- | :--- |
| `python benchmark_master.py` | Runs the full benchmark (10 cycles × 1000 Adam iterations + L-BFGS) without Excel/PDF export. |
| `python benchmark_master.py --iters 200` | Quick test with 200 Adam iterations per cycle. |
| `python benchmark_master.py --no_filter` | Disables the median filter (all activations proceed to L-BFGS). |
| `python benchmark_master.py --save --plot` | Saves data to `results_data/*.xlsx` and generates figures in `plots/*.pdf`. |
| `python benchmark_master.py --plot_saved` | Regenerates only the PDF plots from existing Excel files (without retraining). |
| `python benchmark_master.py --fresh` | Clears previous state (`top3_state.json`, results) and starts from scratch. |

### 3. Test a single activation function manually
```bash
python run_one_combo.py --act gelu --no_filter --save --plot
```

---

## File Structure & Generated Results

- `benchmark_master.py`: Main orchestrator (subprocess management, resume on interruption, final ranking).
- `run_one_combo.py`: PINN model training for a given activation, validation, and export.
- `pinn_common.py`: PDE definition, ReLoBRaLo callback, analytical solution, FEM P1 solver, $L^2$ metrics, and Matplotlib plotting functions.

### Generated outputs
- `benchmark_summary.csv` & `benchmark_results_all.json`: Overall comparison table ($L^2$ errors vs. Analytical and FEM, runtime, status).
- `results_data/Resultats_PINN_<act>_N1001.xlsx`: Spatial profiles $w(x)$ at $t \in \{100, 300, 700, 1000\}\text{ h}$ (Analytical, FEM, PINN, spatial error).
- `results_data/historique_losses_<act>.xlsx`: Full loss history (PDE, IC, left/right BC, Total) across iterations.
- `plots/`: 3 high-resolution vector figures (`.pdf`) per activation (profile comparison, $L^2$ spatial error, loss convergence).
