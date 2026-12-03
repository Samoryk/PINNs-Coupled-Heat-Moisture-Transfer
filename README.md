# PINNs for Coupled Heat and Moisture Transfer

This repository contains the implementation and benchmark of **Physics-Informed Neural Networks (PINNs)** applied to coupled heat and moisture transfer in building materials (**HAMSTAD** and **EN 15026** benchmarks).

## Included Case Studies

| Case | Physical Problem | Status | Folder |
| :--- | :--- | :---: | :--- |
| **Case 1** | **1D Isothermal Moisture Diffusion (HAMSTAD Benchmark 2)** | Available | [`HAMSTAD-Benchmark-2/`](./HAMSTAD-Benchmark-2) |
| **Case 2** | **Coupled Heat and Moisture Transfer in a Semi-Infinite Wall (EN 15026)** | Available | [`Semi-Infinite-Wall-Benchmark/`](./Semi-Infinite-Wall-Benchmark) |
| **Case 3** | **Coupled Heat and Moisture Transfer in a Bilayer Wall (1-Year Curriculum)** | Available | [`Bilayer-Wall-Benchmark/`](./Bilayer-Wall-Benchmark) |

---

## Common Installation

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r Bilayer-Wall-Benchmark/requirements.txt
```

---

## Quick Start

### Run HAMSTAD Benchmark 2 (1D Moisture Diffusion)
```bash
cd HAMSTAD-Benchmark-2
python benchmark_master.py --save --plot
```

### Run Semi-Infinite Wall Benchmark (EN 15026 Hygrothermal Coupling)
```bash
cd Semi-Infinite-Wall-Benchmark
python benchmark_master.py --save --plot
```

### Run Bilayer Wall Benchmark (Bilayer Wall Hygrothermal Coupling)
```bash
cd Bilayer-Wall-Benchmark
python benchmark_master.py --save --plot
```
