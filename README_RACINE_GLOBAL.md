# PINNs for Coupled Heat and Moisture Transfer

Ce dépôt regroupe l'implémentation et le benchmark de **Physics-Informed Neural Networks (PINNs)** appliqués aux transferts couplés de chaleur et d'humidité dans les matériaux du bâtiment (référentiels **HAMSTAD** et **EN 15026**).

## Cas d'étude inclus

| Cas | Problème physique | Statut | Dossier |
| :--- | :--- | :---: | :--- |
| **Cas 1** | *À venir* | En cours | — |
| **Cas 2** | **Diffusion d'humidité 1D isotherme (HAMSTAD Benchmark 2)** | Disponible | [`HAMSTAD-Benchmark-2/`](./HAMSTAD-Benchmark-2) |
| **Cas 3** | **Transfert couplé chaleur-humidité en paroi semi-infinie (EN 15026)** | Disponible | [`Semi-Infinite-Wall-Benchmark/`](./Semi-Infinite-Wall-Benchmark) |

---

## Installation commune

```bash
python -m venv venv
source venv/bin/activate  # Sous Windows : venv\Scripts\activate
pip install -r HAMSTAD-Benchmark-2/requirements.txt
```

---

## Démarrage rapide

### Lancer le HAMSTAD Benchmark 2 (Diffusion d'humidité 1D)
```bash
cd HAMSTAD-Benchmark-2
python benchmark_master.py --save --plot
```

### Lancer le Semi-Infinite Wall Benchmark (Couplage Thermo-Hydrique EN 15026)
```bash
cd Semi-Infinite-Wall-Benchmark
python benchmark_master.py --save --plot
```
