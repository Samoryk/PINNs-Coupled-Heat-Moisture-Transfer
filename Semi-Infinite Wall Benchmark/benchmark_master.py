"""
benchmark_master.py
===================
Pilote le benchmark des 36 combinaisons (activation Heat x activation Mass)
pour le problème couplé Thermo-Hydrique semi-infini (EN 15026) :
1 combinaison = 1 sous-processus (run_one_combo.py) => RAM / VRAM libérées à chaque fin.
Ce script n'importe JAMAIS PyTorch.

Reprise automatique : si vous l'interrompez (Ctrl+C) à la combinaison 15/36,
relancez la même commande, il reprend à la 16.

Usage :
    python benchmark_master.py                         # run complet (20 cycles x 1000 it + L-BFGS)
    python benchmark_master.py --iters 200             # test rapide (200 itérations Adam par cycle)
    python benchmark_master.py --save --plot           # sauvegarde les 2 Excel (.xlsx) + génère les 3 PDF dans plots/
    python benchmark_master.py --plot_saved            # génère les 3 PDF depuis les Excel sauvegardés (sans entraînement)
    python benchmark_master.py --fresh                 # repart de zéro (efface résultats + état)
"""
import argparse
import csv
import itertools
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--iters", type=int, default=1000,
                    help="Itérations Adam par cycle (20 cycles par défaut = 20000 itérations)")
parser.add_argument("--cycles", type=int, default=20,
                    help="Nombre de cycles Adam avant L-BFGS")
parser.add_argument("--fresh", action="store_true",
                    help="Efface résultats et état précédents avant de commencer")
parser.add_argument("--max_combos", type=int, default=None,
                    help="Ne traite que les N premières combinaisons (test)")
parser.add_argument("--no_filter", action="store_true",
                    help="Désactive le filtre médian (toutes les combinaisons vont jusqu'au bout)")
parser.add_argument("--save", action="store_true",
                    help="Sauvegarde les 2 fichiers Excel dans results_data/")
parser.add_argument("--plot", action="store_true",
                    help="Génère les 3 graphiques PDF à partir des fichiers Excel sauvegardés")
parser.add_argument("--plot_saved", action="store_true",
                    help="Génère tous les graphiques PDF depuis results_data/ sans entraînement")
args = parser.parse_args()

# Si --plot est demandé pendant l'entraînement, on active automatiquement --save
# afin que les 3 graphiques PDF soient générés directement depuis les fichiers Excel sauvegardés.
if args.plot and not args.plot_saved:
    args.save = True

activations_heat = ["tanh", "swish", "gelu", "sin", "LAAF-10 tanh", "LAAF-10 swish"]
activations_mass = ["tanh", "swish", "gelu", "sin", "LAAF-10 tanh", "LAAF-10 swish"]

T_EVAL_DAYS = [7, 30, 365]

random.seed(42)
combinations = list(itertools.product(activations_heat, activations_mass))
test_de_base = ("tanh", "tanh")
combinations.remove(test_de_base)
random.shuffle(combinations)
combinations.insert(0, test_de_base)
if args.max_combos is not None:
    combinations = combinations[:args.max_combos]

STATE_FILE = str(BASE_DIR / "top6_state.json")
OUT_FILE = str(BASE_DIR / "last_run_result.json")
ALL_RESULTS_FILE = str(BASE_DIR / "benchmark_results_all.json")
SUMMARY_CSV = str(BASE_DIR / "benchmark_summary.csv")
GLOBAL_EXCEL = str(BASE_DIR / "benchmark_resultats_globaux.xlsx")
DATA_DIR = BASE_DIR / "results_data"
PLOTS_DIR = BASE_DIR / "plots"


def atomic_json_dump(obj, path):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def is_finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def write_summary_csv(rows):
    cols = [
        "act_heat", "act_mass",
        "l2_T_7d", "l2_w_7d", "l2_mean_7d",
        "l2_T_30d", "l2_w_30d", "l2_mean_30d",
        "l2_T_365d", "l2_w_365d", "l2_mean_365d",
        "l2_T", "l2_w", "l2_mean", "l2_mean_adam",
        "total_loss", "time_s", "completed", "status",
        "saved_results_excel", "saved_losses_excel",
    ]
    with open(SUMMARY_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_global_results_excel(rows, out_path=GLOBAL_EXCEL, t_days=T_EVAL_DAYS):
    """
    Exporte le fichier Excel global avec une feuille `Resultats_Globaux` contenant :
    - Combinaison, Activation Heat, Activation Mass
    - Pour chaque temps (7d, 30d, 365d) : L2_T_<day>d [%], L2_w_<day>d [%], L2_Moy_<day>d [%]
    - À la fin : L2_T_Global [%], L2_w_Global [%], L2_Relative_Globale [%]
    """
    records = []
    for r in rows:
        act_h = r.get("act_heat", "")
        act_m = r.get("act_mass", "")
        row_dict = {
            "Combinaison": f"Heat={act_h} | Mass={act_m}",
            "Activation Heat": act_h,
            "Activation Mass": act_m,
        }
        for day in t_days:
            row_dict[f"L2_T_{day}d [%]"] = r.get(f"l2_T_{day}d", float("inf"))
            row_dict[f"L2_w_{day}d [%]"] = r.get(f"l2_w_{day}d", float("inf"))
            row_dict[f"L2_Moy_{day}d [%]"] = r.get(f"l2_mean_{day}d", float("inf"))

        row_dict["L2_T_Global [%]"] = r.get("l2_T", float("inf"))
        row_dict["L2_w_Global [%]"] = r.get("l2_w", float("inf"))
        row_dict["L2_Relative_Globale [%]"] = r.get("l2_mean", float("inf"))
        records.append(row_dict)

    df_global = pd.DataFrame(records)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with pd.ExcelWriter(str(out_path), engine="openpyxl") as writer:
        df_global.to_excel(writer, sheet_name="Resultats_Globaux", index=False)


# ------------------------------------------------------------------ Mode --plot_saved uniquement
if args.plot_saved:
    cmd = [
        sys.executable, str(BASE_DIR / "run_one_combo.py"),
        "--plot_only",
        "--transition_step", str(args.iters * args.cycles),
        "--data_dir", str(DATA_DIR),
        "--plots_dir", str(PLOTS_DIR),
    ]
    proc = subprocess.run(cmd, cwd=str(BASE_DIR))
    sys.exit(proc.returncode)

# ------------------------------------------------------------------ Reprise
if args.fresh:
    for p in (STATE_FILE, ALL_RESULTS_FILE, OUT_FILE, SUMMARY_CSV, GLOBAL_EXCEL):
        if os.path.exists(p):
            os.remove(p)
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)

if os.path.exists(ALL_RESULTS_FILE) and os.path.exists(STATE_FILE):
    with open(ALL_RESULTS_FILE, "r") as f:
        results = json.load(f)
    results = [r for r in results if not str(r.get("status", "")).startswith("Crash")]
    done_pairs = {(r["act_heat"], r["act_mass"]) for r in results}
    print(f"[Reprise] {len(done_pairs)} combinaisons déjà traitées.")
else:
    results = []
    done_pairs = set()
    atomic_json_dump({"Adam": []}, STATE_FILE)

# ------------------------------------------------------------------ Boucle
total_start = time.time()

for idx, (act_h, act_m) in enumerate(combinations, 1):
    if (act_h, act_m) in done_pairs:
        continue

    if os.path.exists(OUT_FILE):
        os.remove(OUT_FILE)

    cmd = [
        sys.executable, str(BASE_DIR / "run_one_combo.py"),
        "--act_h", act_h,
        "--act_m", act_m,
        "--idx", str(idx),
        "--total", str(len(combinations)),
        "--state_file", STATE_FILE,
        "--out_file", OUT_FILE,
        "--iters", str(args.iters),
        "--cycles", str(args.cycles),
    ]
    if args.no_filter:
        cmd.append("--no_filter")
    if args.save:
        cmd.append("--save")
    if args.plot:
        cmd.append("--plot")

    print(f"\n>>> [{idx}/{len(combinations)}] Heat={act_h} | Mass={act_m}", flush=True)
    try:
        proc = subprocess.run(cmd, cwd=str(BASE_DIR))
    except KeyboardInterrupt:
        print("\n[Interruption] Relancez la même commande pour reprendre.")
        sys.exit(130)

    if proc.returncode == 0 and os.path.exists(OUT_FILE):
        with open(OUT_FILE, "r") as f:
            entry = json.load(f)
    else:
        print(f"[!] Crash sous-processus (code {proc.returncode}) pour ({act_h}, {act_m})")
        entry = {
            "act_heat": act_h, "act_mass": act_m,
            "l2_T_7d": float("inf"), "l2_w_7d": float("inf"), "l2_mean_7d": float("inf"),
            "l2_T_30d": float("inf"), "l2_w_30d": float("inf"), "l2_mean_30d": float("inf"),
            "l2_T_365d": float("inf"), "l2_w_365d": float("inf"), "l2_mean_365d": float("inf"),
            "l2_T": float("inf"), "l2_w": float("inf"), "l2_mean": float("inf"),
            "l2_mean_adam": float("inf"), "total_loss": float("inf"),
            "time_s": 0.0, "status": f"Crash Process ({proc.returncode})",
            "completed": False,
            "saved_results_excel": "", "saved_losses_excel": "",
        }

    results.append(entry)
    atomic_json_dump(results, ALL_RESULTS_FILE)
    write_summary_csv(results)
    write_global_results_excel(results, out_path=GLOBAL_EXCEL, t_days=T_EVAL_DAYS)


# ------------------------------------------------------------------ Récapitulatif
def sort_key(r):
    return r["l2_mean"] if is_finite(r.get("l2_mean")) else float("inf")


completed = sorted([r for r in results if r.get("completed")], key=sort_key)
filtered = [r for r in results if str(r.get("status", "")).startswith("Filtered")]
failed = [r for r in results if not r.get("completed") and r not in filtered]

print(f"\nTerminé en {(time.time() - total_start) / 60:.1f} min (cette session). "
      f"{len(completed)} complétées | {len(filtered)} éliminées par le filtre médian | "
      f"{len(failed)} échecs/divergences.")
print("Top 5 :")
for rank, r in enumerate(completed[:5], 1):
    print(f" {rank}. Heat={r['act_heat']:<14} Mass={r['act_mass']:<14} | "
          f"L2={r['l2_mean']:.4e}% (T={r['l2_T']:.3e}%, w={r['l2_w']:.3e}%) | {r['status']}")
print(f"\nDétails : {ALL_RESULTS_FILE}  |  {SUMMARY_CSV}  |  {GLOBAL_EXCEL}")
