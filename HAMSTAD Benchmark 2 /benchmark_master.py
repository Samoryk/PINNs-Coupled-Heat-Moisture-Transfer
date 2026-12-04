"""
benchmark_master.py
===================
Pilote le benchmark des différentes fonctions d'activation (Benchmark 2 - Diffusion d'humidité 1D) :
1 activation = 1 sous-processus (run_one_combo.py) => RAM / VRAM libérées à chaque fin.
Ce script n'importe JAMAIS PyTorch.

Reprise automatique : si vous l'interrompez (Ctrl+C) à l'activation 3/6,
relancez la même commande, il reprend à la 4.

Usage :
    python benchmark_master.py                         # run complet (10 cycles Adam + L-BFGS)
    python benchmark_master.py --iters 200             # test rapide (200 itérations Adam par cycle)
    python benchmark_master.py --save --plot           # sauvegarde les Excel (.xlsx) + génère les 3 PDF dans plots/
    python benchmark_master.py --plot_saved            # génère les 3 PDF depuis les Excel sauvegardés (sans entraînement)
    python benchmark_master.py --export_global_excel   # génère uniquement benchmark_resultats_globaux.xlsx depuis les fichiers sauvegardés
    python benchmark_master.py --fresh                 # repart de zéro (efface résultats + état)
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--iters", type=int, default=1000,
                    help="Itérations Adam par cycle (10 cycles au total)")
parser.add_argument("--cycles", type=int, default=10,
                    help="Nombre de cycles Adam avant L-BFGS")
parser.add_argument("--fresh", action="store_true",
                    help="Efface résultats et état précédents avant de commencer")
parser.add_argument("--max_combos", type=int, default=None,
                    help="Ne traite que les N premières activations (test)")
parser.add_argument("--no_filter", action="store_true",
                    help="Désactive le filtre médian (toutes les activations vont jusqu'au bout)")
parser.add_argument("--save", action="store_true",
                    help="Sauvegarde les fichiers Excel (historique_losses_<act>.xlsx et Resultats_PINN_<act>_N1001.xlsx)")
parser.add_argument("--plot", action="store_true",
                    help="Génère les 3 graphiques PDF à partir des fichiers Excel sauvegardés")
parser.add_argument("--plot_saved", action="store_true",
                    help="Génère tous les graphiques PDF depuis les fichiers Excel sauvegardés sans entraînement")
parser.add_argument("--export_global_excel", action="store_true",
                    help="Génère le fichier Excel global benchmark_resultats_globaux.xlsx depuis les résultats existants sans entraînement")
args = parser.parse_args()

# Si --plot est demandé pendant l'entraînement, on active automatiquement --save
# afin que les 3 graphiques PDF soient générés directement depuis les Excel sauvegardés.
if args.plot and not args.plot_saved:
    args.save = True

activations = ["tanh", "swish", "gelu", "sin", "LAAF-10 tanh", "LAAF-10 swish"]
if args.max_combos is not None:
    activations = activations[:args.max_combos]

TEMPS_COUPE = [100, 300, 700, 1000]

STATE_FILE = str(BASE_DIR / "top3_state.json")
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
        "activation",
        "l2_100h_pct", "l2_300h_pct", "l2_700h_pct", "l2_1000h_pct",
        "l2_error_pct", "l2_error_adam_pct", "l2_error_fem_pct",
        "total_loss", "time_s", "completed", "status",
        "saved_results_excel", "saved_losses_excel",
    ]
    with open(SUMMARY_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_global_results_excel(rows, out_path=GLOBAL_EXCEL, temps_coupe=TEMPS_COUPE):
    """
    Génère le fichier Excel global avec une page `Resultats_Globaux` contenant :
    - Fonction d'activation
    - L2 relative (%) pour chaque temps donné (100h, 300h, 700h, 1000h)
    - L2 relative globale (%) à la fin
    """
    records = []
    for r in rows:
        row_dict = {"Fonction d'activation": r.get("activation", "")}
        for t_h in temps_coupe:
            row_dict[f"L2_{t_h}h [%]"] = r.get(f"l2_{t_h}h_pct", float("inf"))
        row_dict["L2_Relative_Globale [%]"] = r.get("l2_error_pct", float("inf"))
        records.append(row_dict)

    df_global = pd.DataFrame(records)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with pd.ExcelWriter(str(out_path), engine="openpyxl") as writer:
        df_global.to_excel(writer, sheet_name="Resultats_Globaux", index=False)


def build_global_excel_from_saved_files(out_path=GLOBAL_EXCEL, temps_coupe=TEMPS_COUPE):
    """
    Reconstruit `benchmark_resultats_globaux.xlsx` à partir des fichiers
    `results_data/Resultats_PINN_<act>_N1001.xlsx` (et de `benchmark_results_all.json` si présent)
    sans relancer d'entraînement.
    """
    json_by_act = {}
    if os.path.exists(ALL_RESULTS_FILE):
        with open(ALL_RESULTS_FILE, "r") as f:
            for r in json.load(f):
                json_by_act[r["activation"]] = r

    rows = []
    for act in activations:
        act_slug = act.replace(" ", "_")
        res_xlsx = DATA_DIR / f"Resultats_PINN_{act_slug}_N1001.xlsx"
        row = dict(json_by_act.get(act, {"activation": act}))
        row["activation"] = act

        if res_xlsx.exists():
            xl = pd.ExcelFile(res_xlsx)
            for t_h in temps_coupe:
                sheet = f"Coupe_t_{t_h}h"
                if sheet in xl.sheet_names:
                    df_cut = pd.read_excel(res_xlsx, sheet_name=sheet)
                    w_anal = df_cut["w_Analytique [kg/m3]"].to_numpy(dtype=float)
                    w_pinn = df_cut["w_PINN [kg/m3]"].to_numpy(dtype=float)
                    denom = np.linalg.norm(w_anal)
                    row[f"l2_{t_h}h_pct"] = float(100.0 * np.linalg.norm(w_pinn - w_anal) / denom) if denom > 0 else float("inf")
            if "Resume" in xl.sheet_names:
                df_res = pd.read_excel(res_xlsx, sheet_name="Resume")
                if "L2_Relative_Error_Globale_Pct" in df_res.columns and len(df_res) > 0:
                    row["l2_error_pct"] = float(df_res["L2_Relative_Error_Globale_Pct"].iloc[0])

        rows.append(row)

    write_global_results_excel(rows, out_path=out_path, temps_coupe=temps_coupe)
    print(f"[Excel Global] Fichier généré -> '{out_path}'")


# ------------------------------------------------------------------ Mode --export_global_excel uniquement
if args.export_global_excel:
    build_global_excel_from_saved_files(out_path=GLOBAL_EXCEL, temps_coupe=TEMPS_COUPE)
    sys.exit(0)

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
    done_acts = {r["activation"] for r in results}
    print(f"[Reprise] {len(done_acts)} activations déjà traitées.")
else:
    results = []
    done_acts = set()
    atomic_json_dump({"Adam": []}, STATE_FILE)

# ------------------------------------------------------------------ Boucle
total_start = time.time()

for idx, act in enumerate(activations, 1):
    if act in done_acts:
        continue

    if os.path.exists(OUT_FILE):
        os.remove(OUT_FILE)

    cmd = [
        sys.executable, str(BASE_DIR / "run_one_combo.py"),
        "--act", act,
        "--idx", str(idx),
        "--total", str(len(activations)),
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

    print(f"\n>>> [{idx}/{len(activations)}] Activation={act}", flush=True)
    try:
        proc = subprocess.run(cmd, cwd=str(BASE_DIR))
    except KeyboardInterrupt:
        print("\n[Interruption] Relancez la même commande pour reprendre.")
        sys.exit(130)

    if proc.returncode == 0 and os.path.exists(OUT_FILE):
        with open(OUT_FILE, "r") as f:
            entry = json.load(f)
    else:
        print(f"[!] Crash sous-processus (code {proc.returncode}) pour ({act})")
        entry = {
            "activation": act,
            "l2_100h_pct": float("inf"),
            "l2_300h_pct": float("inf"),
            "l2_700h_pct": float("inf"),
            "l2_1000h_pct": float("inf"),
            "l2_error_pct": float("inf"),
            "l2_error_adam_pct": float("inf"),
            "l2_error_fem_pct": float("inf"),
            "total_loss": float("inf"),
            "time_s": 0.0,
            "status": f"Crash Process ({proc.returncode})",
            "completed": False,
            "saved_results_excel": "",
            "saved_losses_excel": "",
        }

    results.append(entry)
    atomic_json_dump(results, ALL_RESULTS_FILE)
    write_summary_csv(results)
    write_global_results_excel(results, out_path=GLOBAL_EXCEL, temps_coupe=TEMPS_COUPE)


# ------------------------------------------------------------------ Récapitulatif
def sort_key(r):
    return r["l2_error_pct"] if is_finite(r.get("l2_error_pct")) else float("inf")


completed = sorted([r for r in results if r.get("completed")], key=sort_key)
filtered = [r for r in results if str(r.get("status", "")).startswith("Filtered")]
failed = [r for r in results if not r.get("completed") and r not in filtered]

print(f"\nTerminé en {(time.time() - total_start) / 60:.1f} min (cette session). "
      f"{len(completed)} complétées | {len(filtered)} éliminées par le filtre médian | "
      f"{len(failed)} échecs/divergences.")
print("Classement :")
for rank, r in enumerate(completed, 1):
    print(f" {rank}. Activation={r['activation']:<14} | "
          f"L2_Analytique={r['l2_error_pct']:.4e}% | "
          f"L2_FEM={r['l2_error_fem_pct']:.4e}% | {r['status']}")
print(f"\nDétails : {ALL_RESULTS_FILE}  |  {SUMMARY_CSV}  |  {GLOBAL_EXCEL}")
