"""
run_one_combo.py
================
Exécute UNE seule fonction d'activation sur le problème de diffusion d'humidité 1D
(cycles Adam avec ReLoBRaLo + raffinement L-BFGS), sauvegarde les fichiers Excel
(`Resultats_PINN_<act>_N1001.xlsx` et `historique_losses_<act>.xlsx`) si --save est actif,
génère les 3 graphiques PDF à partir de ces fichiers Excel si --plot est actif,
puis se ferme : tout est libéré (RAM / VRAM).

Appelé par benchmark_master.py. Test manuel :
    python run_one_combo.py --act gelu --idx 3 --total 6 --no_filter --save --plot
"""
import argparse
import sys

from pinn_common import *  # noqa: F401,F403


def run_activation_benchmark(act, idx, total_acts, top_per_stage,
                             n_layers=4, n_neurons=64,
                             iters_per_cycle=1000, n_cycles=10,
                             lr=1e-3, save_data=False, show_plot=False, use_filter=True,
                             data_dir=None, plots_dir=None):
    """
    Entraîne un réseau FNN avec l'activation `act` sur le domaine spatio-temporel [0, 1]²,
    applique le filtre médian à la fin d'Adam, puis effectue le fine-tuning L-BFGS.
    Si `save_data` (ou `show_plot`) est activé, sauvegarde les deux fichiers Excel dans
    `results_data/` et trace les 3 graphiques PDF dans `plots/` depuis ces fichiers Excel.
    """
    t0 = time.time()
    print(f"\n================================================================================")
    print(f"TEST {idx}/{total_acts} | Activation Humidité : '{act}'")
    print(f"================================================================================")

    seed_everything(SEED)

    if show_plot:
        save_data = True

    data_dir = Path(data_dir) if data_dir is not None else (BASE_DIR / "results_data")
    plots_dir = Path(plots_dir) if plots_dir is not None else (BASE_DIR / "plots")
    act_slug = act.replace(" ", "_")

    # Référence FEM pour comparaison croisée
    x_fem, t_fem_h, W_fem = solve_fem_reference()
    fem_interp = RegularGridInterpolator((t_fem_h, x_fem), W_fem,
                                         bounds_error=False, fill_value=None)

    # Jeu de données TimePDE
    data = dde.data.TimePDE(
        geomtime,
        pde,
        [ic, bc_l, bc_r],
        num_domain=4000,
        num_boundary=400,
        num_initial=400,
        num_test=1000,
    )

    layer_size = [2] + [n_neurons] * n_layers + [1]
    net = dde.nn.FNN(layer_size, act, "Glorot uniform").to(DEVICE)
    model = dde.Model(data, net)

    relobralo = ReLoBRaLoCallback(num_losses=4, alpha=0.999, temperature=0.1, rho=0.9999, display_every=1000)
    model.compile("adam", lr=lr, loss_weights=[1.0] * 4)

    entry = {
        "activation": act,
        "l2_error_pct": float("inf"),
        "l2_error_adam_pct": float("inf"),
        "l2_error_fem_pct": float("inf"),
        "total_loss": float("inf"),
        "time_s": 0.0,
        "status": "Running",
        "completed": False,
        "saved_results_excel": "",
        "saved_losses_excel": "",
    }
    for t_h in temps_coupe:
        entry[f"l2_{t_h}h_pct"] = float("inf")

    adam_diverged = False
    filtered = False
    loss_adam = float("nan")
    transition_step = iters_per_cycle * n_cycles

    # ================= PHASE 1 : Entraînement Adam (cycles) =================
    for cycle in range(1, n_cycles + 1):
        model.train(iterations=iters_per_cycle, callbacks=[relobralo], display_every=iters_per_cycle, verbose=0)
        loss_adam = raw_loss(model)
        print(f"  [Adam] Cycle {cycle:2d}/{n_cycles} | Loss Brute Humidité: {loss_adam:.4e}")

        if not np.isfinite(loss_adam):
            print("  [!] DIVERGENCE pendant Adam !")
            adam_diverged = True
            break

    if adam_diverged:
        entry["status"] = "Diverged Adam"
    else:
        # Évaluation L2 fin Adam + filtre médian avant L-BFGS
        eval_adam = compute_predictions_and_l2(model, fem_interp=fem_interp)
        entry["l2_error_adam_pct"] = eval_adam["l2_error_pct"]
        entry["l2_error_pct"] = eval_adam["l2_error_pct"]
        entry["l2_error_fem_pct"] = eval_adam["l2_error_fem_pct"]
        entry["total_loss"] = finite_or_inf(loss_adam)
        for t_h, val_pct in eval_adam.get("l2_cuts_pct", {}).items():
            entry[f"l2_{t_h}h_pct"] = finite_or_inf(val_pct)

        keep_going, median = check_median_filter(
            top_per_stage, "Adam", eval_adam["l2_error_pct"], act, use_filter=use_filter
        )
        med_txt = f"{median:.4e}%" if median is not None else "n/a (top-3 incomplet)"
        print(f"  [Filtre médian Adam] L2 = {eval_adam['l2_error_pct']:.4e}% | médiane top-3 = {med_txt}"
              f" -> {'OK' if keep_going else 'ÉLIMINÉE'}")

        if not keep_going:
            filtered = True
            entry["status"] = f"Filtered Adam (L2={eval_adam['l2_error_pct']:.3e}%)"
            if save_data:
                res_xlsx = data_dir / f"Resultats_PINN_{act_slug}_N1001.xlsx"
                loss_xlsx = data_dir / f"historique_losses_{act_slug}.xlsx"
                save_results_to_excel(eval_adam, str(res_xlsx))
                save_loss_history_to_excel(model, str(loss_xlsx))
                entry["saved_results_excel"] = str(res_xlsx.relative_to(BASE_DIR))
                entry["saved_losses_excel"] = str(loss_xlsx.relative_to(BASE_DIR))
                print(f"  [SAVE] {res_xlsx}")
                print(f"  [SAVE] {loss_xlsx}")

    # ================= PHASE 2 : Fine-Tuning L-BFGS =================
    if not adam_diverged and not filtered:
        print("  -> Passage au Fine-Tuning L-BFGS...")
        frozen_weights = relobralo.lambdas.tolist()
        print(f"  [Poids ReLoBRaLo figés pour L-BFGS] : {np.round(frozen_weights, 3)}")

        backup_net = copy.deepcopy(net.state_dict())
        status_lbfgs = "L-BFGS OK"
        try:
            model.compile("L-BFGS", loss_weights=frozen_weights)
            model.train(verbose=0)
            if any(torch.isnan(p).any().item() or torch.isinf(p).any().item() for p in net.parameters()):
                raise RuntimeError("NaN dans les paramètres après L-BFGS")
            final_weighted_loss = float(np.sum(model.train_state.loss_train))
            final_raw_loss = raw_loss(model)
            print(f"  [L-BFGS terminé] Loss pondérée finale : {final_weighted_loss:.4e}")
        except Exception as e:
            print(f"  -> [!] L-BFGS échoué ({e}), restauration fin Adam.")
            net.load_state_dict(backup_net)
            status_lbfgs = "L-BFGS Crash"
            final_raw_loss = loss_adam

        eval_final = compute_predictions_and_l2(model, fem_interp=fem_interp)
        entry.update(
            l2_error_pct=eval_final["l2_error_pct"],
            l2_error_fem_pct=eval_final["l2_error_fem_pct"],
            total_loss=finite_or_inf(final_raw_loss),
            status=status_lbfgs,
            completed=True,
        )
        for t_h, val_pct in eval_final.get("l2_cuts_pct", {}).items():
            entry[f"l2_{t_h}h_pct"] = finite_or_inf(val_pct)

        if save_data:
            res_xlsx = data_dir / f"Resultats_PINN_{act_slug}_N1001.xlsx"
            loss_xlsx = data_dir / f"historique_losses_{act_slug}.xlsx"
            save_results_to_excel(eval_final, str(res_xlsx))
            save_loss_history_to_excel(model, str(loss_xlsx))
            entry["saved_results_excel"] = str(res_xlsx.relative_to(BASE_DIR))
            entry["saved_losses_excel"] = str(loss_xlsx.relative_to(BASE_DIR))
            print(f"  [SAVE] {res_xlsx}")
            print(f"  [SAVE] {loss_xlsx}")

            if show_plot:
                pdf1 = plot_comparison_anal_fem_pinn_from_excel(
                    str(res_xlsx), act_name=act_slug, show_plot=False, out_dir=plots_dir
                )
                pdf2 = plot_spatial_l2_error_from_excel(
                    str(res_xlsx), act_name=act_slug, show_plot=False, out_dir=plots_dir
                )
                pdf3 = plot_loss_history_from_excel(
                    str(loss_xlsx), act_name=act_slug, transition_step=transition_step,
                    show_plot=False, out_dir=plots_dir
                )
                print(f"  [PDF 1] {pdf1}")
                print(f"  [PDF 2] {pdf2}")
                print(f"  [PDF 3] {pdf3}")

    entry["time_s"] = round(time.time() - t0, 2)
    print(f"  [Résultat] Temps: {entry['time_s']:.2f}s | "
          f"L2 Relative Error Humidité: {entry['l2_error_pct']:.4e}% | {entry['status']}")

    del model, net, data
    free_memory()
    return entry


def regenerate_all_plots_from_saved(data_dir: Path, plots_dir: Path, transition_step: int = 10000) -> None:
    """
    Parcourt tous les fichiers Excel sauvegardés dans `data_dir` et régénère
    les 3 graphiques PDF dans `plots_dir` sans relancer d'entraînement.
    """
    if not data_dir.exists():
        print(f"[!] Aucun dossier de données trouvé : {data_dir}")
        return

    res_files = sorted(data_dir.glob("Resultats_PINN_*_N1001.xlsx"))
    loss_files = sorted(data_dir.glob("historique_losses_*.xlsx"))

    if not res_files and not loss_files:
        print(f"[!] Aucun fichier Excel trouvé dans {data_dir}")
        return

    for res_xlsx in res_files:
        act_slug = res_xlsx.stem.replace("Resultats_PINN_", "").replace("_N1001", "")
        pdf1 = plot_comparison_anal_fem_pinn_from_excel(
            str(res_xlsx), act_name=act_slug, show_plot=False, out_dir=plots_dir
        )
        pdf2 = plot_spatial_l2_error_from_excel(
            str(res_xlsx), act_name=act_slug, show_plot=False, out_dir=plots_dir
        )
        print(f"[PDF 1] {pdf1}")
        print(f"[PDF 2] {pdf2}")

    for loss_xlsx in loss_files:
        act_slug = loss_xlsx.stem.replace("historique_losses_", "")
        pdf3 = plot_loss_history_from_excel(
            str(loss_xlsx), act_name=act_slug, transition_step=transition_step,
            show_plot=False, out_dir=plots_dir
        )
        print(f"[PDF 3] {pdf3}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--act", type=str, default=None)
    parser.add_argument("--idx", type=int, default=1)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--state_file", type=str, default=str(BASE_DIR / "top3_state.json"))
    parser.add_argument("--out_file", type=str, default=str(BASE_DIR / "last_run_result.json"))
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_neurons", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no_filter", action="store_true",
                        help="Désactive l'élimination par filtre médian")
    parser.add_argument("--save", action="store_true",
                        help="Sauvegarde les fichiers Excel dans results_data/")
    parser.add_argument("--plot", action="store_true",
                        help="Génère les 3 graphiques PDF depuis les fichiers Excel sauvegardés")
    parser.add_argument("--plot_only", action="store_true",
                        help="Régénère tous les PDF depuis results_data/ sans lancer d'entraînement")
    parser.add_argument("--transition_step", type=int, default=10000)
    parser.add_argument("--data_dir", type=str, default=str(BASE_DIR / "results_data"))
    parser.add_argument("--plots_dir", type=str, default=str(BASE_DIR / "plots"))
    args = parser.parse_args()

    if args.plot_only:
        regenerate_all_plots_from_saved(
            Path(args.data_dir), Path(args.plots_dir), transition_step=args.transition_step
        )
        sys.exit(0)

    if not args.act:
        parser.error("--act est requis sauf avec --plot_only")

    if os.path.exists(args.state_file):
        with open(args.state_file, "r") as f:
            top_per_stage = json.load(f)
    else:
        top_per_stage = {"Adam": []}

    res_entry = run_activation_benchmark(
        act=args.act,
        idx=args.idx,
        total_acts=args.total,
        top_per_stage=top_per_stage,
        n_layers=args.n_layers,
        n_neurons=args.n_neurons,
        iters_per_cycle=args.iters,
        n_cycles=args.cycles,
        lr=args.lr,
        save_data=args.save,
        show_plot=args.plot,
        use_filter=not args.no_filter,
        data_dir=Path(args.data_dir),
        plots_dir=Path(args.plots_dir),
    )

    atomic_json_dump(top_per_stage, args.state_file)
    atomic_json_dump(res_entry, args.out_file)
    sys.exit(0)
