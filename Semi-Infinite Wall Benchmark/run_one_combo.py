"""
run_one_combo.py
================
Exécute UNE seule combinaison (activation Heat, activation Mass) sur le problème couplé
Thermo-Hydrique semi-infini EN 15026 (20 cycles Adam avec ReLoBRaLo + raffinement L-BFGS),
sauvegarde les 2 fichiers Excel (`Resultats_PINN_Heat-<act_h>_Mass-<act_m>_N1001.xlsx` et
`valeurs_losses_coupled_Heat-<act_h>_Mass-<act_m>.xlsx`) si --save est actif,
génère les 3 graphiques PDF à partir de ces fichiers Excel si --plot est actif,
puis se ferme : tout est libéré (RAM / VRAM).

Appelé par benchmark_master.py. Test manuel :
    python run_one_combo.py --act_h tanh --act_m tanh --idx 1 --total 36 --no_filter --save --plot
"""
import argparse
import sys

from pinn_common import *  # noqa: F401,F403


def run_coupled_combination(act_h, act_m, idx, total_combos, top_per_stage,
                            n_layers=4, n_neurons=64,
                            iters_per_cycle=1000, n_cycles=20,
                            lr=1e-4, save_data=False, show_plot=False, use_filter=True,
                            data_dir=None, plots_dir=None):
    """
    Entraîne un couple (net_heat, net_mass) avec ReLoBRaLo, applique le filtre médian
    top-6 à la fin d'Adam, puis effectue le fine-tuning L-BFGS.
    Si `save_data` (ou `show_plot`) est activé, sauvegarde les 2 fichiers Excel dans
    `results_data/` et trace les 3 graphiques PDF dans `plots/` depuis ces fichiers Excel.
    """
    start_time = time.time()
    print("\n" + "=" * 85)
    print(f"TEST {idx}/{total_combos} | Heat: '{act_h}' | Mass: '{act_m}'")
    print("=" * 85)

    seed_everything(SEED)

    if show_plot:
        save_data = True

    data_dir = Path(data_dir) if data_dir is not None else (BASE_DIR / "results_data")
    plots_dir = Path(plots_dir) if plots_dir is not None else (BASE_DIR / "plots")
    act_tag = f"Heat-{act_h.replace(' ', '_')}_Mass-{act_m.replace(' ', '_')}"

    layer_size = [2] + [n_neurons] * n_layers + [3]
    net_heat = dde.nn.FNN(layer_size, act_h, "Glorot uniform").to(DEVICE)
    net_mass = dde.nn.FNN(layer_size, act_m, "Glorot uniform").to(DEVICE)

    # --- Hard Constraint en x = 0 pour l'humidité relative ---
    def output_transform_mass(inputs, outputs):
        x = inputs[:, 0:1]
        phi = phi_e + (1.0 - torch.exp(-x / 0.01)) * outputs[:, 0:1]
        return torch.cat([phi, outputs[:, 1:]], dim=1)

    net_mass.apply_output_transform(output_transform_mass)

    # --- Définition des PDE couplées (closures liées à net_mass et net_heat) ---
    def diff_clamp(x, min_val=0.01, max_val=0.995):
        clamped = torch.clamp(x, min_val, max_val)
        return x + (clamped - x).detach()

    def pde_heat(x: torch.Tensor, y: torch.Tensor):
        T_star = y[:, 0:1]
        q_cond = y[:, 1:2]
        q_vap = y[:, 2:3]

        out_mass = net_mass(x)
        phi = out_mass[:, 0:1]

        T_phys = denorm_T(T_star)
        w_phys = get_w_torch(phi)

        keff_n = thermal_conductivity_k_torch(w_phys) / k_ref
        Cp_eff_n = Cp_eff_torch(w_phys) / Cp_ref
        dp_n = delta_p_torch(w_phys) / dp_ref
        psat_n = p_sat(T_phys) / psat_ref

        dT_dx = dde.grad.jacobian(y, x, i=0, j=0)
        dT_dt = dde.grad.jacobian(y, x, i=0, j=1)
        dqcond_dx = dde.grad.jacobian(y, x, i=1, j=0)
        dqvap_dx = dde.grad.jacobian(y, x, i=2, j=0)

        B = phi * psat_n
        dB_dx = dde.grad.jacobian(B, x, i=0, j=0)

        res_fourier = q_cond - keff_n * dT_dx
        res_qvap = q_vap - dp_n * dB_dx
        res_energy = Cp_eff_n * dT_dt - Fo_heat * dqcond_dx - Pi_latent * dqvap_dx

        return [res_fourier, res_qvap, res_energy]

    def pde_mass(x: torch.Tensor, y: torch.Tensor):
        phi = y[:, 0:1]
        J_liq = y[:, 1:2]
        J_vap = y[:, 2:3]

        phi_safe = diff_clamp(phi, 0.001, 0.995)
        overshoot_penalty = 50.0 * (F.relu(phi - 0.995) + F.relu(0.001 - phi))

        w_phys = get_w_torch(phi_safe)
        w_star = w_phys / w_ref

        with torch.no_grad():
            out_heat = net_heat(x)
            T_star_frz = out_heat[:, 0:1]
        T_phys = denorm_T(T_star_frz)

        Dw_n = Dw_torch(w_phys) / Dw_ref
        dp_n = delta_p_torch(w_phys) / dp_ref
        psat_n = p_sat(T_phys) / psat_ref

        dw_dx = dde.grad.jacobian(w_star, x, i=0, j=0)
        dw_dt = dde.grad.jacobian(w_star, x, i=0, j=1)
        dJliq_dx = dde.grad.jacobian(y, x, i=1, j=0)
        dJvap_dx = dde.grad.jacobian(y, x, i=2, j=0)

        B = phi_safe * psat_n
        dB_dx = dde.grad.jacobian(B, x, i=0, j=0)

        res_liq = J_liq - Dw_n * dw_dx
        res_vap = J_vap - dp_n * dB_dx
        res_cons = dw_dt - Fo_mass_liq * dJliq_dx - Fo_mass_vap * dJvap_dx + overshoot_penalty

        return [res_liq, res_vap, res_cons]

    # --- Maillage et ancrages ---
    N_domain = 10000
    N_boundary = 1000
    N_initial = 1000
    N_boundary_m = 500
    N_initial_m = 500

    x_anchors = np.linspace(0, 0.02, num=100)
    t_anchors = np.linspace(0, 1, num=100)
    X_anc, T_anc = np.meshgrid(x_anchors, t_anchors)
    anchors_mass = np.column_stack((X_anc.ravel(), T_anc.ravel()))

    data_heat = dde.data.TimePDE(
        geomtime, pde_heat, [ic_T, bc_T_left, bc_T_right],
        num_domain=N_domain, num_boundary=N_boundary, num_initial=N_initial,
    )
    model_heat = dde.Model(data_heat, net_heat)
    model_heat.compile("adam", lr=lr, loss_weights=[1.0] * 6)

    data_mass = dde.data.TimePDE(
        geomtime, pde_mass, [ic_phi, bc_phi_right],
        num_domain=N_domain, num_boundary=N_boundary_m, num_initial=N_initial_m, anchors=anchors_mass
    )
    model_mass = dde.Model(data_mass, net_mass)
    model_mass.compile("adam", lr=lr, loss_weights=[1.0] * 5)

    relobralo_heat = ReLoBRaLoCallback(num_losses=6, rho=0.99, display_every=1000)
    relobralo_mass = ReLoBRaLoCallback(num_losses=5, alpha=0.999, temperature=0.1, rho=0.9999, display_every=1000)

    t_eval_days = [7, 30, 365]
    entry = {
        "act_heat": act_h, "act_mass": act_m,
        "l2_T": float("inf"), "l2_w": float("inf"), "l2_mean": float("inf"),
        "l2_mean_adam": float("inf"), "total_loss": float("inf"),
        "time_s": 0.0, "status": "Running", "completed": False,
        "saved_results_excel": "", "saved_losses_excel": "",
    }
    for d in t_eval_days:
        entry[f"l2_T_{d}d"] = float("inf")
        entry[f"l2_w_{d}d"] = float("inf")
        entry[f"l2_mean_{d}d"] = float("inf")

    adam_diverged = False
    status_str = "Adam + L-BFGS OK"
    raw_loss_h, raw_loss_m = float("inf"), float("inf")
    transition_step = n_cycles * iters_per_cycle

    # --- ÉTAPE A : CYCLES ADAM ---
    try:
        for cycle in range(n_cycles):
            model_heat.train(iterations=iters_per_cycle, callbacks=[relobralo_heat], display_every=100, verbose=0)
            model_mass.train(iterations=iters_per_cycle, callbacks=[relobralo_mass], display_every=100, verbose=0)

            raw_loss_h = raw_loss(model_heat)
            raw_loss_m = raw_loss(model_mass)

            print(f"  [Adam] Cycle {cycle+1:2d}/{n_cycles} | Loss Heat: {raw_loss_h:.2e} | Loss Mass: {raw_loss_m:.2e}")

            if np.isnan(raw_loss_h) or np.isnan(raw_loss_m) or np.isinf(raw_loss_h) or np.isinf(raw_loss_m):
                print("  [!] DIVERGENCE pendant Adam ! Arrêt de cette combinaison.")
                adam_diverged = True
                status_str = "Crash Adam (NaN)"
                break
    except RuntimeError as e:
        print(f"  [!] Erreur d'exécution pendant Adam : {e}")
        adam_diverged = True
        status_str = "Crash Adam"

    # --- ÉTAPE INTERMÉDIAIRE : ÉVALUATION L2 APRÈS ADAM & FILTRAGE L-BFGS ---
    run_lbfgs = False
    l2_T_adam, l2_w_adam, l2_mean_adam = float("inf"), float("inf"), float("inf")

    if not adam_diverged:
        day_eval_adam = evaluate_l2_by_day(model_heat, model_mass, t_days=t_eval_days)
        l2_T_adam = day_eval_adam["l2_T_global"]
        l2_w_adam = day_eval_adam["l2_w_global"]
        l2_mean_adam = day_eval_adam["l2_mean_global"]

        entry["l2_T"] = finite_or_inf(l2_T_adam)
        entry["l2_w"] = finite_or_inf(l2_w_adam)
        entry["l2_mean"] = finite_or_inf(l2_mean_adam)
        entry["l2_mean_adam"] = finite_or_inf(l2_mean_adam)
        entry["total_loss"] = finite_or_inf(raw_loss_h + raw_loss_m)
        for d, d_metrics in day_eval_adam["per_day"].items():
            entry[f"l2_T_{d}d"] = finite_or_inf(d_metrics["l2_T"])
            entry[f"l2_w_{d}d"] = finite_or_inf(d_metrics["l2_w"])
            entry[f"l2_mean_{d}d"] = finite_or_inf(d_metrics["l2_mean"])

        print(f"  [Post-Adam] L2 Heat (%): {l2_T_adam:.4e} | L2 Mass (%): {l2_w_adam:.4e} | L2 Moyenne (%): {l2_mean_adam:.4e}")

        run_lbfgs, median_l2 = check_median_filter(
            top_per_stage, "Adam", l2_mean_adam, act_h, act_m, use_filter=use_filter
        )
        med_txt = f"{median_l2:.4e}%" if median_l2 is not None else "n/a (top-6 incomplet)"
        print(f"  [Filtre L-BFGS] L2 Adam : {l2_mean_adam:.4e}% | Médiane réf : {med_txt} -> {'OK' if run_lbfgs else 'IGNORÉ'}")

        if not run_lbfgs:
            status_str = f"Filtered Adam (L2={l2_mean_adam:.3e}%)"
            entry["status"] = status_str

    # --- ÉTAPE B : FINE-TUNING L-BFGS (avec transfert des poids de ReLoBRaLo) ---
    if not adam_diverged and run_lbfgs:
        print("  -> Passage au Fine-Tuning L-BFGS...")
        backup_heat_weights = copy.deepcopy(net_heat.state_dict())
        backup_mass_weights = copy.deepcopy(net_mass.state_dict())

        final_weights_heat = relobralo_heat.lambdas.tolist()
        final_weights_mass = relobralo_mass.lambdas.tolist()

        try:
            model_heat.compile("L-BFGS", loss_weights=final_weights_heat)
            model_heat.train(verbose=0)

            model_mass.compile("L-BFGS", loss_weights=final_weights_mass)
            model_mass.train(verbose=0)

            loss_h_lbfgs = float(np.sum(model_heat.train_state.loss_train))
            loss_m_lbfgs = float(np.sum(model_mass.train_state.loss_train))
            if np.isnan(loss_h_lbfgs) or np.isnan(loss_m_lbfgs):
                raise RuntimeError("L-BFGS a produit des NaN")
            raw_loss_h = raw_loss(model_heat)
            raw_loss_m = raw_loss(model_mass)
            print(f"  [L-BFGS terminé] Loss pondérée Heat: {loss_h_lbfgs:.2e} | Mass: {loss_m_lbfgs:.2e}")

        except Exception as e:
            print(f"  [!] L-BFGS a échoué ({e}). Restauration des poids de la fin d'Adam !")
            net_heat.load_state_dict(backup_heat_weights)
            net_mass.load_state_dict(backup_mass_weights)
            status_str = "Adam OK (L-BFGS Crash)"

    elapsed = time.time() - start_time

    # --- ÉTAPE C : ÉVALUATION FINALE L2, EXPORT EXCEL ET TRACÉ DES 3 PDF ---
    if not adam_diverged:
        if run_lbfgs:
            day_eval_final = evaluate_l2_by_day(model_heat, model_mass, t_days=t_eval_days)
            l2_T = day_eval_final["l2_T_global"]
            l2_w = day_eval_final["l2_w_global"]
            l2_mean = day_eval_final["l2_mean_global"]
            entry.update(
                l2_T=finite_or_inf(l2_T),
                l2_w=finite_or_inf(l2_w),
                l2_mean=finite_or_inf(l2_mean),
                total_loss=finite_or_inf(raw_loss_h + raw_loss_m),
                status=status_str,
                completed=True,
            )
            for d, d_metrics in day_eval_final["per_day"].items():
                entry[f"l2_T_{d}d"] = finite_or_inf(d_metrics["l2_T"])
                entry[f"l2_w_{d}d"] = finite_or_inf(d_metrics["l2_w"])
                entry[f"l2_mean_{d}d"] = finite_or_inf(d_metrics["l2_mean"])
        else:
            l2_T, l2_w, l2_mean = l2_T_adam, l2_w_adam, l2_mean_adam

        if save_data:
            res_xlsx = export_pinn_1001pts_excel(
                model_heat, model_mass, act_h, act_m, N_pts=1001, out_dir=data_dir
            )
            loss_xlsx = export_losses_coupled_excel(
                model_heat, model_mass, act_name=act_tag, out_dir=data_dir
            )
            entry["saved_results_excel"] = str(Path(res_xlsx).relative_to(BASE_DIR))
            entry["saved_losses_excel"] = str(Path(loss_xlsx).relative_to(BASE_DIR))

            if show_plot:
                title = f"Test {idx}/{total_combos} : Heat='{act_h}' | Mass='{act_m}' [{status_str}] ({elapsed:.1f}s)"
                _, _, pdf1 = plot_results_from_excel(
                    excel_file=res_xlsx,
                    title_prefix="",
                    act_name=act_tag,
                    show_plot=False,
                    out_dir=plots_dir,
                )
                pdf2 = plot_spatial_l2_error_hybrid(
                    excel_file=res_xlsx,
                    act_name=act_tag,
                    show_plot=False,
                    out_dir=plots_dir,
                )
                pdf3 = plot_total_loss_from_excel(
                    excel_file=loss_xlsx,
                    act_name=act_tag,
                    transition_step=transition_step,
                    show_plot=False,
                    out_dir=plots_dir,
                )
                print(f"  [PDF 1] {pdf1}")
                print(f"  [PDF 2] {pdf2}")
                print(f"  [PDF 3] {pdf3}")

        print(f"  [Résultat Final] Temps: {elapsed:.2f}s | L2 Heat (%): {l2_T:.4e} | L2 Mass (%): {l2_w:.4e} | L2 Moyenne (%): {l2_mean:.4e}")
    else:
        entry["status"] = status_str
        print(f"  [Résultat Final] Échec en {elapsed:.2f}s ({status_str})")

    entry["time_s"] = round(elapsed, 2)

    del model_heat, model_mass, net_heat, net_mass, data_heat, data_mass
    del relobralo_heat, relobralo_mass
    free_memory()
    return entry


def regenerate_all_plots_from_saved(data_dir: Path, plots_dir: Path, transition_step: int = 20000) -> None:
    """
    Parcourt tous les fichiers Excel sauvegardés dans `data_dir` et régénère
    les 3 graphiques PDF dans `plots_dir` sans relancer d'entraînement.
    """
    if not data_dir.exists():
        print(f"[!] Aucun dossier de données trouvé : {data_dir}")
        return

    res_files = sorted(data_dir.glob("Resultats_PINN_*_N1001.xlsx"))
    loss_files = sorted(data_dir.glob("valeurs_losses_coupled_*.xlsx"))

    if not res_files and not loss_files:
        print(f"[!] Aucun fichier Excel trouvé dans {data_dir}")
        return

    for res_xlsx in res_files:
        act_tag = res_xlsx.stem.replace("Resultats_PINN_", "").replace("_N1001", "")
        _, _, pdf1 = plot_results_from_excel(
            excel_file=str(res_xlsx),
            act_name=act_tag,
            show_plot=False,
            out_dir=plots_dir,
        )
        pdf2 = plot_spatial_l2_error_hybrid(
            excel_file=str(res_xlsx),
            act_name=act_tag,
            show_plot=False,
            out_dir=plots_dir,
        )
        print(f"[PDF 1] {pdf1}")
        print(f"[PDF 2] {pdf2}")

    for loss_xlsx in loss_files:
        act_tag = loss_xlsx.stem.replace("valeurs_losses_coupled_", "")
        pdf3 = plot_total_loss_from_excel(
            excel_file=str(loss_xlsx),
            act_name=act_tag,
            transition_step=transition_step,
            show_plot=False,
            out_dir=plots_dir,
        )
        print(f"[PDF 3] {pdf3}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--act_h", type=str, default=None)
    parser.add_argument("--act_m", type=str, default=None)
    parser.add_argument("--idx", type=int, default=1)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--state_file", type=str, default=str(BASE_DIR / "top6_state.json"))
    parser.add_argument("--out_file", type=str, default=str(BASE_DIR / "last_run_result.json"))
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_neurons", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no_filter", action="store_true",
                        help="Désactive l'élimination par filtre médian")
    parser.add_argument("--save", action="store_true",
                        help="Sauvegarde les 2 fichiers Excel dans results_data/")
    parser.add_argument("--plot", action="store_true",
                        help="Génère les 3 graphiques PDF depuis les fichiers Excel sauvegardés")
    parser.add_argument("--plot_only", action="store_true",
                        help="Régénère tous les PDF depuis results_data/ sans lancer d'entraînement")
    parser.add_argument("--transition_step", type=int, default=20000)
    parser.add_argument("--data_dir", type=str, default=str(BASE_DIR / "results_data"))
    parser.add_argument("--plots_dir", type=str, default=str(BASE_DIR / "plots"))
    args = parser.parse_args()

    if args.plot_only:
        regenerate_all_plots_from_saved(
            Path(args.data_dir), Path(args.plots_dir), transition_step=args.transition_step
        )
        sys.exit(0)

    if not args.act_h or not args.act_m:
        parser.error("--act_h et --act_m sont requis sauf avec --plot_only")

    if os.path.exists(args.state_file):
        with open(args.state_file, "r") as f:
            top_per_stage = json.load(f)
    else:
        top_per_stage = {"Adam": []}

    res_entry = run_coupled_combination(
        act_h=args.act_h,
        act_m=args.act_m,
        idx=args.idx,
        total_combos=args.total,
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
