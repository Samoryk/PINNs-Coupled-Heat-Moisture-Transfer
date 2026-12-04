"""
run_one_combo.py
================
Exécute UNE seule combinaison (activation Heat, activation Mass) avec le curriculum
temporel 30j -> 180j -> 365j (métriques L2 calculées sur T et phi uniquement),
sauvegarde les Excel si --save est actif, génère les 3 plots PDF si --plot est actif,
puis se ferme : tout est libéré (RAM / VRAM MPS).

Appelé par benchmark_master.py. Test manuel :
    python run_one_combo.py --act_h tanh --act_m tanh --idx 1 --total 1 --no_filter --save --plot
"""
import argparse
import sys

from pinn_common import *  # noqa: F401,F403

PHASES = [
    # clé d'état, libellé, échéance (jours), bande x* (A) pour le raffinement adaptatif
    ("Phase 1", "Phase 1 : [0 -> 30j]",  30.0,  (0.04, 0.0997)),
    ("Phase 2", "Phase 2 : [0 -> 180j]", 180.0, (0.02, 0.0997)),
    ("Phase 3", "Phase 3 : [0 -> 365j]", 365.0, (0.005, 0.0997)),
]


def run_curriculum_combination(act_h, act_m, idx, total_combos, top_6_per_phase,
                               n_layers=4, n_neurons=64,
                               iters_phase1_30d=20000,
                               iters_phase2_180d=20000,
                               iters_phase3_365d=20000,
                               iters_per_chunk=1000, display_freq=1000,
                               save_data=False, show_plot=False, use_filter=True,
                               data_dir=None, plots_dir=None):
    """
    Entraîne un couple (nh, nm) avec le curriculum causal, applique le filtre médian
    à la fin de chaque phase Adam (basé sur T et phi uniquement), puis L-BFGS.
    """
    t0 = time.time()
    print(f"\n########## Combinaison {idx}/{total_combos} : Heat={act_h} | Mass={act_m} ##########")
    load_reference_data(strict=True)

    if show_plot:
        save_data = True

    data_dir = Path(data_dir) if data_dir is not None else (BASE_DIR / "results_data")
    plots_dir = Path(plots_dir) if plots_dir is not None else (BASE_DIR / "plots")
    act_tag = f"Heat-{act_h.replace(' ', '_')}_Mass-{act_m.replace(' ', '_')}"

    lr_h, lr_m = 1e-4, 2e-4
    seed_everything(SEED)

    layer_size = [2] + [n_neurons] * n_layers + [3]
    nh = MultiOutputHeavisideNet(
        layer_size=layer_size, activation=act_h,
        kernel_initializer="Glorot uniform",
        x_interface=x_int, output_type="heat").to(DEVICE)
    nm = MultiOutputHeavisideNet(
        layer_size=layer_size, activation=act_m,
        kernel_initializer="Glorot uniform",
        x_interface=x_int, output_type="mass").to(DEVICE)

    curriculum_state = {"t_max_active": 30.0 / T_MAX_DAYS}

    t_max_1an = float(t_max) * RATIO_1Y if float(t_max) < 1e7 else float(t_max)
    ratio_time = t_max_1an / float(t_max)

    # --- Maillage d'ancrage ---
    x_phys_A = np.linspace(0.0, 0.0998, 130)
    x_phys_B = np.linspace(0.1002, 0.150, 45)
    x_star_grid = to_x_star_coord(np.unique(np.concatenate([x_phys_A, x_phys_B])))

    t_grid_1m = np.linspace(0.0, 30.0 / T_MAX_DAYS, 25)
    t_grid_6m = np.linspace(30.0 / T_MAX_DAYS, 180.0 / T_MAX_DAYS, 20)
    t_grid_1y = np.linspace(180.0 / T_MAX_DAYS, 1.0, 20)
    t_star_grid = np.unique(np.concatenate([t_grid_1m, t_grid_6m, t_grid_1y]))

    X_g, T_g = np.meshgrid(x_star_grid, t_star_grid)
    anchors_all = np.column_stack([X_g.ravel(), T_g.ravel()])

    # Points d'interface denses
    t_int_dense = np.unique(np.concatenate([
        np.linspace(0.0, 30.0 / T_MAX_DAYS, 500),
        np.linspace(30.0 / T_MAX_DAYS, 1.0, 700)
    ])).reshape(-1, 1)
    X_int_dense = np.hstack([np.full_like(t_int_dense, float(x_int)), t_int_dense])
    zeros_int_dense = np.zeros((len(X_int_dense), 1))

    # ================= HEAT =================
    scale_A = A_L / L_tot
    scale_B = B_L / L_tot

    A_Fo_heat_1y = A_Fo_heat * ratio_time
    A_Pi_latent_1y = A_Pi_latent * ratio_time
    B_Fo_heat_1y = B_Fo_heat * ratio_time
    B_Pi_latent_1y = B_Pi_latent * ratio_time

    def pde_h(x, y):
        T_star = y[:, 0:1]
        q_cond = y[:, 1:2]
        q_vap = y[:, 2:3]
        x_star = x[:, 0:1]
        t_star = x[:, 1:2]

        mask_A = (x_star <= x_int).float()
        mask_B = 1.0 - mask_A

        t_lim = curriculum_state["t_max_active"]
        mask_t = (t_star <= t_lim).float()

        with torch.no_grad():
            phi = torch.clamp(nm(x)[:, 0:1], 0.01, 0.999)

        T_phys = T_star * delta_T + T_min
        w_phys = w_from_phi_zone(phi, x_star)

        keff_n = k_eff_zone_n(w_phys, x_star)
        Cp_n = Cp_eff_zone_n(w_phys, x_star)
        dp_n = delta_p_zone_n(w_phys, x_star)
        psat_n = p_sat(T_phys) / psat_ref

        dT_dx = dde.grad.jacobian(y, x, i=0, j=0)
        dT_dt = dde.grad.jacobian(y, x, i=0, j=1)
        dqcond_dx = dde.grad.jacobian(y, x, i=1, j=0)
        dqvap_dx = dde.grad.jacobian(y, x, i=2, j=0)

        B = phi * psat_n
        dB_dx = dde.grad.jacobian(B, x, i=0, j=0)

        res_fourier_A = q_cond - scale_A * keff_n * dT_dx
        res_fourier_B = q_cond - scale_B * keff_n * dT_dx

        res_qvap_A = q_vap - scale_A * dp_n * dB_dx
        res_qvap_B = q_vap - scale_B * dp_n * dB_dx

        res_energy_A = (Cp_n * dT_dt - scale_A * (A_Fo_heat_1y * dqcond_dx + A_Pi_latent_1y * dqvap_dx)) / ratio_time
        res_energy_B = (Cp_n * dT_dt - scale_B * (B_Fo_heat_1y * dqcond_dx + B_Pi_latent_1y * dqvap_dx)) / ratio_time

        return [res_fourier_A * mask_A * mask_t, res_fourier_B * mask_B * mask_t,
                res_qvap_A * mask_A * mask_t,    res_qvap_B * mask_B * mask_t,
                res_energy_A * mask_A * mask_t,  res_energy_B * mask_B * mask_t]

    def psi_T_continuity(x, y, _):
        t = x[:, 1:2]
        mask_t = (t <= curriculum_state["t_max_active"]).float()
        inp = torch.cat([torch.full_like(t, x_int), t], dim=1)
        return (nh.net_B(inp)[:, 0:1] - nh.net_A(inp)[:, 0:1]) * mask_t

    def psi_flux_T(x, y, _):
        t_coord = x[:, 1:2]
        mask_t = (t_coord <= curriculum_state["t_max_active"]).float()
        inp_i = torch.cat([torch.full_like(t_coord, x_int), t_coord], dim=1)

        out_A = nh.net_A(inp_i)
        out_B = nh.net_B(inp_i)

        q_cond_A, q_vap_A = out_A[:, 1:2], out_A[:, 2:3]
        q_cond_B, q_vap_B = out_B[:, 1:2], out_B[:, 2:3]

        res = (q_cond_A
               + (Lv * A_dp_ref * psat_ref / (A_k_ref * delta_T)) * q_vap_A
               - (B_k_ref * A_L / (A_k_ref * B_L)) * q_cond_B
               - (Lv * B_dp_ref * psat_ref * A_L / (B_L * A_k_ref * delta_T)) * q_vap_B)
        return res * mask_t

    def bc_heat_left(x, y, _):
        t_star = x[:, 1:2]
        mask_t = (t_star <= curriculum_state["t_max_active"]).float()
        T_star, q_cond, q_vap = y[:, 0:1], y[:, 1:2], y[:, 2:3]
        Te_e = 30.0 + 273.15
        Bi_A = (A_h * A_L) / A_k_ref
        coeff_vap_A = (Lv * A_dp_ref * psat_ref) / (A_k_ref * delta_T)
        return (q_cond + coeff_vap_A * q_vap - Bi_A * (T_star - normalized_T(Te_e))) * mask_t

    def bc_heat_right(x, y, _):
        t_star = x[:, 1:2]
        mask_t = (t_star <= curriculum_state["t_max_active"]).float()
        T_star, q_cond, q_vap = y[:, 0:1], y[:, 1:2], y[:, 2:3]
        Te_i = 20.0 + 273.15
        Bi_B = (B_h * B_L) / B_k_ref
        coeff_vap_B = (Lv * B_dp_ref * psat_ref) / (B_k_ref * delta_T)
        return (q_cond + coeff_vap_B * q_vap - Bi_B * (normalized_T(Te_i) - T_star)) * mask_t

    ic_T = dde.icbc.IC(geomtime, lambda x: np.full((x.shape[0], 1), 0),
                       lambda _, on_initial: on_initial, component=0)
    bc_int_T_cont = dde.icbc.PointSetOperatorBC(X_int_dense, zeros_int_dense, psi_T_continuity)
    bc_int_flux_T = dde.icbc.PointSetOperatorBC(X_int_dense, zeros_int_dense, psi_flux_T)
    bc_T_left = dde.icbc.OperatorBC(geomtime, bc_heat_left, bc_left)
    bc_T_right = dde.icbc.OperatorBC(geomtime, bc_heat_right, bc_right)

    data_h = dde.data.TimePDE(
        geomtime, pde_h,
        [ic_T, bc_int_T_cont, bc_int_flux_T, bc_T_left, bc_T_right],
        num_domain=3500, num_boundary=1200,
        num_initial=1500, anchors=anchors_all)

    # ================= MASS =================
    def diff_clamp(x, min_val=0.01, max_val=0.995):
        clamped = torch.clamp(x, min_val, max_val)
        return x + (clamped - x).detach()

    Fo_liq_A_1y = float(A_Dw_ref * t_max_1an / (L_tot ** 2))
    Fo_vap_A_1y = float(A_dp_ref * psat_ref * t_max_1an / (A_w_max * L_tot ** 2))
    Fo_vap_B_1y = float(B_dp_ref * psat_ref * t_max_1an / (B_w_max * L_tot ** 2))

    def pde_m(x, y):
        phi = y[:, 0:1]
        J_liq = y[:, 1:2]
        J_vap = y[:, 2:3]
        x_star = x[:, 0:1]
        t_star = x[:, 1:2]

        mask_A = (x_star <= x_int).float()
        mask_B = 1.0 - mask_A

        t_lim = curriculum_state["t_max_active"]
        mask_t = (t_star <= t_lim).float()

        T_star = nh(x)[:, 0:1]

        phi_safe = diff_clamp(phi, 0.01, 0.995)
        overshoot_penalty = 50.0 * (F.relu(phi - 0.995) + F.relu(0.001 - phi))

        T_phys = T_star * delta_T + T_min
        psat_n = p_sat(T_phys) / psat_ref

        w_phys_A = A_w_from_phi(phi_safe)
        w_phys_B = B_w_from_phi(phi_safe)
        w_star_A = w_phys_A / A_w_max
        w_star_B = w_phys_B / B_w_max

        w_phys = torch.where(x_star <= x_int, w_phys_A, w_phys_B)
        Dw_n = Dw_zone_n(w_phys, x_star)
        dp_n = delta_p_zone_n(w_phys, x_star)

        dwA_dx = dde.grad.jacobian(w_star_A, x, i=0, j=0)
        dwA_dt = dde.grad.jacobian(w_star_A, x, i=0, j=1)
        dwB_dt = dde.grad.jacobian(w_star_B, x, i=0, j=1)
        dJliq_dx = dde.grad.jacobian(y, x, i=1, j=0)
        dJvap_dx = dde.grad.jacobian(y, x, i=2, j=0)

        B = phi_safe * psat_n
        dB_dx = dde.grad.jacobian(B, x, i=0, j=0)

        res_liq_A = (J_liq - Dw_n * dwA_dx) * mask_A * mask_t
        res_liq_B = J_liq * mask_B * mask_t

        res_vap_A = (J_vap - dp_n * dB_dx) * mask_A * mask_t
        res_vap_B = (J_vap - dp_n * dB_dx) * mask_B * mask_t

        res_cons_A = ((dwA_dt - Fo_liq_A_1y * dJliq_dx - Fo_vap_A_1y * dJvap_dx) / ratio_time
                      + overshoot_penalty) * mask_A * mask_t
        res_cons_B = ((1.0 / Fo_vap_B_1y) * dwB_dt - dJvap_dx + overshoot_penalty) * mask_B * mask_t

        return [res_liq_A, res_liq_B,
                res_vap_A, res_vap_B,
                res_cons_A, res_cons_B]

    def psi_flux_vap(x, y, _):
        t = x[:, 1:2]
        mask_t = (t <= curriculum_state["t_max_active"]).float()
        inp = torch.cat([torch.full_like(t, x_int), t], dim=1).to(DEVICE)

        raw_A, raw_B = nm.net_A(inp), nm.net_B(inp)
        Jliq_A, Jvap_A = raw_A[:, 1:2], raw_A[:, 2:3]
        Jvap_B = raw_B[:, 2:3]

        res = (Jliq_A
               + (A_dp_ref * psat_ref / (A_Dw_ref * A_w_max)) * Jvap_A
               - (B_dp_ref * psat_ref / (A_Dw_ref * A_w_max)) * Jvap_B)
        return res * mask_t

    def psi_Pv_continuity(x, y, _):
        t = x[:, 1:2]
        mask_t = (t <= curriculum_state["t_max_active"]).float()
        inp = torch.cat([torch.full_like(t, x_int), t], dim=1).to(DEVICE)

        phi_neg = nm.net_A(inp)[:, 0:1]
        phi_pos = nm.net_B(inp)[:, 0:1]

        with torch.no_grad():
            T_neg = nh.net_A(inp)[:, 0:1] * delta_T + T_min
            T_pos = nh.net_B(inp)[:, 0:1] * delta_T + T_min

        Pv_neg = phi_neg * p_sat(T_neg) / float(psat_ref)
        Pv_pos = phi_pos * p_sat(T_pos) / float(psat_ref)
        return (Pv_pos - Pv_neg) * mask_t

    def boundary_flux_total(x, y, _):
        t_star = x[:, 1:2]
        mask_t = (t_star <= curriculum_state["t_max_active"]).float()
        Jliq_A, Jvap_A = y[:, 1:2], y[:, 2:3]
        ratio = (A_dp_ref * psat_ref) / (A_Dw_ref * A_w_max)
        return (Jliq_A + ratio * Jvap_A) * mask_t

    def bc_phi_right_exact(x, y, _):
        t_star = x[:, 1:2]
        mask_t = (t_star <= curriculum_state["t_max_active"]).float()
        phi_b = y[:, 0:1]
        with torch.no_grad():
            T_b = nh(x)[:, 0:1] * delta_T + T_min
        Pv_air_int = phi_i * p_sat(torch.as_tensor(Ti, device=x.device))
        phi_target = Pv_air_int / p_sat(T_b)
        return (phi_b - phi_target) * mask_t

    bc_Jvap_total = dde.icbc.OperatorBC(geomtime, boundary_flux_total, bc_left)
    ic_phi = dde.icbc.IC(geomtime, ic_phi_func, lambda _, on_initial: on_initial, component=0)
    bc_int_Pv_cont = dde.icbc.PointSetOperatorBC(X_int_dense, zeros_int_dense, psi_Pv_continuity)
    bc_int_flux_vap = dde.icbc.PointSetOperatorBC(X_int_dense, zeros_int_dense, psi_flux_vap)
    bc_mass_right = dde.icbc.OperatorBC(geomtime, bc_phi_right_exact, bc_right)

    data_m = dde.data.TimePDE(
        geomtime, pde_m,
        [ic_phi, bc_int_Pv_cont, bc_int_flux_vap, bc_Jvap_total, bc_mass_right],
        num_domain=5000, num_boundary=1500,
        num_initial=2500, anchors=anchors_all)

    mh = dde.Model(data_h, nh)
    mm = dde.Model(data_m, nm)

    mh.compile("adam", lr=lr_h, loss_weights=[1.0] * 11)
    mm.compile("adam", lr=lr_m, loss_weights=[1.0] * 11)

    relobralo_h = ReLoBRaLoCallback(num_losses=11, alpha=0.999, temperature=0.1, rho=0.9999,
                                    display_every=display_freq)
    relobralo_m = ReLoBRaLoCallback(num_losses=11, alpha=0.999, temperature=0.1, rho=0.9999,
                                    display_every=display_freq)

    phase_iters_list = [iters_phase1_30d, iters_phase2_180d, iters_phase3_365d]

    entry = {
        "act_heat": act_h, "act_mass": act_m,
        "l2_T": float("inf"), "l2_phi": float("inf"), "mean_curve_T": float("inf"), "mean_curve_phi": float("inf"), "l2_mean": float("inf"),
        "l2_mean_adam": float("inf"), "total_loss": float("inf"),
        "time_s": 0.0, "status": "Running", "completed": False,
        "phase_reached": 0,
        "saved_results_excel": "", "saved_losses_excel": "",
    }

    adam_diverged = False
    filtered = False
    raw_h = raw_m = float("nan")

    # ================= CURRICULUM (Adam) =================
    for (phase_key, phase_name, days, (x_min_rar, x_max_rar)), phase_iters in zip(PHASES, phase_iters_list):
        t_lim = days / T_MAX_DAYS
        curriculum_state["t_max_active"] = t_lim
        relobralo_h.reset_references()
        relobralo_m.reset_references()
        entry["phase_reached"] = int(phase_key[-1])
        print(f"\n==================== {phase_name} (t* <= {t_lim:.3f}) ====================")

        x_cand_A = np.random.uniform(x_min_rar, x_max_rar, 3200)
        x_cand_B = np.random.uniform(0.1003, 0.12, 800)
        x_cand = to_x_star_coord(np.concatenate([x_cand_A, x_cand_B]))
        t_cand = np.random.uniform(0.0, t_lim, 4000)
        X_rar_candidates = np.column_stack([x_cand, t_cand])

        current_iter = 0
        while current_iter < phase_iters:
            for p in nh.parameters():
                p.requires_grad_(True)
            mh.train(iterations=iters_per_chunk, callbacks=[relobralo_h], display_every=100, verbose=0)

            for p in nh.parameters():
                p.requires_grad_(False)
            mm.train(iterations=iters_per_chunk, callbacks=[relobralo_m], display_every=100, verbose=0)
            current_iter += iters_per_chunk
            raw_h = raw_loss(mh)
            raw_m = raw_loss(mm)
            print(f"  [{phase_name} | Adam {current_iter:5d}/{phase_iters}] "
                  f"Loss Heat: {raw_h:.2e} | Loss Mass: {raw_m:.2e}")

            if np.isnan(raw_h) or np.isnan(raw_m) or np.isinf(raw_h) or np.isinf(raw_m):
                print("  [!] DIVERGENCE pendant Adam !")
                adam_diverged = True
                break

            if current_iter % 4000 == 0:
                err_eqs = mm.predict(X_rar_candidates, operator=pde_m)
                err_cons_AB = np.abs(err_eqs[4]).ravel() + np.abs(err_eqs[5]).ravel()
                top_idx = np.argsort(err_cons_AB)[-150:]
                data_m.add_anchors(X_rar_candidates[top_idx])

        for p in nh.parameters():
            p.requires_grad_(True)

        if adam_diverged:
            entry["status"] = f"Diverged Adam ({phase_key})"
            break

        # --- Évaluation + filtre médian à la fin de la phase (T et phi uniquement) ---
        l2_phase = evaluate_l2_single_net(nh, nm, max_days=days, verbose=True)
        agg = aggregate_l2_percent(l2_phase)
        entry.update(l2_T=agg["l2_T"], l2_phi=agg["l2_phi"], mean_curve_T=agg["mean_curve_T"], mean_curve_phi=agg["mean_curve_phi"], l2_mean=agg["l2_mean"])
        if phase_key == "Phase 3":
            entry["l2_mean_adam"] = agg["l2_mean"]
        entry["total_loss"] = finite_or_inf(raw_h + raw_m)

        keep_going, median = check_median_filter(
            top_6_per_phase, phase_key, agg["l2_mean"], act_h, act_m, use_filter=use_filter)
        med_txt = f"{median:.3f}%" if median is not None else "n/a (top-6 incomplet)"
        print(f"  [Filtre médian {phase_key}] L2 moyen (T, phi) = {agg['l2_mean']:.3f}% | médiane top-6 = {med_txt}"
              f" -> {'OK' if keep_going else 'ÉLIMINÉE'}")
        if not keep_going:
            filtered = True
            entry["status"] = f"Filtered {phase_key} (L2={agg['l2_mean']:.2f}%)"
            break

    # ================= L-BFGS final (domaine complet [0, 365j]) =================
    if not adam_diverged and not filtered:
        curriculum_state["t_max_active"] = 1.0
        final_w_h = relobralo_h.lambdas.tolist()
        final_w_m = relobralo_m.lambdas.tolist()
        status_h, status_m = "Adam", "Adam"

        for p in nh.parameters():
            p.requires_grad_(True)
        backup_nh = copy.deepcopy(nh.state_dict())
        try:
            mh.compile("L-BFGS", loss_weights=final_w_h)
            mh.train(verbose=0)
            if any(torch.isnan(p).any().item() or torch.isinf(p).any().item() for p in nh.parameters()):
                raise RuntimeError("NaN nh")
            status_h = "L-BFGS OK"
            raw_h = raw_loss(mh)
            print("  -> [L-BFGS HEAT global réussi !]")
        except Exception as e:
            print(f"  -> [!] L-BFGS HEAT échoué ({e}), restauration fin Adam.")
            nh.load_state_dict(backup_nh)
            status_h = "L-BFGS Crash"

        for p in nh.parameters():
            p.requires_grad_(False)
        backup_nm = copy.deepcopy(nm.state_dict())
        try:
            mm.compile("L-BFGS", loss_weights=final_w_m)
            mm.train(verbose=0)
            if any(torch.isnan(p).any().item() or torch.isinf(p).any().item() for p in nm.parameters()):
                raise RuntimeError("NaN nm")
            status_m = "L-BFGS OK"
            raw_m = raw_loss(mm)
            print("  -> [L-BFGS MASS global réussi !]")
        except Exception as e:
            print(f"  -> [!] L-BFGS MASS échoué ({e}), restauration fin Adam.")
            nm.load_state_dict(backup_nm)
            status_m = "L-BFGS Crash"
        finally:
            for p in nh.parameters():
                p.requires_grad_(True)

        l2_final = evaluate_l2_single_net(nh, nm, max_days=None, verbose=True)
        agg = aggregate_l2_percent(l2_final)
        entry.update(l2_T=agg["l2_T"], l2_phi=agg["l2_phi"], mean_curve_T=agg["mean_curve_T"], mean_curve_phi=agg["mean_curve_phi"], l2_mean=agg["l2_mean"],
                     total_loss=finite_or_inf(raw_h + raw_m),
                     status=f"H:{status_h} | M:{status_m}", completed=True)

        if save_data:
            res_xlsx = export_profiles_to_excel(nh, nm, str(data_dir / f"Resultats_PINN_{act_tag}.xlsx"))
            loss_xlsx = export_losses_to_excel(mh, mm, str(data_dir / f"valeurs_losses_coupled_{act_tag}.xlsx"))
            entry["saved_results_excel"] = str(Path(res_xlsx).relative_to(BASE_DIR))
            entry["saved_losses_excel"] = str(Path(loss_xlsx).relative_to(BASE_DIR))

        if show_plot:
            # Plot 1 : Comparaison par pas de temps (30 days, 180 days, 365 days)
            evaluate_and_plot_all(
                nh, nm, verbose=True, plot=True, save_pdf=True,
                act_name=act_tag, out_dir=plots_dir
            )
            # Plot 2 : Historique des Total Loss du curriculum + L-BFGS
            p1 = iters_phase1_30d
            p2 = p1 + iters_phase2_180d
            p3 = p2 + iters_phase3_365d
            loss_xlsx_path = data_dir / f"valeurs_losses_coupled_{act_tag}.xlsx"
            plot_curriculum_total_loss_from_excel(
                excel_file=str(loss_xlsx_path),
                act_name=act_tag,
                phase_steps=(p1, p2, p3),
                ylim=(10 ** -4.5, 1e1),
                show_plot=False,
                out_dir=plots_dir,
            )
            # Plot 3 : Erreur spatiale L2 (%) pour T et phi
            plot_spatial_l2_error_all(
                nh, nm, verbose=True, save_pdf=True, show_plot=False,
                act_name=act_tag, out_dir=plots_dir
            )

    entry["time_s"] = round(time.time() - t0, 1)
    print(f"  => {entry['status']} | Moyenne courbe l2 mean (T, phi) = {entry['l2_mean']:.3f}% | {entry['time_s']:.0f}s")

    del mh, mm, nh, nm, data_h, data_m
    free_memory()
    return entry


def regenerate_all_plots_from_saved(data_dir: Path, plots_dir: Path, iters_per_phase: int = 20000) -> None:
    """Régénère les 3 séries de graphiques PDF à partir des fichiers Excel sauvegardés."""
    if not data_dir.exists():
        print(f"[!] Aucun dossier de données trouvé : {data_dir}")
        return

    for res_xlsx in sorted(data_dir.glob("Resultats_PINN_*.xlsx")):
        act_tag = res_xlsx.stem.replace("Resultats_PINN_", "")
        plot_profiles_and_spatial_from_excel(str(res_xlsx), act_name=act_tag, out_dir=plots_dir)

    p1 = iters_per_phase
    p2 = 2 * iters_per_phase
    p3 = 3 * iters_per_phase
    for loss_xlsx in sorted(data_dir.glob("valeurs_losses_coupled_*.xlsx")):
        act_tag = loss_xlsx.stem.replace("valeurs_losses_coupled_", "")
        plot_curriculum_total_loss_from_excel(
            excel_file=str(loss_xlsx),
            act_name=act_tag,
            phase_steps=(p1, p2, p3),
            ylim=(10 ** -4.5, 1e1),
            show_plot=False,
            out_dir=plots_dir,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--act_h", type=str, default=None)
    parser.add_argument("--act_m", type=str, default=None)
    parser.add_argument("--idx", type=int, default=1)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--state_file", type=str, default=str(BASE_DIR / "top6_state.json"))
    parser.add_argument("--out_file", type=str, default=str(BASE_DIR / "last_run_result.json"))
    parser.add_argument("--iters", type=int, default=20000)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_neurons", type=int, default=64)
    parser.add_argument("--no_filter", action="store_true",
                        help="Désactive l'élimination par filtre médian")
    parser.add_argument("--save", action="store_true",
                        help="Sauvegarde les fichiers Excel dans results_data/")
    parser.add_argument("--plot", action="store_true",
                        help="Enregistre les graphiques PDF dans plots/")
    parser.add_argument("--plot_only", action="store_true",
                        help="Régénère tous les PDF depuis results_data/ sans lancer d'entraînement")
    parser.add_argument("--data_dir", type=str, default=str(BASE_DIR / "results_data"))
    parser.add_argument("--plots_dir", type=str, default=str(BASE_DIR / "plots"))
    args = parser.parse_args()

    if args.plot_only:
        regenerate_all_plots_from_saved(
            Path(args.data_dir), Path(args.plots_dir), iters_per_phase=args.iters
        )
        sys.exit(0)

    if not args.act_h or not args.act_m:
        parser.error("--act_h et --act_m sont requis sauf avec --plot_only")

    if os.path.exists(args.state_file):
        with open(args.state_file, "r") as f:
            top_6_per_phase = json.load(f)
    else:
        top_6_per_phase = {"Phase 1": [], "Phase 2": [], "Phase 3": []}

    res_entry = run_curriculum_combination(
        act_h=args.act_h,
        act_m=args.act_m,
        idx=args.idx,
        total_combos=args.total,
        top_6_per_phase=top_6_per_phase,
        n_layers=args.n_layers,
        n_neurons=args.n_neurons,
        iters_phase1_30d=args.iters,
        iters_phase2_180d=args.iters,
        iters_phase3_365d=args.iters,
        iters_per_chunk=min(1000, args.iters),
        save_data=args.save,
        show_plot=args.plot,
        use_filter=not args.no_filter,
        data_dir=Path(args.data_dir),
        plots_dir=Path(args.plots_dir),
    )

    atomic_json_dump(top_6_per_phase, args.state_file)
    atomic_json_dump(res_entry, args.out_file)
    sys.exit(0)
