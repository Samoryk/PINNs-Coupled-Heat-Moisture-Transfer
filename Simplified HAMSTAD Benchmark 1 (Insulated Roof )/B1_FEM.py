"""HAMSTAD Benchmark 1 (toit isolé) - script complet, 1 an de simulation."""
from pathlib import Path
import numpy as np
from scipy.interpolate import interp1d
import hamopy.ham_library as ham
from hamopy.classes import Material, Mesh, Boundary, Time
from hamopy.algorithm import calcul

# ======================= MATÉRIAUX =======================
R, Mw, T = 8.314, 0.018, 293.15
Rv = R / Mw


def add_vapor_perm(mat, w_sat, delta_ref, pc_min, pc_max=10**9.5, n=300):
    """Tabule delta_p(w) du benchmark en fonction de HR (interp, log10 dp)."""
    pc = np.logspace(np.log10(pc_min), np.log10(pc_max), n)     # pc > 0 (succion)
    w = mat.w(-pc)                                              # hamopy : p_c négatif
    HR = ham.HR(-pc, T)
    s = 1 - w / w_sat
    dp = (1 / (Rv * T)) * 26.1e-6 / delta_ref * s / (0.503 * s**2 + 0.497)
    idx = np.argsort(HR)                                        # HR croissant
    mat.set_perm_vapor('interp', HR=HR[idx].tolist(), dp=dp[idx].tolist())


# ---------------- A : load bearing ----------------
A = Material('load_bearing', rho=1824., cp=1000.)               # rho*cp = 1.824e6
A.set_conduc(lambda_0=1.5, lambda_m=15.8, lambda_t=0.)
A.set_isotherm('vangenuchten', w_sat=146., l=[1.0], alpha=[8e-8], m=[0.375])
add_vapor_perm(A, 146., 200., pc_min=1e4)
A.set_perm_liquid('exp2',
                  a=[-39.2619, 0.0704, -1.7420e-4, -2.7953e-6, -1.1566e-7, 2.5969e-9],
                  w0=73.)                                       # ln K = sum a_i (w-73)^i

# ---------------- B : insulation ----------------
B = Material('insulation', rho=73.9, cp=1000.)                  # rho*cp = 0.0739e6
B.set_conduc(lambda_0=0.033, lambda_m=0.59, lambda_t=0.)
B.set_isotherm('vangenuchten', w_sat=900., l=[1.0], alpha=[2e-4], m=[0.5])
add_vapor_perm(B, 900., 9.6, pc_min=1e2)
# K = 0 : ne pas appeler set_perm_liquid

# ======================= SIMULATION =======================

PREFIX   = "MonUniv"          # 'Université/Institut' pour le nom des fichiers
N_YEARS  = 1
H_YEAR   = 8760
NBR_ELEM = [96, 48]           # éléments (cubiques) dans A et B
SIZES    = [0.10, 0.05]

# Cibles en heures et libellés pour les noms de fichiers : 30j, 180j et 360j
CIBLES_H = {
    "1mois":  30 * 24,
    "6mois": 180 * 24,
    "1an": 360 * 24,
}

# ---------------- Conditions aux limites ----------------
T_EXT, T_INT = 303.15, 293.15   # 30 °C / 20 °C
HR_INT = 0.5
HR_EXT = 0.5                    # hypothèse : non précisée, peu d'effet (couche C quasi étanche)

clim_ext = Boundary('Fourier', **{"T": T_EXT, "HR": HR_EXT, "h_t": 25., "h_m": 1e-12})
clim_int = Boundary('Fourier', **{"T": T_INT, "HR": HR_INT, "h_t": 7.,  "h_m": 2e-8})
clim = [clim_ext, clim_int]     # clim[0] en x = 0, clim[1] en x = 0.15 m

# ---------------- Maillage ----------------
mesh = Mesh(materials=[A, B], sizes=SIZES, nbr_elements=NBR_ELEM)
x_int = SIZES[0]


# ---------------- Conditions initiales (w et T par couche) ----------------
def pc_from_w(w, w_sat, alpha, n):
    """Pression capillaire (négative, convention hamopy) pour une teneur en eau w (van Genuchten, l=1)."""
    m = 1 - 1 / n
    return -(1 / alpha) * ((w_sat / w)**(1 / m) - 1)**(1 / n)


pc_A = pc_from_w(145.,  146., 8e-8, 1.6)
pc_B = pc_from_w(0.065, 900., 2e-4, 2.0)
T0 = 283.15                                                     # 10 °C


def init_state(x, PC, T):
    return {'x': np.asarray(x), 'PC': np.asarray(PC, float), 'T': np.asarray(T, float)}


init = init_state([0., x_int, x_int + 1e-9, sum(SIZES)], [pc_A, pc_A, pc_B, pc_B], [T0]*4)

# ---------------- Post-traitement ----------------
X_OUT = [0.0167, 0.05, 0.0834, 0.125]                           # 3 points dans A, 1 dans B
t_out_h = np.arange(0, H_YEAR + 1)                              # 0 ... 8760 h
t_out_s = t_out_h * 3600.


def postprocess(res):
    x = res['x']
    iA = x <= x_int + 1e-12
    iB = x >= x_int - 1e-12
    f_t = lambda arr: interp1d(res['t'], arr, axis=0, bounds_error=False,
                               fill_value=(arr[0], arr[-1]))(t_out_s)
    PC, T, PV = f_t(res['PC']), f_t(res['T']), f_t(res['PV'])

    wA = A.w(PC[:, iA], T[:, iA])            # (nt, nodes_A)
    wB = B.w(PC[:, iB], T[:, iB])

    # w(x,t) aux 4 profondeurs demandées
    cols = []
    for xo in X_OUT:
        if xo <= x_int:
            cols.append(interp1d(x[iA], wA, 'cubic', axis=1)(xo))
        else:
            cols.append(interp1d(x[iB], wB, 'cubic', axis=1)(xo))
    W = np.column_stack(cols)

    # Masse d'eau intégrée par couche (kg/m2)
    trapz = getattr(np, 'trapezoid', None) or np.trapz
    M_A = trapz(wA, x[iA], axis=1)
    M_B = trapz(wB, x[iB], axis=1)

    # Flux de chaleur entrant dans la structure depuis l'intérieur (W/m2), face x = 0.15 m
    T_s  = T[:, -1]
    pv_s = PV[:, -1]
    q = clim_int.h_t(0) * (clim_int.T_eq(0) - T_s) \
        + ham.l_lv * clim_int.h_m(0) * (clim_int.p_v(0) - pv_s)   # convection + chaleur latente

    return W, M_A, M_B, q


def exporter_profil_temps_donne(res, cible_h, nom, out_dir, yr=1):
    """Exporte le profil spatial (x, T_sim, HR_sim, w_sim) à un instant donné (en heures)."""
    x = res['x']
    t_cible_s = cible_h * 3600.

    PC_t = interp1d(res['t'], res['PC'], axis=0, bounds_error=False,
                    fill_value=(res['PC'][0], res['PC'][-1]))(t_cible_s)
    T_t  = interp1d(res['t'], res['T'],  axis=0, bounds_error=False,
                    fill_value=(res['T'][0],  res['T'][-1]))(t_cible_s)

    iA = x <= x_int + 1e-12
    w_t = np.empty_like(x)
    w_t[iA] = A.w(PC_t[iA], T_t[iA])
    w_t[~iA] = B.w(PC_t[~iA], T_t[~iA])
    HR_t = ham.HR(PC_t, T_t)
    T_degC = T_t - 273.15

    f_profil = str(out_dir / f"{PREFIX}_Profil_{nom}.txt")
    data = np.column_stack([x, T_degC, HR_t, w_t])

    # Format aligné sur le fichier modèle : x(m) en 16 décimales sci, T_sim en .4f, HR_sim et w_sim en 6 décimales sci
    lines = ["# x(m) T_sim(degC) HR_sim(-) w_sim(kg/m3)"]
    for row in data:
        lines.append(f"{row[0]:.16e} {row[1]:.4f} {row[2]:.6e} {row[3]:.6e}")

    with open(f_profil, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Profil {nom} ({cible_h} h) exporté -> {f_profil}")


# ---------------- Boucle sur les années ----------------
def run(n_years=N_YEARS, t_max=H_YEAR * 3600.):
    out_dir = Path.home() / "resultats_hamopy"
    out_dir.mkdir(exist_ok=True)

    state = init
    for yr in range(1, n_years + 1):
        time = Time('variable', delta_t=60., t_max=t_max, iter_max=12,
                    delta_min=1e-3, delta_max=900)
        print(f"Lancement de la simulation (année {yr})...")
        res = calcul(mesh, clim, state, time)
        print("Simulation terminée. Extraction des résultats...")

        # 1. Séries temporelles horaires du benchmark
        W, M_A, M_B, q = postprocess(res)
        f1 = str(out_dir / f"{PREFIX}Bench1{yr}.txt")
        f2 = str(out_dir / f"{PREFIX}Bench1{yr + 5}.txt")
        np.savetxt(f1, np.column_stack([t_out_h, W]),          fmt="%d %.6e %.6e %.6e %.6e")
        np.savetxt(f2, np.column_stack([t_out_h, M_A, M_B, q]), fmt="%d %.6e %.6e %.6e")
        print(f"Année {yr} terminée -> {f1}, {f2}")

        # 2. Profils spatiaux pour 30j, 180j et 360j
        for nom, h in CIBLES_H.items():
            exporter_profil_temps_donne(res, h, nom, out_dir, yr=yr)

        # État final = état initial de l'année suivante
        state = init_state(res['x'], res['PC'][-1], res['T'][-1])


if __name__ == "__main__":
    run()
