"""
Step 2 Rigorous Verification: Dual-Algorithm & Dual-Coordinate Independent Cross-Checks
for the Rotating Two-Scalar Bounce / Emergent Cosmology (Benchmarks C1 & D1).

Requires: numpy, scipy, sympy (Python 3)
"""
import numpy as np
import sympy as sp
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

R0_SQ = 8.0 / 11.0
R0 = np.sqrt(R0_SQ)
g_max = 0.10
s_min_vac = brentq(lambda s: 1.0 - (6.0/11.0)*s + 4.0*s**3 + 2.0*g_max*s, -1.0, 0.0)
U_vac = 2.0 + s_min_vac - (3.0/11.0)*s_min_vac**2 + s_min_vac**4 + g_max*s_min_vac**2

# =====================================================================
# Benchmark C1 Parameters (Strictly inside Krein-stable window g_min=-0.04)
# =====================================================================
M_p2 = 0.30
g_min_C, dg_C, dchi_C = -0.04, 0.14, 0.04
chi_b_C, chi_c_C = 2.89, 2.81
W_plat_C = (U_vac + 0.0070) * (chi_b_C**2 + M_p2**2) / (chi_b_C**2) - U_vac
Gamma_C = 0.002  # Continuous covariant decay everywhere (no switch)
A0_C = 1.0 + 1e-4

def U_all_C1(r, chi):
    s = (r / R0)**2 - 1.0
    ds_dr = 2.0 * r / R0_SQ
    d2s_dr2 = 2.0 / R0_SQ
    U0 = 2.0 + s - (3.0/11.0)*s**2 + s**4
    dU0_ds = 1.0 - (6.0/11.0)*s + 4.0*s**3
    d2U0_ds2 = -6.0/11.0 + 12.0*s**2

    arg = (chi - chi_c_C) / dchi_C
    th = np.tanh(arg)
    sech2 = 1.0 - th**2
    g = g_min_C + dg_C * 0.5 * (1.0 - th)
    dg_dc = -dg_C * 0.5 * sech2 / dchi_C
    d2g_dc2 = dg_C * th * sech2 / (dchi_C**2)

    denom = chi**2 + M_p2**2
    amp = U_vac + W_plat_C
    W = -U_vac + amp * (chi**2 / denom)
    dW_dc = amp * (2.0 * chi * M_p2**2 / denom**2)
    d2W_dc2 = amp * (2.0 * M_p2**2 * (M_p2**2 - 3.0 * chi**2) / denom**3)

    U = U0 + g * s**2 + W
    dU_ds = dU0_ds + 2.0 * g * s
    d2U_ds2 = d2U0_ds2 + 2.0 * g
    return (U, dU_ds*ds_dr, dg_dc*s**2 + dW_dc,
            d2U_ds2*ds_dr**2 + dU_ds*d2s_dr2, 2.0*dg_dc*s*ds_dr, d2g_dc2*s**2 + d2W_dc2)

J2_C = 2.0 * A0_C**6 * R0_SQ * (3.0 * A0_C**-2 - U_all_C1(R0, chi_b_C)[0])
J_C = np.sqrt(J2_C)

# =====================================================================
# CHECK 1: Background C1 — DOP853 (Explicit RK8) vs Radau (Implicit IIA5)
# =====================================================================
def run_bg_C1(method, rtol=1e-11):
    def rhs(_, st):
        L, h, r, v, chi, w, rho_r = st
        _, Ur, Uchi, _, _, _ = U_all_C1(r, chi)
        A_m2 = np.exp(-2*L); spin = J2_C * np.exp(-6*L) / r**2
        return [h, A_m2 - 0.5*(v**2 + w**2 + spin) - (2/3)*rho_r,
                v, -3*h*v + spin/r - Ur, w, -(3*h + Gamma_C)*w - Uchi, -4*h*rho_r + Gamma_C*w**2]
    def ev_inf(_, st):
        L, h, r, v, chi, w, rho_r = st
        if L < 5.0: return 1.0
        return h**2 + np.exp(-2*L) - 0.5*(v**2 + w**2 + J2_C*np.exp(-6*L)/r**2) - (2/3)*rho_r
    ev_inf.terminal = False; ev_inf.direction = -1
    def ev_rad(_, st):
        L, h, r, v, chi, w, rho_r = st
        if L < 10.0 or rho_r <= 0: return -1.0
        return rho_r - (0.5*(v**2 + w**2 + J2_C*np.exp(-6*L)/r**2) + U_all_C1(r, chi)[0])
    ev_rad.terminal = True; ev_rad.direction = 1

    sol = solve_ivp(rhs, (0.0, 900.0), [np.log(A0_C), 0.0, R0, 0.0, chi_b_C, 0.0, 0.0],
                    method=method, rtol=rtol, atol=rtol*1e-2, max_step=0.2,
                    events=[ev_inf, ev_rad], dense_output=True)
    U_arr = np.array([U_all_C1(ri, ci)[0] for ri, ci in zip(sol.y[2], sol.y[4])])
    res = 3*(sol.y[1]**2 + np.exp(-2*sol.y[0])) - 0.5*(sol.y[3]**2 + sol.y[5]**2 + J2_C*np.exp(-6*sol.y[0])/sol.y[2]**2) - U_arr - sol.y[6]
    rel_res = np.max(np.abs(res / np.maximum(3*(sol.y[1]**2 + np.exp(-2*sol.y[0])), 1e-12)))
    return sol, sol.y_events[0][0][0], sol.y_events[1][0][0] - sol.y_events[0][0][0], sol.y_events[1][0][6], rel_res

print("=== CHECK 1: Background C1 (DOP853 vs Radau) ===")
sol_dop, N_dop, dN_dop, rho_dop, res_dop = run_bg_C1("DOP853", rtol=1e-12)
sol_rad, N_rad, dN_rad, rho_rad, res_rad = run_bg_C1("Radau", rtol=1e-11)
print(f"  DOP853: N_inf={N_dop:.8f}, dN_reh={dN_dop:.8f}, rho_reh={rho_dop:.8e}, rel_res={res_dop:.2e}")
print(f"  Radau : N_inf={N_rad:.8f}, dN_reh={dN_rad:.8f}, rho_reh={rho_rad:.8e}, rel_res={res_rad:.2e}")
print(f"  |Diff|: |dN_inf|={abs(N_dop-N_rad):.2e}, |ddN_reh|={abs(dN_dop-dN_rad):.2e}, rel|drho|={abs(rho_dop-rho_rad)/rho_dop:.2e}")

# =====================================================================
# CHECK 2: Bianchi IX Nonlinear C1 (bp0=0.005, bm0=+0.003) — DOP853 vs Radau
# =====================================================================
bp_s, bm_s, A_s = sp.symbols("bp bm A", real=True)
b1 = bp_s + sp.sqrt(3)*bm_s; b2 = bp_s - sp.sqrt(3)*bm_s; b3 = -2*bp_s
l1 = (A_s**2/4)*sp.exp(2*b1); l2 = (A_s**2/4)*sp.exp(2*b2); l3 = (A_s**2/4)*sp.exp(2*b3)
half_R3 = sp.simplify((2*(l1*l2 + l2*l3 + l3*l1) - (l1**2 + l2**2 + l3**2)) / (4*l1*l2*l3))
f_hR = sp.lambdify((A_s, bp_s, bm_s), half_R3, "numpy")
f_dRp = sp.lambdify((A_s, bp_s, bm_s), sp.diff(half_R3, bp_s), "numpy")
f_dRm = sp.lambdify((A_s, bp_s, bm_s), sp.diff(half_R3, bm_s), "numpy")

def run_bix_C1(method, rtol=1e-10):
    bp0, bm0 = 0.005, 0.003
    hR0 = float(f_hR(A0_C, bp0, bm0))
    J2_b = 2.0 * A0_C**6 * R0_SQ * (hR0 - U_all_C1(R0, chi_b_C)[0])
    def rhs(_, st):
        L, h, r, v, chi, w, rho_r, bp_v, bpp_v, bm_v, bmp_v = st
        A_v = np.exp(L); _, Ur, Uchi, _, _, _ = U_all_C1(r, chi)
        spin = J2_b * np.exp(-6*L) / r**2
        hR = float(f_hR(A_v, bp_v, bm_v))
        hp = (1/3)*hR - 3*(bpp_v**2 + bmp_v**2) - 0.5*(v**2 + w**2 + spin) - (2/3)*rho_r
        return [h, hp, v, -3*h*v + spin/r - Ur, w, -(3*h + Gamma_C)*w - Uchi, -4*h*rho_r + Gamma_C*w**2,
                bpp_v, -3*h*bpp_v + float(f_dRp(A_v, bp_v, bm_v))/6.0,
                bmp_v, -3*h*bmp_v + float(f_dRm(A_v, bp_v, bm_v))/6.0]
    def ev_inf(_, st):
        L, h, r, v, chi, w, rho_r, bp_v, bpp_v, bm_v, bmp_v = st
        if L < 5.0: return 1.0
        hp = (1/3)*float(f_hR(np.exp(L), bp_v, bm_v)) - 3*(bpp_v**2 + bmp_v**2) - 0.5*(v**2 + w**2 + J2_b*np.exp(-6*L)/r**2) - (2/3)*rho_r
        return h**2 + hp
    ev_inf.terminal = True; ev_inf.direction = -1
    sol = solve_ivp(rhs, (0.0, 400.0), [np.log(A0_C), 0.0, R0, 0.0, chi_b_C, 0.0, 0.0, bp0, 0.0, bm0, 0.0],
                    method=method, rtol=rtol, atol=rtol*1e-2, max_step=0.2, events=[ev_inf])
    return sol.y[0,-1], sol.y[7,-1]

print("\n=== CHECK 2: Full Nonlinear Bianchi IX on C1 (DOP853 vs Radau) ===")
Nb_dop, bp_dop = run_bix_C1("DOP853", rtol=1e-11)
Nb_rad, bp_rad = run_bix_C1("Radau", rtol=1e-10)
print(f"  DOP853: N_inf={Nb_dop:.8f}, bp_end={bp_dop:+.8e}")
print(f"  Radau : N_inf={Nb_rad:.8f}, bp_end={bp_rad:+.8e}")
print(f"  |Diff|: |dN_inf|={abs(Nb_dop-Nb_rad):.2e}, |dbp_end|={abs(bp_dop-bp_rad):.2e}")

# =====================================================================
# CHECK 3: Dual-Coordinate Tensor Perturbation (Proper Time tau vs Conformal Time eta!)
# =====================================================================
t_end_C = sol_dop.t_events[0][0]
L_reh_C = sol_dop.y_events[1][0][0]

# Calibrate a0_MPl for C1 (g_min=-0.04)
M_Pl_GeV = 2.43536e18; Mpc_inv_GeV = 1.973269804e-16 / 3.085677581491367e22
T0_GeV = 2.7255 * 8.617333262e-14; H0_GeV = (67.4 / 299792.458) * Mpc_inv_GeV
a0_MPl = 2.06e5
for _ in range(20):
    T_reh = ((30.0/(np.pi**2*106.75)) * rho_dop / a0_MPl**2)**0.25 * M_Pl_GeV
    A_tod = np.exp(L_reh_C) * (106.75/3.9091)**(1/3) * (T_reh/T0_GeV)
    n_piv = (0.05*Mpc_inv_GeV)*(a0_MPl/M_Pl_GeV)*A_tod
    tau_s = brentq(lambda tv: np.log(max(sol_dop.sol(tv)[1],1e-12)) + sol_dop.sol(tv)[0] - np.log(n_piv), 2.0, t_end_C)
    st_s = sol_dop.sol(tau_s)
    eps_phi = 0.5 * st_s[5]**2 / st_s[1]**2
    a0_MPl = np.sqrt(st_s[1]**2 / (8*np.pi**2*eps_phi*2.10e-9))

OmK_C = -1.0 / (((a0_MPl/M_Pl_GeV)*A_tod*H0_GeV)**2)
print(f"\n=== Calibrated C1 (g_min=-0.04): Omega_K,0={OmK_C:.4e}, n_piv={n_piv:.1f}, a0*M_Pl={a0_MPl:.4e}, p_b/M_Pl={n_piv/(a0_MPl*A0_C):.4e} ===")

print("\n=== CHECK 3: Tensor Perturbations — Proper Time (h_n) vs Conformal Time (v_n = A*h_n) ===")
def tensor_proper(n, tau_stop):
    Q = float(n**2 - 1); q_n = np.sqrt(Q)
    ht0 = np.sqrt(2.0) / (A0_C * np.sqrt(q_n)); htp0 = -1j * (q_n / A0_C) * ht0
    def rhs(tv, y):
        L, h = sol_dop.sol(tv)[:2]
        return [y[1], -3*h*y[1] - Q*np.exp(-2*L)*y[0], y[3], -3*h*y[3] - Q*np.exp(-2*L)*y[2]]
    sol = solve_ivp(rhs, (0.0, tau_stop), [ht0.real, htp0.real, ht0.imag, htp0.imag], method="DOP853", rtol=1e-10, atol=1e-14)
    ht_f = sol.y[0,-1] + 1j*sol.y[2,-1]
    return (q_n**3 / (np.pi**2 * a0_MPl**2)) * abs(ht_f)**2

def tensor_conformal(n, tau_stop):
    # Integrate tau(eta) and v_n(eta) = A*h_n/sqrt(2) in conformal time eta!
    # dtau/deta = A; v_eta_eta + (q_n^2 - A^2*(2*h^2 + h'))*v = 0
    Q = float(n**2 - 1); q_n = np.sqrt(Q)
    v0 = 1.0 / np.sqrt(2.0 * q_n); vp0 = -1j * q_n * v0
    def rhs(_, y):
        tv, vr, vpr, vi, vpi = y
        L, h, r, rp, chi, chip, rho_r = sol_dop.sol(tv)
        A = np.exp(L)
        hp = np.exp(-2*L) - 0.5*(rp**2 + chip**2 + J2_C*np.exp(-6*L)/r**2) - (2/3)*rho_r
        U_geo = (A**2) * (2.0*h**2 + hp)
        om2 = Q - U_geo
        return [A, vpr, -om2*vr, vpi, -om2*vi]
    def ev_stop(_, y): return y[0] - tau_stop
    ev_stop.terminal = True; ev_stop.direction = 1
    sol = solve_ivp(rhs, (0.0, 50.0), [0.0, v0.real, vp0.real, v0.imag, vp0.imag],
                    method="DOP853", rtol=1e-10, atol=1e-14, events=[ev_stop])
    A_f = np.exp(sol_dop.sol(tau_stop)[0])
    v_f = sol.y[1,-1] + 1j*sol.y[3,-1]
    # h_t = 2 * v / A => |h_t|^2 = 4 |v|^2 / A^2
    return (q_n**3 / (np.pi**2 * a0_MPl**2)) * (4.0 * abs(v_f)**2 / A_f**2)

for n in [3, 10, 40, 200]:
    q_n = np.sqrt(n**2 - 1)
    t_st = brentq(lambda tv: sol_dop.sol(tv)[0] + np.log(max(sol_dop.sol(tv)[1],1e-12)) - (np.log(q_n) + 5.5), 2.0, t_end_C - 1.0)
    pt_p = tensor_proper(n, t_st)
    pt_c = tensor_conformal(n, t_st)
    print(f"  n={n:3d} | Proper-time P_t={pt_p:.6e} | Conformal-time P_t={pt_c:.6e} | rel_diff={abs(pt_p-pt_c)/pt_p:.2e}")

# =====================================================================
# CHECK 4: 3-Field Scalar Perturbation (DOP853 vs Radau) + Export Pk_C1.dat
# =====================================================================
def evolve_scalar_C1(n, start_mode="bounce", method="DOP853", rtol=1e-9):
    Q = float(n**2 - 1); q_n = np.sqrt(Q)
    target_stop = np.log(q_n) + 5.5
    tau_stop = t_end_C - 1.0 if (sol_dop.sol(t_end_C - 1.0)[0] + np.log(sol_dop.sol(t_end_C - 1.0)[1]) < target_stop) else brentq(lambda tv: sol_dop.sol(tv)[0] + np.log(max(sol_dop.sol(tv)[1], 1e-12)) - target_stop, 2.0, t_end_C - 1.0)
    tau_start = 0.0 if start_mode == "bounce" else brentq(lambda tv: sol_dop.sol(tv)[0] + np.log(max(sol_dop.sol(tv)[1], 1e-12)) - np.log(q_n / 40.0), 2.0, tau_stop)

    bg0 = sol_dop.sol(tau_start)[:6]
    L0, h0, r0, rp0, chi0, chip0 = bg0
    A_s0 = np.exp(L0); thp0 = J_C * np.exp(-3*L0) / r0**2
    _, Ur0, Uchi0, _, _, Uchichi0 = U_all_C1(r0, chi0)
    om = np.sqrt(Q / A_s0**2 + max(Uchichi0, 0.0))
    dchi0 = 1.0 / (A_s0 * np.sqrt(2.0 * A_s0 * om))
    dchip0 = (-1j * om - h0) * dchi0
    y = np.zeros(8, dtype=np.complex128); y[6] = dchi0; y[7] = dchip0
    if start_mode == "bounce":
        y[5] = -(Uchi0 * dchi0) / (r0**2 * thp0)
    else:
        Phi0 = -(chip0*dchip0 + Uchi0*dchi0 + 3*h0*chip0*dchi0) / (2*(Q-3)/A_s0**2 - chip0**2)
        y[0] = Phi0; y[1] = -h0*Phi0 + 0.5*chip0*dchi0

    ht0 = np.sqrt(2.0) / (A_s0 * np.sqrt(q_n)); htp0 = (-1j*(q_n/A_s0) - h0)*ht0
    y0 = np.concatenate([bg0, np.real(y), np.imag(y), [ht0.real, htp0.real, ht0.imag, htp0.imag]])

    def rhs(_, st):
        L, h, r, rp, chi, chip = st[:6]
        A_m2 = np.exp(-2*L); thp = J_C*np.exp(-3*L)/r**2; spin = r**2*thp**2
        _, Ur, Uchi, Urr, Urchi, Uchichi = U_all_C1(r, chi)
        hp = A_m2 - 0.5*(rp**2 + spin + chip**2)
        out = [h, hp, rp, -3*h*rp + spin/r - Ur, chip, -3*h*chip - Uchi]
        kin = rp**2 + spin + chip**2; cP = 2*hp + 3*h**2 - A_m2; cR = Q*A_m2 + Urr - thp**2; cC = Q*A_m2 + Uchichi
        for idx in (6, 14):
            Phi, Phip, dr, drp, dth, dthp, dchi, dchip = st[idx:idx+8]
            dp = rp*drp + r**2*thp*dthp + r*thp**2*dr + chip*dchip - kin*Phi - Ur*dr - Uchi*dchi
            out.extend([Phip, 0.5*dp - 4*h*Phip - cP*Phi,
                        drp, -3*h*drp - cR*dr - Urchi*dchi + 2*r*thp*dthp + 4*rp*Phip - 2*Ur*Phi,
                        dthp, -(3*h + 2*rp/r)*dthp - Q*A_m2*dth - (2*thp/r)*drp + (2*rp*thp/r**2)*dr + 4*thp*Phip,
                        dchip, -3*h*dchip - cC*dchi - Urchi*dr + 4*chip*Phip - 2*Uchi*Phi])
        ht_r, htp_r, ht_i, htp_i = st[22:26]
        out.extend([htp_r, -3*h*htp_r - Q*A_m2*ht_r, htp_i, -3*h*htp_i - Q*A_m2*ht_i])
        return out

    sol = solve_ivp(rhs, (tau_start, tau_stop), y0, method=method, rtol=rtol, atol=rtol*1e-4)
    yf = sol.y[:, -1]
    Lf, hf, rf, rpf, chif, chipf = yf[:6]; thpf = J_C*np.exp(-3*Lf)/rf**2
    yc = yf[6:14] + 1j*yf[14:22]
    R_val = yc[0] + hf*(rpf*yc[2] + rf**2*thpf*yc[4] + chipf*yc[6])/(rpf**2 + rf**2*thpf**2 + chipf**2)
    ht_f = yf[22] + 1j*yf[24]
    return (q_n**3 / (2*np.pi**2 * a0_MPl**2)) * abs(R_val)**2, (q_n**3 / (np.pi**2 * a0_MPl**2)) * abs(ht_f)**2

print("\n=== CHECK 4: 3-Field Scalar Perturbation (DOP853 vs Radau) ===")
for n in [3, 10, 40]:
    pr_d, _ = evolve_scalar_C1(n, "bounce", method="DOP853", rtol=1e-9)
    pr_r, _ = evolve_scalar_C1(n, "bounce", method="Radau", rtol=1e-8)
    print(f"  n={n:3d} | DOP853 P_R={pr_d:.6e} | Radau P_R={pr_r:.6e} | rel_diff={abs(pr_d-pr_r)/pr_d:.2e}")

# Export clean CAMB/CLASS-ready primordial spectrum table Pk_C1.dat
n_export = [3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 80, 120, 200, 500, 1500, 4000, int(round(n_piv)), 20000, 50000]
rows = []
for n in n_export:
    sm = "bounce" if n <= 200 else "subH"
    pr, pt = evolve_scalar_C1(n, start_mode=sm, method="DOP853", rtol=1e-9)
    k_mpc = n * (0.05 / n_piv)
    rows.append((k_mpc, pr, pt))

out_path = "/working_dir/c_b86faad87bba67bf/artifacts/file_generation/ttl=63d/output/Pk_C1.dat"
with open(out_path, "w") as f:
    f.write("# Benchmark C1 (g_min=-0.04, p=2 inverse-power plateau, continuous Gamma=0.002)\n")
    f.write(f"# Omega_K,0 = {OmK_C:.6e}, n_piv = {n_piv:.2f}, a0*M_Pl = {a0_MPl:.6e}\n")
    f.write("# k [Mpc^-1]          P_R(k)               P_t(k)\n")
    for k_v, pr_v, pt_v in rows:
        f.write(f"{k_v:20.10e} {pr_v:20.10e} {pt_v:20.10e}\n")
print(f"\nExported CAMB/CLASS primordial spectrum table ({len(rows)} modes) to Pk_C1.dat!")
