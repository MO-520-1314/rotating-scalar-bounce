"""
Generate publication-grade figures (PDF + PNG, 300 DPI) for:
'Endogenous Exit, Nonlinear Bianchi IX Stability, and Observational Bounds
 in Rotating Two-Scalar Closed-Universe Bounces'
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

OUT_DIR = "/working_dir/c_b86faad87bba67bf/artifacts/file_generation/ttl=63d/output"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9.2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.6,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

R0_SQ = 8.0 / 11.0
R0 = np.sqrt(R0_SQ)
G_KREIN = (-12.0 + 2.0 * np.sqrt(33.0)) / 11.0
G_CRIT = 1.0 / 44.0

# =====================================================================
# FIGURE 1: Krein Window, Nonlinear Saddle-Node Curve W_SN(g), & Imperfect Bifurcation
# =====================================================================
g_grid = np.linspace(-0.075, 0.04, 300)
W_sn = np.zeros_like(g_grid)
for i, gv in enumerate(g_grid):
    if gv >= G_CRIT:
        W_sn[i] = 0.0
    else:
        sg = np.linspace(-0.35, 0.0, 4000)
        F = (2 + sg - (3/11)*sg**2 + sg**4 + gv*sg**2) - 2*(1+sg)*(1 - (6/11)*sg + 4*sg**3 + 2*gv*sg)
        W_sn[i] = max(-np.min(F), 0.0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))

# Panel (a): (g, W) stability diagram
ax1.axvspan(-0.075, G_KREIN, color="#e74c3c", alpha=0.14, label=r"Krein oscillatory instability ($g < g_{\rm Krein}$)")
ax1.axvspan(G_CRIT, 0.04, color="#3498db", alpha=0.14, label=r"Saddle-node exit ($g > 1/44$)")
mask_stab = (g_grid >= G_KREIN) & (g_grid <= G_CRIT)
ax1.fill_between(g_grid[mask_stab], 0.0, W_sn[mask_stab]*1e3, color="#2ecc71", alpha=0.22,
                 label=r"Krein- & nonlinearly stable ($0 < W < W_{\rm SN}$)")
ax1.plot(g_grid, W_sn*1e3, "k-", lw=1.8, label=r"Saddle-node threshold $W_{\rm SN}(g)$")
ax1.axvline(G_KREIN, color="#c0392b", ls="--", lw=1.2)
ax1.axvline(G_CRIT, color="#2980b9", ls="--", lw=1.2)
ax1.scatter([-0.04, -0.04], [7.0, 6.28], c=["#1f77b4", "#8e44ad"], s=45, zorder=5)
ax1.annotate("Model C1 / B1", xy=(-0.04, 7.0), xytext=(-0.036, 9.6), fontsize=8.8,
             arrowprops=dict(arrowstyle="->", lw=0.8))
ax1.annotate("Emergent D1", xy=(-0.04, 6.28), xytext=(-0.036, 3.2), fontsize=8.8,
             arrowprops=dict(arrowstyle="->", lw=0.8))
ax1.set_xlim(-0.075, 0.04)
ax1.set_ylim(0, 18)
ax1.set_xlabel(r"Coupling parameter $g$")
ax1.set_ylabel(r"Potential offset $W \times 10^{3}$")
ax1.set_title(r"(a) Linear Krein Window & Nonlinear Saddle-Node Boundary")
ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)
ax1.grid(alpha=0.25)

# Panel (b): Imperfect bifurcation expansion vs crunch in (w^2 + 2*sigma^2, W)
stiff_grid = np.linspace(0, 10, 200)  # in units of 10^-3
ax2.fill_between(stiff_grid, stiff_grid, 10, color="#2ecc71", alpha=0.18,
                 label=r"Sustained expansion ($W > w^2 + 2\sigma_0^2$)")
ax2.fill_between(stiff_grid, 0, stiff_grid, color="#e74c3c", alpha=0.16,
                 label=r"Big Crunch collapse ($W < w^2 + 2\sigma_0^2$)")
ax2.plot(stiff_grid, stiff_grid, "k-", lw=1.8, label=r"SEC separatrix $W = w^2 + 2\sigma_0^2$")
# Plot verified numerical test points from exp2 & exp5
pts_exp = [(0.4, 0.5), (0.4, 1.0), (0.4, 5.0), (2.5, 7.0), (2.7, 7.0), (0.9, 6.24)]
pts_cru = [(0.4, 0.0), (0.4, 0.2), (1.14, 0.43), (4.5, 2.9), (6.5, 5.1)]
ax2.scatter([p[0] for p in pts_exp], [p[1] for p in pts_exp], c="#27ae60", marker="o", s=38, edgecolors="k", lw=0.5, label="Numerical: Expansion")
ax2.scatter([p[0] for p in pts_cru], [p[1] for p in pts_cru], c="#c0392b", marker="x", s=45, lw=1.5, label="Numerical: Crunch")
ax2.set_xlim(0, 8.5)
ax2.set_ylim(0, 8.5)
ax2.set_xlabel(r"Stiff energy $(w^2 + 2\sigma_0^2) \times 10^{3}$ at trigger $\chi_c$")
ax2.set_ylabel(r"Potential offset $W(\chi_c) \times 10^{3}$")
ax2.set_title(r"(b) Imperfect Bifurcation Criterion at $g = 1/44$")
ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)
ax2.grid(alpha=0.25)

plt.tight_layout()
fig.savefig(f"{OUT_DIR}/fig1_stability_bifurcation.pdf")
fig.savefig(f"{OUT_DIR}/fig1_stability_bifurcation.png")
plt.close(fig)

# =====================================================================
# FIGURE 2: Unified Background (C1), Emergent Past (D1), & Bianchi IX
# =====================================================================
g_max = 0.10
s_min_vac = brentq(lambda s: 1.0 - (6.0/11.0)*s + 4.0*s**3 + 2.0*g_max*s, -1.0, 0.0)
U_vac = 2.0 + s_min_vac - (3.0/11.0)*s_min_vac**2 + s_min_vac**4 + g_max*s_min_vac**2

# Compute C1 background
M_p2 = 0.30; g_min_C = -0.04; dg_C = 0.14; dchi_C = 0.04
chi_b_C = 2.89; chi_c_C = 2.81
W_plat_C = (U_vac + 0.0070) * (chi_b_C**2 + M_p2**2) / (chi_b_C**2) - U_vac
A0_C = 1.0 + 1e-4; Gamma_C = 0.002

def U_C1(r, chi):
    s = (r / R0)**2 - 1.0; ds_dr = 2.0 * r / R0_SQ
    U0 = 2.0 + s - (3.0/11.0)*s**2 + s**4; dU0_ds = 1.0 - (6.0/11.0)*s + 4.0*s**3
    th = np.tanh((chi - chi_c_C) / dchi_C)
    g = g_min_C + dg_C * 0.5 * (1.0 - th); dg_dc = -dg_C * 0.5 * (1.0 - th**2) / dchi_C
    denom = chi**2 + M_p2**2; amp = U_vac + W_plat_C
    W = -U_vac + amp * (chi**2 / denom); dW_dc = amp * (2.0 * chi * M_p2**2 / denom**2)
    return U0 + g*s**2 + W, (dU0_ds + 2*g*s)*ds_dr, dg_dc*s**2 + dW_dc

J2_C = 2.0 * A0_C**6 * R0_SQ * (3.0*A0_C**-2 - U_C1(R0, chi_b_C)[0])
def rhs_C(_, st):
    L, h, r, v, chi, w, rho_r = st
    _, Ur, Uchi = U_C1(r, chi)
    A_m2 = np.exp(-2*L); spin = J2_C * np.exp(-6*L) / r**2
    return [h, A_m2 - 0.5*(v**2 + w**2 + spin) - (2/3)*rho_r,
            v, -3*h*v + spin/r - Ur, w, -(3*h + Gamma_C)*w - Uchi, -4*h*rho_r + Gamma_C*w**2]

sol_C_f = solve_ivp(rhs_C, (0.0, 260.0), [np.log(A0_C), 0.0, R0, 0.0, chi_b_C, 0.0, 0.0],
                    method="DOP853", rtol=1e-11, atol=1e-13, max_step=0.2, t_eval=np.linspace(0, 260, 1200))
sol_C_b = solve_ivp(rhs_C, (0.0, -100.0), [np.log(A0_C), 0.0, R0, 0.0, chi_b_C, 0.0, 0.0],
                    method="DOP853", rtol=1e-11, atol=1e-13, max_step=0.2, t_eval=np.linspace(0, -100, 400))

# Compute D1 emergent past (tau = -500..0)
alpha_D = 0.05; beta_D = np.sqrt(2.0 / (3.0 * alpha_D))
g_min_D = -0.04; dg_D = 0.14; dchi_D = 0.015
chi_b_D = 2.60; chi_c_D = 2.55; W_plat_D = 0.0065
def U_D(r, chi):
    s = (r / R0)**2 - 1.0; ds_dr = 2.0 * r / R0_SQ
    U0 = 2.0 + s - (3.0/11.0)*s**2 + s**4; dU0_ds = 1.0 - (6.0/11.0)*s + 4.0*s**3
    th = np.tanh((chi - chi_c_D) / dchi_D)
    g = g_min_D + dg_D * 0.5 * (1.0 - th); dg_dc = -dg_D * 0.5 * (1.0 - th**2) / dchi_D
    eb = np.exp(-beta_D * chi)
    W = -U_vac + (U_vac + W_plat_D) * (1.0 - eb)**2
    dW_dc = 2.0 * beta_D * (U_vac + W_plat_D) * (1.0 - eb) * eb
    return U0 + g*s**2 + W, (dU0_ds + 2*g*s)*ds_dr, dg_dc*s**2 + dW_dc

w0_D = -0.030
g_bD = g_min_D + dg_D * 0.5 * (1.0 - np.tanh((chi_b_D - chi_c_D)/dchi_D))
W_bD = -U_vac + (U_vac + W_plat_D) * (1.0 - np.exp(-beta_D*chi_b_D))**2
s_eq = brentq(lambda s: (2 + s - (3/11)*s**2 + s**4 + g_bD*s**2 + W_bD) - w0_D**2 - 2*(1+s)*(1 - (6/11)*s + 4*s**3 + 2*g_bD*s), -0.05, 0.05)
r_eq = R0 * np.sqrt(1.0 + s_eq); A_eq = np.sqrt(2.0 / U_D(r_eq, chi_b_D)[0])
J2_D = 2.0 * A_eq**6 * r_eq**2 * (3.0*A_eq**-2 - 0.5*w0_D**2 - U_D(r_eq, chi_b_D)[0])
def rhs_D(_, st):
    L, h, r, v, chi, w = st
    _, Ur, Uchi = U_D(r, chi)
    A_m2 = np.exp(-2*L); spin = J2_D * np.exp(-6*L) / r**2
    return [h, A_m2 - 0.5*(v**2 + w**2 + spin), v, -3*h*v + spin/r - Ur, w, -3*h*w - Uchi]
sol_D_b = solve_ivp(rhs_D, (0.0, -500.0), [np.log(A_eq), 0.0, r_eq, 0.0, chi_b_D, w0_D],
                    method="DOP853", rtol=1e-11, atol=1e-13, max_step=0.2, t_eval=np.linspace(0, -500, 1500))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
# Panel (a): C1 full bounce -> inflation -> continuous reheating
t_all = np.concatenate([sol_C_b.t[::-1], sol_C_f.t])
L_all = np.concatenate([sol_C_b.y[0, ::-1], sol_C_f.y[0]])
ax1.plot(t_all, L_all, color="#1f77b4", lw=1.9, label=r"$\ln A(\tau)$ (Model C1)")
ax1.axvline(0.0, color="gray", ls=":", lw=1.0)
ax1.set_xlabel(r"Dimensionless proper time $\tau = t/a_0$")
ax1.set_ylabel(r"Scale factor $L = \ln(a/a_0)$", color="#1f77b4")
ax1.set_xlim(-100, 260)
ax1.set_ylim(-2, 75)
ax1.grid(alpha=0.25)

ax1_r = ax1.twinx()
rho_tot_f = 3.0 * (sol_C_f.y[1]**2 + np.exp(-2*sol_C_f.y[0]))
rad_frac = sol_C_f.y[6] / np.maximum(rho_tot_f, 1e-12)
ax1_r.plot(sol_C_f.t, rad_frac, color="#e67e22", ls="--", lw=1.6, label=r"$\Omega_r = \rho_r / \rho_{\rm tot}$")
ax1_r.set_ylabel(r"Radiation fraction $\Omega_r$", color="#e67e22")
ax1_r.set_ylim(-0.05, 1.05)
ax1.set_title(r"(a) Unified Bounce, Inflation & Continuous Reheating (C1)")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_r.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

# Panel (b): Emergent bounded past D1 vs contracting past C1
ax2.plot(sol_D_b.t, sol_D_b.y[0]*1e3, color="#8e44ad", lw=1.2, label=r"Emergent D1 ($\max|\ln A| = 5.5\times 10^{-3}$)")
ax2.axhline(0, color="k", ls=":", lw=0.8)
ax2.set_xlabel(r"Past proper time $\tau < 0$")
ax2.set_ylabel(r"$\ln A(\tau) \times 10^{3}$")
ax2.set_title(r"(b) Bounded Emergent Past Avoiding BKL Shear Blowup (D1)")
ax2.set_xlim(-500, 0)
ax2.set_ylim(-1, 7.5)
ax2.legend(loc="upper left", fontsize=8.5)
ax2.grid(alpha=0.25)

plt.tight_layout()
fig.savefig(f"{OUT_DIR}/fig2_background_emergent.pdf")
fig.savefig(f"{OUT_DIR}/fig2_background_emergent.png")
plt.close(fig)

# =====================================================================
# FIGURE 3: Exact 3-Field Primordial Scalar & Tensor Spectra (Pk_C1.txt)
# =====================================================================
pk_data = np.loadtxt(f"{OUT_DIR}/Pk_C1.txt")
k_p, PR_p, Pt_p = pk_data[:, 0], pk_data[:, 1], pk_data[:, 2]
scale_p = 2.10e-9 / np.interp(0.05, k_p, PR_p)
PR_n = PR_p * scale_p
Pt_n = Pt_p * scale_p
PR_pl = 2.10e-9 * (k_p / 0.05)**(0.97218 - 1.0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
ax1.loglog(k_p, PR_n, "o-", color="#1f77b4", ms=4, label=r"Exact 3-field $\mathcal{P}_{\mathcal{R}}(k)$ (C1)")
ax1.loglog(k_p, PR_pl, "--", color="gray", lw=1.3, label=r"Power-law ($n_s = 0.9722$)")
ax1.loglog(k_p, Pt_n, "s-", color="#d35400", ms=3.5, label=r"Exact tensor $\mathcal{P}_{t}(k)$ ($r = 0.00108$)")
ax1.axvline(0.05, color="k", ls=":", lw=0.9)
ax1.annotate(r"$k_* = 0.05\ {\rm Mpc}^{-1}$", xy=(0.05, 1e-11), xytext=(0.003, 1.5e-11),
             fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.8))
ax1.set_xlabel(r"Comoving wavenumber $k\ [{\rm Mpc}^{-1}]$")
ax1.set_ylabel(r"Dimensionless power spectrum")
ax1.set_title(r"(a) Exact Bounce-to-Freeze-Out Primordial Spectra")
ax1.legend(loc="center left", fontsize=8.3)
ax1.grid(alpha=0.25, which="both")

ax2.semilogx(k_p, (PR_n / PR_pl - 1.0)*100, "o-", color="#1f77b4", ms=4.5, label=r"Scalar $\mathcal{P}_{\mathcal{R}}/\mathcal{P}_{\rm PL} - 1$")
Pt_pl = Pt_n[-3] * (k_p / k_p[-3])**(-0.00014)
ax2.semilogx(k_p, (Pt_n / Pt_pl - 1.0)*100, "s--", color="#d35400", ms=4.0, label=r"Tensor $\mathcal{P}_{t}/\mathcal{P}_{t,\rm PL} - 1$")
ax2.axhline(0, color="k", ls=":", lw=0.9)
ax2.set_xlabel(r"Comoving wavenumber $k\ [{\rm Mpc}^{-1}]$")
ax2.set_ylabel(r"Fractional deviation from power law [%]")
ax2.set_title(r"(b) Low-$k$ Bounce Suppression ($n = 3$ to $5\times 10^4$)")
ax2.set_ylim(-8.5, 1.5)
ax2.legend(loc="lower right", fontsize=8.5)
ax2.grid(alpha=0.25, which="both")

plt.tight_layout()
fig.savefig(f"{OUT_DIR}/fig3_primordial_spectra.pdf")
fig.savefig(f"{OUT_DIR}/fig3_primordial_spectra.png")
plt.close(fig)

# =====================================================================
# FIGURE 4: Full-Boltzmann CAMB Low-l vs Cosmic Variance & EFT Curvature Window
# =====================================================================
ell_camb = np.array([2, 3, 4, 5, 10, 20, 30])
tt_diff = np.array([-0.7949, -0.7750, -0.7413, -0.7134, -0.4318, -0.0901, -0.0321])
ee_diff = np.array([-0.7293, -0.7929, -0.8632, -0.9496, -0.6145, +0.4630, +0.5552])
bb_diff = np.array([+0.0655, +0.1722, +0.3163, +0.4238, +1.4417, +1.5955, +1.6513])
ell_cv = np.arange(2, 31)
cv_pct = np.sqrt(2.0 / (2.0 * ell_cv + 1.0)) * 100.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
ax1.fill_between(ell_cv, -cv_pct, cv_pct, color="gray", alpha=0.18, label=r"Ideal cosmic variance $\pm\sqrt{2/(2\ell+1)}$")
ax1.plot(ell_camb, tt_diff, "o-", color="#1f77b4", ms=4.5, label=r"CAMB $\Delta D_\ell^{TT}/D_\ell^{TT}$ (SNR $= 0.057$)")
ax1.plot(ell_camb, ee_diff, "s--", color="#27ae60", ms=4.0, label=r"CAMB $\Delta D_\ell^{EE}/D_\ell^{EE}$ (SNR $= 0.123$)")
ax1.plot(ell_camb, bb_diff, "^:", color="#d35400", ms=4.5, label=r"CAMB $\Delta D_\ell^{BB}/D_\ell^{BB}$ (SNR $= 0.338$)")
ax1.axhline(0, color="k", lw=0.8)
ax1.set_xlabel(r"Multipole $\ell$")
ax1.set_ylabel(r"Relative CMB power difference [%]")
ax1.set_ylim(-25, 25)
ax1.set_xlim(2, 30)
ax1.set_title(r"(a) Full-Boltzmann CAMB Low-$\ell$ Signal vs. Cosmic Variance")
ax1.legend(loc="upper right", fontsize=7.8)
ax1.grid(alpha=0.25)

# Panel (b): (|Omega_K,0|, r) EFT falsification window
r_grid = np.logspace(-4.2, -1.2, 200)
k_over_H0 = 0.05 / (67.4 / 299792.458)
h_inf = np.sqrt(U_vac / 3.0)
omk_planck_bound = (np.pi**2 * r_grid * 2.10e-9 / (2.0 * h_inf**2)) * (k_over_H0**2)
omk_pert_bound = 100.0 * omk_planck_bound

ax2.loglog(omk_planck_bound, r_grid, "k-", lw=1.6, label=r"Trans-Planckian boundary ($p_b = M_{\rm Pl}$)")
ax2.loglog(omk_pert_bound, r_grid, "k--", lw=1.4, label=r"Perturbative EFT ($p_b = 0.1\,M_{\rm Pl}$)")
ax2.fill_betweenx(r_grid, 1e-7, omk_planck_bound, color="#e74c3c", alpha=0.14, label="Trans-Planckian (EFT breaks down)")
ax2.axvspan(5e-3, 1e-1, color="gray", alpha=0.22, label=r"Planck+BAO bound ($|\Omega_{K,0}| \gtrsim 0.005$)")
ax2.axhline(0.036, color="#8e44ad", ls="-.", lw=1.2, label=r"BICEP/Keck ($r < 0.036$)")
ax2.scatter([7.10e-4, 1.12e-3], [0.00349, 0.00108], c=["#1f77b4", "#e67e22"], s=65, edgecolors="k", zorder=6)
ax2.annotate("B1 (Starobinsky)\n" + r"$\Delta\chi^2=+2.94$", xy=(7.10e-4, 0.00349), xytext=(2.5e-5, 0.0055),
             fontsize=8.2, arrowprops=dict(arrowstyle="->", lw=0.8))
ax2.annotate("C1 ($p=2$)\n" + r"$\Delta\chi^2=+8.13$", xy=(1.12e-3, 0.00108), xytext=(3.0e-5, 0.00045),
             fontsize=8.2, arrowprops=dict(arrowstyle="->", lw=0.8))
ax2.set_xlim(1e-6, 2e-2)
ax2.set_ylim(1e-4, 6e-2)
ax2.set_xlabel(r"Spatial closure $|\Omega_{K,0}|$ ($\Omega_{K,0} < 0$)")
ax2.set_ylabel(r"Tensor-to-scalar ratio $r$")
ax2.set_title(r"(b) Sub-Planckian EFT Window & Observational Bounds")
ax2.legend(loc="lower left", fontsize=7.4, framealpha=0.92)
ax2.grid(alpha=0.25, which="both")

plt.tight_layout()
fig.savefig(f"{OUT_DIR}/fig4_cmb_eft_window.pdf")
fig.savefig(f"{OUT_DIR}/fig4_cmb_eft_window.png")
plt.close(fig)

print("Generated all 4 publication-grade figures (PDF + PNG) successfully!")
