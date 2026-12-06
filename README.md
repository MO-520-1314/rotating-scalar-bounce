# Endogenous Exit, Nonlinear Bianchi IX Stability, and Observational Bounds in Rotating Two-Scalar Closed-Universe Bounces

**Author:** Yufeng Chen (`cyf83223@gmail.com`)

This repository contains the manuscript (`main_Yufeng_Chen.pdf`), exact primordial power spectrum table (`Pk_C1.txt`), figure generation script (`generate_figures.py`), and independent dual-algorithm / dual-coordinate numerical verification suite (`verify_step2_dual_algorithm.py`) for our study of nonsingular closed-universe ($k=+1$) bounces and emergent cosmologies supported by canonical scalar fields in classical General Relativity.

## Key Results
- **Exact Krein Stability Window:** Linear stability of the $U(1)$-symmetric rotating two-scalar static point holds strictly for $g \in \bigl((-12+2\sqrt{33})/11,\, 1/44\bigr) \approx (-0.04644,\, +0.02273)$.
- **Imperfect Saddle-Node Bifurcation Criterion:** Crossing $g_c = 1/44$ drives sustained expansion iff $W(\chi_c) > \chi'^2 + 2\sigma_0^2$, ruling out purely kinetic triggers ($W=0$) for small bounces.
- **Emergent Past & Nonlinear Bianchi IX Stability:** Breaking time symmetry yields a bounded emergent past ($|\ln A| < 0.006$ over $\tau\in[-2000,0]$) that avoids $e^{6N}$ BKL shear amplification, with a finite nonlinear Bianchi IX squashing basin $|\beta_\pm(0)| \lesssim 0.006$.
- **Exact 3-Field Perturbations & Observations:** Sub-Planckian pivot wavenumbers ($p_b \simeq 0.03\text{--}0.09\,M_{\rm Pl}$), full-Boltzmann `CAMB` low-$\ell$ $\mathrm{SNR}_{TT} = 0.057$, and official *Planck* 2018 + DESI 2024 profile-likelihood $\Delta\chi^2 = +2.94$ for the Starobinsky branch (Model B1, $\Omega_{K,0} = -7.1\times 10^{-4}$).

## Quick Reproduction
Requires Python 3 with `numpy`, `scipy`, `sympy`, and `matplotlib`:

```bash
pip install numpy scipy sympy matplotlib
python3 verify_step2_dual_algorithm.py
python3 generate_figures.py# rotating-scalar-bounce
Numerical verification, nonlinear Bianchi IX stability, and primordial spectra for rotating two-scalar closed-universe bounces.
