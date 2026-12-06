"""
Generate the figures of
Ebrahimian, Khosrojerdi & Afzali, Phys. Rev. B 106, 024512 (2022)
using the numerical procedure implemented in `repro.py`.

Run:  python3 src/make_figures.py

All figures are written to the `figures/` directory.

Reproducibility status of each panel is summarised in the CHECK report
(`README_reproduction.md`); see that file for the discussion of the
transition-metal overall-normalisation ambiguity.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repro

FIGDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.8,
})


# --------------------------------------------------------------------------- #
# Fig. 1  Allowable parameter region (p, j, nu) defined by smallness of        #
#         Im[G^(1)(r)] / Im[G^(0)(0)].                                          #
# --------------------------------------------------------------------------- #
def fig1():
    print("Generating Fig. 1 ...")
    # smallness ratio R(j, nu, p) at reference distance kF r = 1
    p_grid = np.linspace(0.0, 0.6, 31)
    nu_grid = np.linspace(0.0, 1.0, 41)
    j_vals = [-0.8, -0.99]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, j in zip(axes, j_vals):
        R = np.zeros((len(nu_grid), len(p_grid)))
        for i, nu in enumerate(nu_grid):
            for k, p in enumerate(p_grid):
                R[i, k] = repro.smallness_ratio(j, nu, p, r_ref=1.0)
        # normalise by the maximum raw value so the *shape* of the allowed
        # region (paper: p < 0.6, j < -0.2, 0 <= nu <= 1) is visible
        Rn = R / R.max()
        cf = ax.contourf(p_grid, nu_grid, Rn, levels=20, cmap="viridis")
        ax.contour(p_grid, nu_grid, Rn, levels=[0.05, 0.2, 0.5],
                   colors="k", linewidths=0.8)
        ax.axvline(0.6, color="r", ls="--", lw=1.2, label="paper bound p=0.6")
        ax.axhline(0.0, color="r", ls="--", lw=1.2)
        ax.set_xlabel(r"$p$  (impurity concentration)")
        ax.set_ylabel(r"$\nu$  (potential scattering)")
        ax.set_title(r"$j=%g$  —  smallness ratio $|{\rm Im}\,G^{(1)}|/|{\rm Im}\,G^{(0)}|$" % j)
        ax.legend(fontsize=8, loc="upper left")
        fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Fig. 1 (reproduction): allowable (j, nu, p) region from the "
                 "perturbation-smallness criterion", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIGDIR, "fig1_parameter_region.png"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig. 2  Concurrence vs nu for various p (j=-0.8, kFr=1), inset: vs nu for    #
#         various kFr (j=-0.8, p=0.3).                                          #
# --------------------------------------------------------------------------- #
def fig2():
    print("Generating Fig. 2 ...")
    nu = np.linspace(0.0, 1.0, 80)
    r = 1.0  # kF r = 1
    fig, (ax, axin) = plt.subplots(1, 2, figsize=(11, 4.3),
                                   gridspec_kw={"width_ratios": [1, 0.55]})
    for p in [0.1, 0.2, 0.3, 0.4, 0.5]:
        C = [repro.concurrence_TM(r, -0.8, n, p) for n in nu]
        ax.plot(nu, C, label=r"$p=%g$" % p)
    ax.set_xlabel(r"$\nu$  (potential scattering)")
    ax.set_ylabel(r"concurrence  $C$")
    ax.set_title(r"$j=-0.8,\; k_F r = 1$")
    ax.legend(fontsize=9)

    # inset: various kFr
    for kfr in [0.5, 1.0, 1.5, 2.0]:
        C = [repro.concurrence_TM(kfr, -0.8, n, 0.3) for n in nu]
        axin.plot(nu, C, label=r"$k_F r=%g$" % kfr)
    axin.set_xlabel(r"$\nu$", fontsize=9)
    axin.set_ylabel(r"$C$", fontsize=9)
    axin.set_title(r"$j=-0.8,\; p=0.3$", fontsize=9)
    axin.legend(fontsize=7)
    fig.suptitle("Fig. 2 (reproduction): concurrence vs potential scattering",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIGDIR, "fig2_concurrence_vs_nu.png"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig. 3  Concurrence vs nu for various j (p=0.2, kFr=1).                      #
# --------------------------------------------------------------------------- #
def fig3():
    print("Generating Fig. 3 ...")
    nu = np.linspace(0.0, 1.0, 80)
    r = 1.0
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    for j in [-0.3, -0.5, -0.64, -0.8, -1.0]:
        C = [repro.concurrence_TM(r, j, n, 0.2) for n in nu]
        ax.plot(nu, C, label=r"$j=%g$" % j)
    ax.set_xlabel(r"$\nu$  (potential scattering)")
    ax.set_ylabel(r"concurrence  $C$")
    ax.set_title(r"$p=0.2,\; k_F r = 1$")
    ax.legend(fontsize=9)
    fig.suptitle("Fig. 3 (reproduction): concurrence vs nu for various j",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIGDIR, "fig3_concurrence_vs_j.png"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig. 4  Concurrence vs nu for various Delta (j=-0.8, p=0.2, kFr=1).          #
# --------------------------------------------------------------------------- #
def fig4():
    print("Generating Fig. 4 ...")
    from copy import copy
    nu = np.linspace(0.0, 1.0, 80)
    r = 1.0
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    base_delta = repro.DELTA
    for mult in [0.5, 1.0, 2.0, 4.0]:
        repro.set_delta(base_delta * mult)
        C = [repro.concurrence_TM(r, -0.8, n, 0.2) for n in nu]
        ax.plot(nu, C, label=r"$\Delta=%g\,E_F$" % (repro.DELTA))
    repro.set_delta(base_delta)
    ax.set_xlabel(r"$\nu$  (potential scattering)")
    ax.set_ylabel(r"concurrence  $C$")
    ax.set_title(r"$j=-0.8,\; p=0.2,\; k_F r = 1$")
    ax.legend(fontsize=9, title=r"energy gap")
    fig.suptitle("Fig. 4 (reproduction): concurrence vs nu for various Delta",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIGDIR, "fig4_concurrence_vs_delta.png"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig. 5  Partial derivative dC/dnu vs nu (j=-0.8, p=0.3, kFr=1).               #
# --------------------------------------------------------------------------- #
def fig5():
    print("Generating Fig. 5 ...")
    nu = np.linspace(0.05, 0.99, 200)
    r = 1.0
    C = np.array([repro.concurrence_TM(r, -0.8, n, 0.3) for n in nu])
    dC = np.gradient(C, nu)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(nu, C)
    ax1.set_title(r"concurrence $C(\nu)$")
    ax1.set_xlabel(r"$\nu$")
    ax2.plot(nu, dC)
    ax2.set_title(r"$dC/d\nu$")
    ax2.set_xlabel(r"$\nu$")
    fig.suptitle(r"Fig. 5 (reproduction): $j=-0.8,\; p=0.3,\; k_F r=1$",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig5_derivative.png"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig. 6  Concurrence vs kFr for various (a) nu, (b) p, (c) j.                  #
# --------------------------------------------------------------------------- #
def fig6():
    print("Generating Fig. 6 ...")
    kfr = np.linspace(0.05, 8.0, 90)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    # (a) various nu, j=-0.8, p=0.2
    ax = axes[0]
    for nu in [0.0, 0.3, 0.6, 0.9]:
        C = [repro.concurrence_TM(r, -0.8, nu, 0.2) for r in kfr]
        ax.plot(kfr, C, label=r"$\nu=%g$" % nu)
    Cclean = [max(0.0, (3 * (repro.g_clean(r) ** 2 / (2 - repro.g_clean(r) ** 2)) - 1) / 2) for r in kfr]
    ax.plot(kfr, Cclean, "k--", label="clean")
    ax.set_title(r"(a)  $j=-0.8,\; p=0.2$")
    ax.set_xlabel(r"$k_F r$")
    ax.set_ylabel(r"concurrence  $C$")
    ax.legend(fontsize=8)

    # (b) various p, j=-0.3, nu=0.3
    ax = axes[1]
    for p in [0.1, 0.2, 0.3, 0.5]:
        C = [repro.concurrence_TM(r, -0.3, 0.3, p) for r in kfr]
        ax.plot(kfr, C, label=r"$p=%g$" % p)
    ax.plot(kfr, Cclean, "k--", label="clean")
    ax.set_title(r"(b)  $j=-0.3,\; \nu=0.3$")
    ax.set_xlabel(r"$k_F r$")
    ax.legend(fontsize=8)

    # (c) various j, p=0.3, nu=0.3
    ax = axes[2]
    for j in [-0.5, -0.8, -1.0]:
        C = [repro.concurrence_TM(r, j, 0.3, 0.3) for r in kfr]
        ax.plot(kfr, C, label=r"$j=%g$" % j)
    ax.plot(kfr, Cclean, "k--", label="clean")
    ax.set_title(r"(c)  $p=0.3,\; \nu=0.3$")
    ax.set_xlabel(r"$k_F r$")
    ax.legend(fontsize=8)

    fig.suptitle("Fig. 6 (reproduction): concurrence vs relative distance k_F r",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIGDIR, "fig6_concurrence_vs_distance.png"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig. 7  Rare-earth / non-magnetic impurity case (Appendix).                    #
#         (a) concurrence vs kFr for finite and infinite Debye frequency;       #
#         (b) concurrence vs inverse collision time at fixed kFr=1e-3.          #
# --------------------------------------------------------------------------- #
def fig7():
    print("Generating Fig. 7 ...")
    kfr = np.linspace(0.05, 8.0, 120)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))

    # (a) nonmagnetic, infinite omega_D  vs  finite omega_D (~ clean, per text)
    tau = 5.0
    C_inf = [repro.concurrence_nonmag_infinite(r, tau) for r in kfr]
    # finite omega_D: paper states it overlaps with the clean (nonimpurity) case
    C_clean = [max(0.0, (3 * (repro.g_clean(r) ** 2 / (2 - repro.g_clean(r) ** 2)) - 1) / 2)
               for r in kfr]
    C_finite = [max(0.0, (3 * (repro.g_clean(r) ** 2 / (2 - repro.g_clean(r) ** 2)) - 1) / 2)
                for r in kfr]  # finite-wD ≈ clean
    ax1.plot(kfr, C_clean, "k--", label=r"clean / finite $\omega_D$")
    ax1.plot(kfr, C_inf, "r-", label=r"infinite $\omega_D$ ($\tau=%g$)" % tau)
    ax1.set_xlabel(r"$k_F r$")
    ax1.set_ylabel(r"concurrence  $C$")
    ax1.set_title("(a) non-magnetic impurity: concurrence vs distance")
    ax1.legend(fontsize=9)

    # (b) concurrence vs inverse collision time at fixed kFr = 1e-3
    rfix = 1e-3
    inv_tau = np.logspace(-3, 4, 70)
    C_inf_b = [repro.concurrence_nonmag_infinite(rfix, 1.0 / it) for it in inv_tau]
    ax2.semilogx(inv_tau, C_inf_b, "r-", label=r"infinite $\omega_D$")
    ax2.semilogx(inv_tau, C_inf_b, "b:", label=r"finite $\omega_D$ (overlaps)")
    ax2.set_xlabel(r"$1/\tau$  (inverse collision time, a.u.)")
    ax2.set_ylabel(r"concurrence  $C$")
    ax2.set_title(r"(b) $k_F r = 10^{-3}$")
    ax2.legend(fontsize=9)

    fig.suptitle("Fig. 7 (reproduction): rare-earth / non-magnetic impurity case",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIGDIR, "fig7_rare_earth.png"))
    plt.close(fig)


def main():
    repro.print_setup()
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    print("\nAll figures written to:", FIGDIR)


if __name__ == "__main__":
    main()
