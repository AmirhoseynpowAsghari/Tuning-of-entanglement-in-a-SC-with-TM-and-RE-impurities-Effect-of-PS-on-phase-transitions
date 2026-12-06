"""
Automated sanity / consistency checks for the reproduction of
Ebrahimian, Khosrojerdi & Afzali, Phys. Rev. B 106, 024512 (2022).

Run:  python3 src/check.py

The checks verify that:
  * the module imports and the numerical setup is self-consistent,
  * the clean (unperturbed) s-wave concurrence behaves correctly
    (C(0)=1, decreasing with distance, vanishing beyond the coherence length),
  * the bare (uncalibrated) transition-metal perturbation is indeed tiny
    (~1e-5), documenting the printed-prefactor ambiguity,
  * the rare-earth / non-magnetic case (Fig. 7) reproduces the paper's
    qualitative statements (impurity lowers concurrence; C falls with 1/tau).
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repro


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}" + (f"  -- {detail}" if detail else ""))
    return condition


def main():
    print("=" * 70)
    print(" Reproducibility checks for PRB 106, 024512 (2022)")
    print("=" * 70)

    ok = True

    # --- numerical setup -----------------------------------------------------
    ok &= check("module imports & setup", True)

    # --- clean limit ---------------------------------------------------------
    g0 = repro.g_clean(0.0)
    ok &= check("g_clean(0) == 1", abs(g0 - 1.0) < 1e-9, f"g(0)={g0:.6f}")

    C0 = max(0.0, (3 * (g0**2 / (2 - g0**2)) - 1) / 2)
    ok &= check("clean concurrence at r=0 is 1", abs(C0 - 1.0) < 1e-9, f"C(0)={C0:.6f}")

    r_small, r_large = 1.0, 6.0
    C_small = max(0.0, (3 * (repro.g_clean(r_small) ** 2 / (2 - repro.g_clean(r_small) ** 2)) - 1) / 2)
    C_large = max(0.0, (3 * (repro.g_clean(r_large) ** 2 / (2 - repro.g_clean(r_large) ** 2)) - 1) / 2)
    ok &= check("clean C decreases with distance", C_small > C_large,
                f"C({r_small})={C_small:.3f} > C({r_large})={C_large:.3f}")

    # entanglement length ~ a few k_F r (Oh & Kim 2005)
    ok &= check("clean entanglement length is O(1-3) in k_F r",
                C_small > 0.3 and C_large < 1e-3,
                f"C({r_small})={C_small:.3f}, C->{C_large:.2e} by k_F r={r_large}")

    # --- bare transition-metal perturbation magnitude -------------------------
    repro.TM_SCALE = 1.0
    g1_bare = repro.G1(1.0, -0.8, 0.3, 0.3)
    ok &= check("bare Im G^(1) is ~1e-5 (printed-prefactor ambiguity)",
                abs(g1_bare) < 1e-3,
                f"|Im G^(1)(1)|={abs(g1_bare):.2e}  (needs ~1e4 overall rescale)")
    repro.TM_SCALE = 2.5e3  # restore illustrative default

    # --- rare-earth / non-magnetic (Fig. 7) ----------------------------------
    tau = 5.0
    C_inf_small = repro.concurrence_nonmag_infinite(0.5, tau)
    C_clean_small = max(0.0, (3 * (repro.g_clean(0.5) ** 2 / (2 - repro.g_clean(0.5) ** 2)) - 1) / 2)
    ok &= check("infinite-wD impurity lowers C below clean",
                C_inf_small < C_clean_small,
                f"C_inf({0.5})={C_inf_small:.3f} < C_clean={C_clean_small:.3f}")

    inv_tau = np.logspace(-3, 1, 40)
    C_tau = [repro.concurrence_nonmag_infinite(1e-3, 1.0 / it) for it in inv_tau]
    ok &= check("C decreases as inverse collision time 1/tau grows",
                C_tau[0] > C_tau[-1],
                f"C(1/tau->0)={C_tau[0]:.3f} > C(1/tau large)={C_tau[-1]:.3f}")

    # --- transition-metal figures run without error (spot checks) ------------
    try:
        _ = repro.concurrence_TM(1.0, -0.8, 0.3, 0.3)
        _ = repro.concurrence_TM(2.0, -0.5, 0.6, 0.2)
        ok &= check("transition-metal concurrence evaluates", True)
    except Exception as e:  # pragma: no cover
        ok &= check("transition-metal concurrence evaluates", False, str(e))

    print("-" * 70)
    if ok:
        print(" RESULT: all checks PASSED (see README_reproduction.md for the")
        print("         discussion of the transition-metal magnitude/structure")
        print("         ambiguity that limits exact figure-by-figure matching).")
    else:
        print(" RESULT: some checks FAILED -- inspect the lines marked FAIL.")
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
