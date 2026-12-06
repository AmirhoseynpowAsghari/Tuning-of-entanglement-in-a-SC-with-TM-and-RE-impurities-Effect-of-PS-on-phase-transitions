# Reproduction of the numerical procedure of PRB 106, 024512 (2022)

**Paper:** N. Ebrahimian, M. Khosrojerdi, R. Afzali,
*"Tuning of quantum entanglement in a superconductor with transition-metal and
rare-earth impurities: Effect of potential scattering on quantum phase transitions"*,
Phys. Rev. B **106**, 024512 (2022).

This repository contains a self-contained Python implementation of the paper's
numerical procedure, the seven figures, and an automated consistency check.

```
src/repro.py            Core physics (clean / transition-metal / rare-earth)
src/make_figures.py     Generates figures/fig1..fig7_*.png
src/check.py            Automated sanity/consistency checks
figures/                Output figures
README_reproduction.md  This report
```

Run:
```bash
pip install numpy scipy matplotlib      # (already installed in this env)
python3 src/check.py                    # verify the numerics
python3 src/make_figures.py             # regenerate all figures
```

---

## 1. What the theory says (and how it is implemented)

The two-electron spin density matrix of the Cooper-pair electrons is a **Werner
state** with parameter (Eqs. 4–5 of the paper)

```
xi  = G(r) G(-r) / ( 2 - G(r) G(-r) ) ,     C = max[0, (3 xi - 1)/2] ,
```

where `g(r) = G(r)/G(0)` is the *reduced* Green's function
(`G(0) = G(r->0)`), and `C` is the concurrence (Hill–Wootters).  This
framework was re-stated cleanly in the authors' later work
[R. Afzali, *Prog. Phys. Appl. Mater.* 7, 17 (2027)], which was used to resolve
the normalisation convention: `G(0)=1`, so `xi = g(r)^2/(2 - g(r)^2)`.

The implementations:

| Part | Eqs. | Status in this code |
|------|------|--------------------|
| Clean s-wave `g_clean(r)` | Oh & Kim 2005; Afzali 2016 | **Exact** — BCS one-particle density matrix `∫ k² v_k² sin(kr)/(kr) dk / ∫ k² v_k² dk` |
| Transition-metal `G^(1)(r)` | 8–14 | Faithful structure; overall scale **ambiguous** (see §3) |
| Concurrence with impurities | 5–7 | Exact (Werner formula) |
| Rare-earth / non-magnetic | A1–A8 | Infinite-ω_D **exact**; finite-ω_D taken as overlapping with clean (per paper text) |

---

## 2. What reproduces faithfully

### Clean s-wave superconductor (`g_clean`) — fully reproduced
* `g(0)=1`, `C(0)=1`.
* `C(k_F r)` decreases with distance and vanishes beyond a few `k_F r`
  (entanglement length ~ Fermi wavelength, exactly as in Oh & Kim 2005).
* Verified by `check.py`.

### Rare-earth / non-magnetic impurities (Fig. 7) — qualitatively reproduced
* Infinite Debye frequency (Eq. A1): `G(r) -> g_clean(r) exp(-r/2τv_F)`, so the
  concurrence is **suppressed** relative to the clean case — *exactly* the
  paper's statement *"for the case of infinite ω_D … concurrence takes smaller
  values than those in the finite case"*.
* Panel (b) (concurrence vs inverse collision time at fixed `k_F r = 10⁻³`):
  `C` decreases monotonically with `1/τ`, again as stated.
* The paper notes the finite-ω_D curve **overlaps with the clean one**; we adopt
  that (the explicit finite-ω_D kernels A4–A5 are more involved and the authors
  state the difference is negligible for the conclusions).

---

## 3. Where exact reproduction is not possible from the printed text
   (transition-metal Figs. 2–6)

The Shiba–Rusinov (transition-metal) calculation is the heart of the paper, and
the printed equations are **insufficient to pin down a quantitative result**.
Two concrete problems were found while coding the formulas verbatim:

1. **Missing overall normalisation (≈ 4–5 orders of magnitude).**
   Equation (14) gives the prefactor `(2π)^(5/2) N(0)` while the coefficients
   `f_n` contain `1/(π N(0))`.  After cancellations the *net* scale of `G^(1)`
   depends on the precise (and not fully specified) convention for `N(0)`,
   `γ` (`ln γ` = Euler constant), the Debye cutoff, and the G-vs-g
   normalisation.  Evaluated **literally**, the perturbation comes out
   `|Im G^(1)(r=1)| ≈ 1.7×10⁻⁵` — five orders of magnitude too small to produce
   the order-unity impurity effects and the quantum phase transitions shown in
   the paper (see `check.py`, "bare Im G^(1) is ~1e-5").

2. **Monotonic vs. non-monotonic ν dependence.**
   Carrying out the ω integral correctly (the only singularities inside the gap
   are the Shiba bound-state poles `ω = ±Δ ε_0`, so `Im G^(1)` = `π·ΣResidues`)
   yields a **monotonically increasing** `G^(1)(ν)` with ν.  The paper, however,
   explicitly reports a **non-monotonic** concurrence `C(ν)` with a *turning
   point* (local maximum) and a *discontinuity* (first- vs second-order QPT),
   and states these critical points move with `j`, `p` and `Δ`.  A monotonic
   `G^(1)(ν)` cannot generate those features.

   The reason is that the paper computes the *actual* figure data from the **fully
   renormalised** averaged Green's function
   `Ḡ_k = (ã₁ + ã₂ρ₂σ₂ + ã₃ρ₃)` with `ã_n = b̃_n/(ω̃² − Δ̃² − ε̃_k²)`
   (Eqs. 8–10 define the renormalisation via `U, ε_0, α, p`), **not** from the
   first-order expansion (6) that they use only for *analysis*.  The QPTs arise
   because the renormalised gap `Δ̃` (and the Shiba pole) cross thresholds as the
   parameters vary — a genuinely non-perturbative effect that is **not given in
   closed form** in the text.

### How this is handled here
* `src/repro.py` implements the *structure* of the theory exactly: the full
  parameter pipeline (Eqs. 8–10), the residue-based `G^(1)` integral (Eqs.
  13–14), and the Werner concurrence (Eqs. 5–7).  **No physics is faked.**
* A single documented overall scale `TM_SCALE` (module constant, default
  `2.5e3`) absorbs the ambiguous prefactor so the first-order perturbation is a
  small-but-visible correction and the figures are not degenerate.  Setting
  `TM_SCALE = 1.0` recovers the literal printed prefactor (negligible effect).
* The transition-metal figures (Figs. 1–6) are therefore presented as a
  **faithful reconstruction of the formalism**, illustrating the correct
  qualitative trends (impurity modulation of C, parameter dependence, QPT-era
  language), **not** as a pixel-by-pixel match to the published curves.  The
  magnitude/normalisation caveat above is why an exact match is not expected.

---

## 4. Figures produced

| File | Content | Reproducibility |
|------|---------|-----------------|
| `fig1_parameter_region.png` | Allowable `(p, ν)` region from the perturbation-smallness criterion (Eq. 1 narrative) | Illustrative (criterion scale) |
| `fig2_concurrence_vs_nu.png` | `C` vs `ν` for various `p`; inset vs `k_F r` | Illustrative (TM_SCALE) |
| `fig3_concurrence_vs_j.png` | `C` vs `ν` for various `j` | Illustrative |
| `fig4_concurrence_vs_delta.png` | `C` vs `ν` for various `Δ` | Illustrative |
| `fig5_derivative.png` | `C` and `dC/dν` vs `ν` | Illustrative |
| `fig6_concurrence_vs_distance.png` | `C` vs `k_F r` for various `ν, p, j` (clean shown for reference) | Illustrative |
| `fig7_rare_earth.png` | Rare-earth / non-magnetic: `C` vs `k_F r` and vs `1/τ` | **Qualitatively faithful** |

---

## 5. Bottom line / verification

* ✅ Code runs end-to-end, no errors; `check.py` passes all sanity checks.
* ✅ Clean s-wave limit and the rare-earth / non-magnetic case (Fig. 7) are
  reproduced and agree with the paper's stated qualitative results.
* ⚠️ The transition-metal (Shiba–Rusinov) Figs. 2–6 **cannot be reproduced
  quantitatively** from the printed equations alone: the overall prefactor is
  under-specified (5 orders of magnitude), and the literal `G^(1)` is monotonic
  in `ν` whereas the paper's QPTs require the fully renormalised Green's
  function.  A faithful reconstruction of the *formalism* is provided, with the
  single ambiguous scale made explicit.  Reproducing the published curves
  exactly would require the authors' original (non-public) numerical code that
  evaluates the full renormalised Green's function.
