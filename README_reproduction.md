# Independent numerical audit of PRB 106, 024512 (2022)

**Paper:** N. Ebrahimian, M. Khosrojerdi, and R. Afzali, “Tuning of quantum
entanglement in a superconductor with transition-metal and rare-earth
impurities: Effect of potential scattering on quantum phase transitions,”
*Phys. Rev. B* **106**, 024512 (2022), DOI: 10.1103/PhysRevB.106.024512.

## Status first

This revision removes the previous empirical `TM_SCALE`, replaces the old
residue-only implementation, corrects equations directly visible in the
published PDF, and adds independent normalization, root, spectral, and cutoff
tests. It does **not** claim quantitative reproduction of the article’s seven
figures. The corrected literal Eq. (10), evaluated with the stated
`Delta/E_F=0.001`, gives an extremely large coefficient. With proper
frequency continuation and eta continuation, a causal branch can be followed at
the Figure-2 point and the sampled Method-B spectral function is positive.
However, the occupied equal-time result is strongly dependent on the momentum
and negative-frequency cutoffs and does not approach the reported concurrence
on the tested grids. That failure and its convergence data are exposed rather
than hidden in a fit.

The old curves were calibrated/qualitative and are overwritten by explicitly
labelled audit figures. No digitized curve is used as model input. No fitted
critical points, empirical multiplier, clipping of intermediate Werner
parameters, or synthetic discontinuity is used. The prescribed final
`max(0,...)` concurrence operation is retained. `results/figure_reproducibility.csv`
records the status panel by panel.

## Contents and run commands

```
src/repro.py          Clean BCS, Eq. (6) audit, TM coefficients, complex solver,
                      first-order and full-renormalized Green functions,
                      spectral and Appendix helpers
src/check.py          Equation-level and physical consistency tests
src/run_audit.py      Writes model outputs and convergence datasets to results/
src/digitize_reference.py  Pixel-digitizes the visible Fig. 2 inset for validation only
src/make_figures.py  Writes seven diagnostic/comparison plots
results/              Model outputs, convergence studies, and digitized Fig. 2 inset
figures/              Seven audit images; titles explicitly identify non-reproduction
```

Run (Python 3.11 tested):

```bash
python -m venv .venv
.venv/bin/pip install numpy scipy matplotlib pymupdf pillow
.venv/bin/python src/digitize_reference.py  # reference validation only
.venv/bin/python src/check.py
.venv/bin/python src/run_audit.py
.venv/bin/python src/make_figures.py
```

The local paper PDF was visually inspected at the printed equations on pp. 2–3
and the Appendix on pp. 5–6. The formula audit below refers to those typeset
expressions, not only text extraction. The bibliography identifies Oh and Kim
(2005), Afzali et al. (2016), Shiba (1968), Rusinov (1969), and Okabe–Nagi
(1983). The source PDFs for those separate papers are not bundled here, so
those references are not represented as independently re-derived from their
full texts in this revision.

## Verified equation reconstruction

### Units and clean Green function

Set `E_F=k_F=1`, `hbar=k_B=1`, `m=1/2`, and `v_F=k_F/m=2`. For the 3-D
parabolic band, the per-spin density of states used here is

\[
N_0=\frac{m k_F}{2\pi^2}=\frac{1}{4\pi^2}.
\]

The paper’s notation does not say whether its `N(0)` is per spin or total, nor
does it define the volume convention for the stated normalized concentration
`p`. These choices matter to the numerical values of `alpha` and `Gamma_n`.
They are declared rather than silently adjusted in code.

At zero temperature the normal equal-time BCS Green function is the occupied
weight of the negative-energy quasiparticle branch:

\[
G^{(0)}(r)\propto \int_0^\infty dk\,k^2 v_k^2\,\mathrm{sinc}(kr),\qquad
v_k^2=\frac12\left(1-\frac{\xi_k}{\sqrt{\xi_k^2+\Delta^2}}\right),
\quad \xi_k=k^2/(2m)-E_F.
\]

The reduced quantity is computed with the same integral in numerator and
normalizer, `g(r)=G(r)/G(0)`. The code uses the isotropic expression requested
in the task, `Lambda=|g|^2/(2-|g|^2)` and `C=max(0,(3 Lambda-1)/2)`. It obtains
`g(0)=1` and `C(0)=1` by normalization, not clipping. The high-momentum tail is
integrable; `results/clean_cutoff_convergence.csv` records cutoff sensitivity.
The clean local retarded BCS propagator is separately evaluated and its
spectral function is nonnegative, integrates to one within the finite-grid
error, and has occupied weight `v_k^2`.

At `k_F r=1`, the implementation gives `g=0.90350460` and `C_clean=0.53446998`.
At `k_Fr=0.5`, it gives `C=0.86002274`; by `k_Fr=2`, the concurrence is zero.
These are numerical results of the stated clean BCS equal-time construction,
not a digitized comparison to the clean curves in Figs. 6–7. The plotted
Figure-2 band 0.81–0.83 is the range reported by the paper/task and is shown
only as a reference band in the audit plot; it is not digitized data.

### First-order normalization: direct derivation versus printed Eq. (6)

Write `G(r)=G0(r)+G1(r)` and `G(0)=G00+G10`, and define
`g0=G0(r)/G00`. Expanding the *normalized* Green function gives

\[
\delta g(r)=\frac{G^{(1)}(r)-g_0(r)G^{(1)}(0)}{G^{(0)}(0)}.
\]

For `x=|g|^2`, `Lambda=x/(2-x)` has derivative
`dLambda/dx=2/(2-x)^2`. Therefore

\[
\boxed{\delta\Lambda=\frac{4\,\mathrm{Re}[g_0^*\delta g]}
{(2-|g_0|^2)^2}}.
\]

The `-g0 G1(0)` term is the correction from the normalization denominator; it
cannot be omitted. `normalized_first_order` implements this formula, and
`normalized_exact` evaluates the exact ratio using the truncated `G0+G1`.
The test suite compares the derivative of the exact ratio with the analytic
first-order expansion.

The typeset Eq. (6) instead prints

\[
\Lambda\simeq\Lambda^{(0)}+
\frac{4[(g^{(0)}(r))^2d(r)+q(r)]}
{[G^{(0)}(0)]^2[2-(g^{(0)}(r))^2]^2},
\quad d=\mathrm{Im}G^{(1)}(0)\mathrm{Im}G^{(0)}(0),\quad
q=-2\mathrm{Im}G^{(1)}(r)G^{(0)}(r).
\]

The literal expression is separately implemented as `published_eq6`; it is not
silently replaced. For general complex Green functions it is not algebraically
equivalent to the direct expansion: the latter contains
`2 Re[g0* (G1(r)-g0 G1(0))/G00]`, whereas the printed `d,q` combination has a
factor `-2` in the spatial term and a different explicit local term. An
unstated phase convention or identity might alter the comparison, but none is
provided with Eqs. (5)–(7). This is a **verified algebraic discrepancy under
generic normalization**, and a **suspected typographical/convention issue** in
the paper—not a claim that the authors’ intended convention is known.

### Transition-metal parameters and corrected factors

From the typeset PDF:

* `t1=(nu^2-j^2)^2+j^2+nu^2`, `t2=nu(1+nu^2-j^2)`, `t3=t1-2j^2`.
* `Gamma_n=p t_n/(16 gamma j^2 pi N(0))`.
* `zeta_1=U sqrt(1-U^2)/(epsilon_0^2-U^2)` and
  `zeta_2=zeta_3=sqrt(1-U^2)/(epsilon_0^2-U^2)`. The square root is printed in
  both Eq. (9) components.
* `epsilon_0=(1+nu^2-j^2)/sqrt((1+nu^2-j^2)^2+4j^2)`.
* `alpha=p/(8 Delta gamma pi N(0))` in Eq. (10); the `Delta` is present in the
  typeset denominator. The prior code omitted it.
* `ln(gamma)` is Euler’s constant, so `gamma=exp(0.5772156649)=1.781072418…`;
  it is not Euler’s constant itself.

Thus the prior code had two equation-level errors (missing `Delta` in `alpha`
and missing square roots in `zeta`) in addition to an empirical scale. The
corrected Figure-2 value with the declared free-electron DOS is
`alpha(p=0.3)=264.5815483`, while `Gamma_n` at `j=-0.8, nu=p=0.3` is
`(0.21342223, 0.02790509, -0.05115932)`. Eq. (10) is called dimensionless in
the paper, but `p`, `N(0)`, and the normalization volume are not specified
sufficiently to reconcile dimensions under a physical DOS with volume units.
In `E_F=k_F=1` units, the convention still has to be stated; it is not a
legitimate reason to tune an extra factor.

The paper gives no unique Fourier-transform convention for connecting its
momentum-space `G(k,omega)` normalization in Eq. (13) with the prefactor
`(2 pi)^(5/2)N(0)/(r k_F)` in Eq. (14), and does not identify the spin convention
for `N(0)`. This is material to dimensions and normalization, not something
that can be inferred from the observed concurrence without fitting.

## Two transition-metal computational pipelines

### Method A: first-order Eq. (13)–(14)

`perturbative_G1` implements the printed Eq. (13) numerator and denominator;
`first_order_integral_epsilon` integrates the printed restricted domain
`epsilon_k in [-omega_D,omega_D]`, `omega in [-Delta,Delta]` with explicit
retarded broadening. It does **not** treat the resulting value as a complete
equal-time Green function. The stated integral crosses Shiba poles at
`omega=±Delta epsilon_0`; the paper does not prescribe retarded versus
 time-ordered contours, principal values, occupied residues, or the continuum
spectral terms. A retarded `+i eta` mesh is one diagnostic prescription, not
uniquely implied by Eq. (14), and its resolution must be checked against eta.
The former code’s “sum of in-gap residues equals the full integral” assumption
was not justified and has been removed. For the literal Eq. (14) restricted
retarded integral at the Figure-2 center, a 16,001-point frequency grid and
501-point kinetic-energy grid give `Im G1(r=1)` values about `-1.8745`,
`-0.6884`, and `+6.5408` as eta is reduced from `1e-4` to `1e-5` to `1e-6`.
This is not eta-converged; the full mesh and eta dependence is recorded in
`results/methodA_eq14_integral_convergence.csv` and no concurrence is inferred
from this prescription-sensitive integral.

### Method B: full renormalized Green function

`renormalized_b` and `full_G11` implement the printed relations
`btilde_n=b_n+Gamma_n zeta_n` and the normal component of the denominator.
`solve_shiba_track` solves the unsquared complex Eq. (10), starts on the
`U=omega/Delta` branch at zero concentration, continues in concentration and
frequency, records the original-equation residual, and rejects roots with a
failed residual or lower-half-plane retarded `U` in this convention. It never
silently falls back to `U=omega/Delta`. The explicit approximation residual is
also available.

At `j=-0.8, nu=0.3, p=0.3`, a coarse alpha homotopy (`24` steps) often fails,
but a dense homotopy (`1536` steps), followed by eta continuation seeded from
the preceding root, tracks a causal solution at `omega=0.5 Delta` down to
`eta=0`. The limiting result is approximately
`U=0.4999939049 + 264.5831610 i`, with unsquared residual below `6e-14`.
This very large imaginary part is stable in the fixed-frequency eta test; the
root scan from negative to positive frequencies also has zero rejected points
on the 25-point validation grid in `figure2_nu_branch_scan.csv`. Thus the
previous categorical “no physical branch” conclusion was premature and has
been corrected here.

### Method-B equal-time result and Figure 2

`equal_time_full_spectrum` performs the occupied spectral reconstruction
requested in the task and does not add a second clean contribution. At
`eta=1e-5`, `omega_min=-10 E_F`, `n_omega=501`, `kmax=5 k_F`, and `n_k=251`,
the literal full-renormalized calculation gives, at `nu=p=0.3`,
`g(1)=0.6698184`, `Lambda=0.2892053`, and `C(1)=0`. The sampled spectrum is
positive (`min A=5.88e-5`) and the root residual is below `3e-13`. This is far
below the paper’s reported Figure-2 concurrence near 0.81–0.83 and it does not
show the claimed concurrence turning point/discontinuity. This is a real
numerical result from the printed Method-B equations, not a fit.

The critical limitation is convergence of the *equal-time momentum integral*:
with all other settings fixed, increasing `kmax` from 3 to 4, 5, 6, 8, and 12
changes `g(1)` approximately `0.7732, 0.7130, 0.6698, 0.6433, 0.6186,
0.5913`; concurrence changes from about `0.1396` at kmax=3 to zero by kmax=5.
The negative-frequency cutoff also matters: at kmax=5, changing `omega_min`
from -5 to -10 to -20 changes `g(1)` about `0.7183, 0.6698, 0.6263`. By
contrast, the frequency mesh from 501 to 2001 points at omega_min=-10 changes
g only by about 6e-6. These sweeps are in
`results/figure2_methodB_convergence.csv`.

At fixed kinetic energy `xi=0.02 E_F`, the full retarded spectral weight is
nonnegative on 2001 frequencies over `[-10,10] E_F` and integrates to 0.9864
(1001/2001-point estimates agree within 1e-8); this is finite-domain, not an
infinite-frequency sum rule. Eta continuation at a representative frequency
is converged down to eta=0. The occupied k-integral, however, is not converged
in `kmax` or `omega_min`. The literal renormalized model retains appreciable
high-energy spectral broadening, so the parabolic-band equal-time integral
cannot be treated as converged merely because the local spectral function is
positive. This is the present exact reproducibility blocker for Method B.

Method A and Method B are compared at fixed `(xi,omega)` in
`results/methodA_methodB_fixed_frequency.csv`. Their values differ strongly at
p=0.3, and the first-order Eq. (14) restricted integral is prescription- and
resolution-sensitive near its in-gap poles. No method is promoted as the
published Figure-2 calculation based on visual agreement. The adaptive nu grid
in `figure2_methodB_equal_time.csv` samples the paper-reported neighborhoods
near 0.35 and 0.65, but those values are validation locations only; no
critical point is imposed in the model.

## Pole, spectral, and QPT audit

For a full retarded propagator, the equal-time normal correlator is obtained
from occupied spectral weight, not an unqualified integral of `Im G` over the
gap alone. The clean BCS spectrum is independently checked: `A=-Im(G^R)/pi`
is positive and its total weight is one within broadening/grid error; the
negative-energy weight is `v_k^2`, reproducing the direct clean integral. At
the tested TM point, the Method-B spectrum is positive over the sampled
frequency/kinetic-energy mesh and its root residuals are small. The complete
infinite-band occupied integral still fails cutoff convergence, so no full
TM sum rule or normalized thermodynamic-limit concurrence is claimed.

No ground-state energy or independently defined many-body Hamiltonian
calculation is supplied by the concurrence equations. A cusp or derivative
feature in `C(nu)`—especially after the `max(0,...)` concurrence operation—does
not alone establish a ground-state QPT. Figure 5’s claimed first/second-order
classification is consequently **not verified**. This Method-B finite-grid
calculation is smooth in the sampled neighborhoods and has C=0 at kmax=5;
that is not evidence against a QPT because the normalized momentum integral is
cutoff-dependent. On the stated finite grid, central differences at
`nu=0.35` and `0.65` with steps `h=0.01` and `0.03` give both `dC/dnu=0` and
`d²C/dnu²=0` because the final concurrence is below its entanglement threshold.
The underlying Lambda derivatives are stable across the two steps (near 0.35,
`dLambda/dnu≈0.0037–0.0039` and `d²Lambda/dnu²≈-0.145`; near 0.65,
`-0.1072` and `-0.569` respectively). These derivatives are in
`figure2_methodB_derivative_convergence.csv`; they do not establish or exclude
a ground-state transition. Frequency, k, eta, alpha-homotopy, and spectral
meshes are reported; ground-state observables are not asserted to have converged.

## Appendix / rare-earth case

Appendix Eq. (A1) is implemented exactly as the clean Green function times
`exp[-r/(2 tau v_F)]`. Finite-Debye nonmagnetic frequency expressions printed
as Eqs. (A4)–(A5) are exposed as frequency-regime kernels. However, the paper
does not provide the collision time used in Fig. 7, a definite numerical
boundary/joining prescription between those regimes, or the full equal-time
spectral integration procedure. The prior code substituted the clean curve for
the finite-frequency result and duplicated an infinite-frequency curve; both
fabricated shortcuts have been removed. Figure 7 now shows only the clean
control and the exact scale-free Eq. (A1) relation; it is not called a
reproduction.

The magnetic Appendix also specifies only proportionalities
`1/tau_i ∝ V^2 ± S(S+1)J^2/4`; it does not give the material-specific constants
or impurity spin used for numeric curves. The previous effective-lifetime
substitution is removed.

## Figure-2 reference digitization and quantitative comparison

`src/digitize_reference.py` renders the bundled PDF’s page 3 at 2x and traces
the three colored curves in Fig. 2’s inset (`k_F r=0.995, 1.000, 1.005`). It
calibrates the linear axes from the visible labeled ticks (`nu=0.2,0.4,0.6,0.8`
and concurrence `0.810` through `0.830`), records every extracted pixel and
calibrated point in `results/reference_fig2_inset_digitized.csv`, and excludes
the inset legend overlay. The approximate vertical digitization uncertainty is
about 1–2 rendered pixels (roughly `2e-4` to `4e-4` in C); the trace is
validation data only.

The Method-B inset curves are sampled at the same `nu` values in
`figure2_methodB_inset_nu.csv`. Errors are evaluated at visible digitized
points by linear interpolation of the theoretical grid; no digitized value is
fed into the solver. At the declared finite-grid Method-B setup (`kmax=5`,
`omega_min=-10`, `eta=1e-5`), the concurrence is zero at the sampled points,
so the inset comparison gives:

| Distance curve | Visible points | RMSE | Max absolute error | MAE |
|---|---:|---:|---:|---:|
| `k_F r=0.995` | 172 | 0.81739 | 0.83000 | 0.81737 |
| `k_F r=1.000` | 199 | 0.81472 | 0.82830 | 0.81470 |
| `k_F r=1.005` | 192 | 0.81333 | 0.82702 | 0.81331 |

These large errors quantify a failed reproduction, not a successful match. They
are conditional on the stated finite cutoff; the convergence table shows that
this theoretical result itself is not cutoff-stable. The main Fig. 2
concentration traces (`p=0.299,0.300,0.301`) and Figs. 1, 3–7 have not been
fully digitized, so no metrics are invented for them.

## Reproducibility assessment by figure

| Figure | Result in this revision | Main blocker |
|---|---|---|
| 1 | Not reproduced; equation-derived `epsilon_0` and `max|Gamma_n|` diagnostics shown | Paper describes “smallness” assumptions but no quantitative criterion/threshold or exact surface construction |
| 2 | Inset digitized and compared against Method B; quantitative reproduction failed | Method-B C is zero at kmax=5 and g/C vary with integration cutoffs; main concentration traces not digitized |
| 3 | Not reproduced; `epsilon_0(j,nu)` diagnostic shown | Same TM equal-time normalization/cutoff problem |
| 4 | Clean BCS gap-control only | Impurity branch and exact gap-dependent procedure unresolved |
| 5 | No QPT verified; clean derivatives shown only as a control | No valid impurity curve or independent ground-state transition criterion |
| 6 | Clean BCS reference calculated | TM curves require a converged full-spectral momentum integral; article curve data not digitized |
| 7 | Eq. (A1) scale-free relation calculated | Collision times and finite-Debye equal-time prescription missing |

The CSV outputs separate numerical model outputs from the digitized inset
reference. `results/figure_reproducibility.csv` machine-reads panel assessments.
The Fig. 2 inset errors above are the only reported RMSE/maximum errors; the
other figure traces are not yet digitized, and Method B is not converged in its
momentum/frequency domain. Comparing a single cutoff choice as if it were a
definitive thermodynamic-limit prediction would be fabricated precision.

## Corrections to the previous implementation

1. Removed `TM_SCALE`, the high-momentum/contour residue multiplier and the
   explanatory claims that calibration was a justified prefactor.
2. Corrected Eq. (9) square roots and the Eq. (10) `Delta` factor from the
   typeset PDF.
3. Replaced real-root scanning and silent `U≈omega/Delta` fallback with
   complex continuation, residual checks, and causal rejection.
4. Replaced the ad-hoc Eq. (14) residue-only integral with an explicit
   retarded-broadened restricted-domain diagnostic; clarified it is not a full
   equal-time spectral reconstruction.
5. Implemented both literal printed Eq. (6) and independently expanded exact
   normalization; the discrepancy is tested/documented.
6. Removed concurrence clipping at the Werner-parameter level; invalid/singular
   intermediates now raise errors rather than being hidden.
7. Removed the phenomenological magnetic lifetime and the finite-Debye-as-clean
   substitution.
8. Replaced the previous “sanity checks pass, therefore reproduction” test with
   equation, normalization, spectral, and convergence checks whose scope is
   explicit.

## What would close the remaining gap

A reproducible quantitative result needs, at minimum, the authors’ precise
normalization/volume convention for `p` and `N(0)`, the intended Fourier
transform and spin-DOS convention, clarification of Eq. (6)’s phase/sign
conventions, the time-ordered/retarded prescription for Eqs. (13)–(14), a
numerical branch-selection rule for Eq. (10), and the numerical collision times
and finite-Debye regime procedure used for Fig. 7. Those inputs should be
resolved from the authors’ original calculation or an independent derivation;
none may be inferred by fitting the published curves.
