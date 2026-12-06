"""Equation-level checks for the audited PRB 106, 024512 implementation.

Run with ``.venv/bin/python src/check.py`` (dependencies: numpy, scipy).
These tests validate algebra, normalization, units bookkeeping, and numerical
residuals; they are not a claim that any paper curve has been reproduced.
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import repro


def check(name, cond, detail=''):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ''))
    return bool(cond)


def main():
    print('Equation and numerical audit: PRB 106, 024512')
    repro.print_setup()
    tests=[]
    g0=repro.g_clean(0)
    tests.append(check('normalized clean Green function at r=0',g0==1.0,f'g(0)={g0}'))
    C0=repro.concurrence_clean(0)
    tests.append(check('C(0)=1 without clipping',abs(C0-1)<1e-14,f'C(0)={C0:.16g}'))
    tests.append(check('concurrence bounded at sampled clean distances',
        all(0<=repro.concurrence_clean(r)<=1 for r in np.linspace(0,8,25))))
    # The derivative is checked against the exact linear expansion numerically.
    G00=1.3+0.2j; G0r=.81-.14j; G10=.03+.017j; G1r=-.012+.021j
    gf,lam1=repro.normalized_first_order(G0r,G00,G1r,G10)
    eps=1e-5
    _,lam_exact=repro.normalized_exact(G0r,G00,eps*G1r,eps*G10)
    gclean=G0r/G00
    lam0=repro.werner_parameter(gclean)
    deriv=(lam_exact-lam0)/eps
    deriv_formula=lam1-lam0
    tests.append(check('analytic first-order Lambda equals finite-difference exact normalization',
        abs(deriv-deriv_formula)<3e-5,
        f'derivative difference={abs(deriv-deriv_formula):.3g}'))
    # Published expression must not be assumed to equal the algebraic expansion.
    g=.7; im10=.02; im1r=.03
    pub=repro.published_eq6(g,1.,im1r,im10,1.)
    _,derived=repro.normalized_first_order(g,1.,im1r,im10)
    tests.append(check('Eq. (6) is retained separately from normalized expansion',
        abs(pub-derived)>1e-3,f'Eq6={pub:.8g}; normalized expansion={derived:.8g}'))
    # Printed definitions and dimensional correction.
    tests.append(check('gamma uses exp(Euler gamma)',
        abs(np.log(repro.GAMMA)-repro.EULER_GAMMA)<1e-15))
    tests.append(check('alpha includes Delta in the printed denominator',
        abs(repro.alpha_of(.3)-.3/(8*repro.DELTA*repro.GAMMA*np.pi*repro.N0))<1e-12,
        f'alpha(p=.3)={repro.alpha_of(.3):.6g}'))
    z=repro.zeta_vec(.2+.01j,repro.eps0_of(-.8,.3))
    tests.append(check('zeta contains sqrt(1-U^2)',
        np.allclose(z[0],(.2+.01j)*z[1])))
    # Tiny-concentration root test validates complex continuation and residual.
    w=np.array([-.0005,0,.0005])
    tr=repro.solve_shiba_track(w,-.8,.3,1e-8,eta=1e-6,alpha_steps=24)
    tests.append(check('complex Eq. (10) continuation residual at weak p',
        np.all(tr.success) and np.max(tr.residual)<1e-8,
        f'max residual={np.max(tr.residual):.3g}'))
    approx=w/repro.DELTA
    approx_res=np.array([abs(repro.shiba_residual(u,x+1e-6j,-.8,.3,.3))
                         for u,x in zip(approx,w)])
    tests.append(check('U=omega/Delta is not substituted for self-consistency',
        np.max(approx_res)>1e-2,f'Eq10 residual at p=.3: {approx_res}'))
    # Independent real-frequency clean spectral sum rule and occupied weight.
    omega=np.linspace(-2,2,50001)
    A=repro.spectral_function(repro.clean_G11_retarded(.35,omega,eta=1e-4))
    sw=repro.spectral_weight_check(omega,A)
    occ=repro.clean_occupied_weight(.35)
    tests.append(check('clean retarded spectral function is nonnegative and obeys sum rule',
        np.min(A)>=-1e-12 and abs(sw-1)<2e-3,f'min A={np.min(A):.3g}; integral A={sw:.7f}'))
    tests.append(check('occupied clean spectral weight equals v_k^2',
        abs(occ-repro._vk2(np.sqrt(2*repro.MASS*(.35+repro.EF))))<1e-14,
        f'n_occ(xi=.35)={occ:.8g}'))
    a4=repro.nm_finite_eq_a4(.02,.3,5.)
    a4_gap=repro.nm_finite_eq_a4(.02,.0005,5.)
    a5=repro.nm_finite_eq_a5(.02,.3,5.)
    tests.append(check('Appendix finite-Debye kernels respect stated A4 gap regime',
        np.isfinite(a4) and np.isnan(a4_gap) and np.isfinite(a5),
        f'A4={a4}, A4-in-gap={a4_gap}, A5={a5}'))
    tests.append(check('Appendix A1 multiplier is unity at zero distance',
        repro.nm_infinite_eq_a1_multiplier(0.,5.)==1.))
    conv=repro.convergence_clean(1.0)
    tests.append(check('clean integral cutoff convergence is reported',
        abs(conv[-1][1]-conv[-2][1])<2e-5,
        f'g(1), kmax 40/80: {conv[-2][1]:.9g}/{conv[-1][1]:.9g}'))
    # Continue the high-concentration root in eta; resetting the alpha homotopy
    # at each eta can select an unrelated algebraic branch.
    seed=None;etas=[1e-3,1e-5,1e-7,0.0];tracked=[]
    for eta in etas:
        q=repro.solve_shiba_track(np.array([.0005]),-.8,.3,.3,eta=eta,
                                  alpha_steps=1536,initial_U=seed)
        tracked.append(q)
        if q.success[0]:seed=q.U[0]
    eta_ok=all(q.success[0] and q.residual[0]<1e-8 for q in tracked)
    tests.append(check('Figure-2 complex root continues causally as eta approaches zero',
        eta_ok and all(q.U[0].imag>0 for q in tracked),
        f'eta residuals={[q.residual[0] for q in tracked]}'))
    try:
        full=repro.equal_time_full_spectrum(1.,-.8,.3,.3,omega_min=-10.,
            n_omega=501,kmax=5.,n_k=251,eta=1e-5,alpha_steps=1536)
        tests.append(check('Method-B sampled spectrum is positive at tested grid',
            full.min_A>=0 and full.min_occupation>=0,
            f'min A={full.min_A:.3g}; C(kmax=5)={full.concurrence:.6g}'))
        print(f'  Method-B result at kmax=5: g={full.g:.6f}, C={full.concurrence:.6g}; '
              'momentum-cutoff convergence is in results/.')
    except Exception as exc:
        tests.append(check('Method-B full spectrum grid evaluated',False,str(exc)))
    coarse=repro.solve_shiba_track(np.array([.0005]),-.8,.3,.3,eta=1e-6,alpha_steps=24)
    print('\nRoot-branch diagnostic:')
    print(f'  Coarse alpha homotopy accepted={coarse.success[0]}, residual={coarse.residual[0]:.3g}; '
          f'eta-continuated high-resolution U={tracked[-1].U[0]}, residual={tracked[-1].residual[0]:.3g}.')
    print('  Fixed-frequency retarded tests pass; full momentum convergence remains unresolved.')
    print(f'\n{sum(tests)}/{len(tests)} equation-level checks passed.')
    print('These tests do not establish quantitative reproduction of Figures 1-7.')
    return 0 if all(tests) else 1

if __name__=='__main__':
    raise SystemExit(main())
