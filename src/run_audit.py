"""Run reproducible numerical audit calculations and write small CSV datasets.

This writes outputs only from stated equations. It intentionally does not
produce digitized points or claim fitted paper-figure curves.
"""
from __future__ import annotations
import csv, os, sys
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import repro
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT=os.path.join(ROOT,'results');os.makedirs(OUT,exist_ok=True)

def write_csv(name,header,rows):
    with open(os.path.join(OUT,name),'w',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)

def main():
    clean=[]
    for r in np.linspace(0,8,161):
        clean.append([r,repro.g_clean(float(r)),repro.concurrence_clean(float(r))])
    write_csv('clean_bcs.csv',['kF_r','g=G(r)/G(0)','Lambda','C'],
              [[r,g,repro.werner_parameter(g),c] for r,g,c in clean])

    rows=[]
    j=-.8; D=repro.DELTA
    for nu in [.299,.300,.301]:
        for p in [.299,.300,.301]:
            gam=repro.gamma_vec(j,nu,p);e0=repro.eps0_of(j,nu)
            omega=.5*D;u=omega/D
            rows.append([j,nu,p,D,repro.OMEGA_D,repro.GAMMA,repro.N0,
                         e0,repro.alpha_of(p),*gam,
                         abs(repro.shiba_residual(u,omega+1e-6j,j,nu,p,D))])
    write_csv('figure2_equation_parameters.csv',
        ['j','nu','p','Delta_over_EF','omegaD_over_EF','gamma','N0_per_spin',
         'epsilon0','alpha_eq10','Gamma1','Gamma2','Gamma3',
         'abs_Eq10_residual_at_U_equals_omega_over_Delta'],rows)

    roots=[]
    w=.5*D
    for eta in [1e-3,1e-4,1e-5,1e-6,1e-7]:
        for steps in [24,96,384,1536]:
            tr=repro.solve_shiba_track(np.array([w]),j,.3,.3,eta=eta,alpha_steps=steps)
            u=tr.U[0]
            roots.append([.3,j,.3,w,eta,steps,u.real,u.imag,tr.residual[0],bool(tr.success[0])])
    write_csv('figure2_root_convergence.csv',
        ['p','j','nu','omega','eta','alpha_homotopy_steps','Re_U','Im_U',
         'unsquared_residual','retarded_candidate_accepted'],roots)

    # Parameter sampling is denser around the locations reported in Fig. 5;
    # these locations are validation windows only, never imposed on a curve.
    nus=np.unique(np.r_[np.arange(0,1.0001,.1),np.arange(.32,.3801,.01),
                        np.arange(.62,.6801,.01)])
    branch=[];wbranch=np.linspace(-.01,.0005,151)
    for nu in nus:
        tr=repro.solve_shiba_track(wbranch,j,float(nu),.3,
                                   eta=1e-6,alpha_steps=1536)
        branch.append([nu,tr.U[-1].real,tr.U[-1].imag,tr.residual[-1],
                       bool(np.all(tr.success)),int(np.count_nonzero(~tr.success))])
    write_csv('figure2_nu_branch_scan.csv',
        ['nu','Re_U_at_omega_0p5Delta','Im_U_at_omega_0p5Delta',
         'target_unsquared_residual','whole_frequency_track_accepted','rejected_frequency_points'],branch)

    # Fixed-(xi,omega) comparison of the two equations, not an equal-time
    # comparison. Method A is Eq. (13); Method B is the renormalized Eq. (8).
    method_rows=[];xi=.02
    for ptest in [1e-8,.3]:
        ws=np.array([-.5*D,0,.5*D])
        tr=repro.solve_shiba_track(ws,j,.3,ptest,eta=1e-6,alpha_steps=1536 if ptest==.3 else 24)
        for k,w in enumerate(ws):
            z=w+1e-6j;GA=repro.perturbative_G1(xi,z,j,.3,ptest)
            G0=repro.clean_G11_retarded(xi,z,eta=0)
            if tr.success[k]:GB=repro.full_G11(xi,z,j,.3,ptest,tr.U[k])
            else:GB=np.nan+1j*np.nan
            method_rows.append([ptest,j,.3,xi,w,1e-6,tr.U[k].real,tr.U[k].imag,
                tr.residual[k],bool(tr.success[k]),G0.real,G0.imag,GA.real,GA.imag,GB.real,GB.imag])
    write_csv('methodA_methodB_fixed_frequency.csv',
        ['p','j','nu','xi_k','omega','eta','Re_U','Im_U','unsquared_residual',
         'retarded_candidate_accepted','Re_clean_G0','Im_clean_G0','Re_methodA_Eq13',
         'Im_methodA_Eq13','Re_methodB_full_G','Im_methodB_full_G'],method_rows)

    # Method-A Eq. (14) restricted integral: explicit eta and omega-mesh study.
    int_rows=[]
    for etaA in [1e-4,1e-5,1e-6]:
        for nwA in [1001,4001,16001]:
            zA=repro.first_order_integral_epsilon(1.,j,.3,.3,omega_nodes=nwA,
                epsilon_nodes=501,eta=etaA)
            int_rows.append([1.,j,.3,.3,repro.OMEGA_D,etaA,nwA,501,zA.real,zA.imag])
    write_csv('methodA_eq14_integral_convergence.csv',
        ['kF_r','j','nu','p','omegaD','eta','omega_nodes','epsilon_nodes',
         'Re_restricted_G1','Im_restricted_G1'],int_rows)

    # Full renormalized spectral check at the Fig.-2 parameters and a fixed xi.
    # This is a one-momentum sum-rule/positivity diagnostic, not the requested
    # three-dimensional equal-time concurrence calculation.
    wm=np.linspace(-10.,10.,2001);eta=1e-6;xi=.02
    tm=repro.solve_shiba_track(wm,j,.3,.3,eta=eta,alpha_steps=1536)
    A=np.full(wm.shape,np.nan)
    for i,(wi,ui,ok) in enumerate(zip(wm,tm.U,tm.success)):
        if ok:A[i]=repro.spectral_function(repro.full_G11(xi,wi+1j*eta,j,.3,.3,ui))
    spec_rows=[[wi,ui.real,ui.imag,res,bool(ok),aa] for wi,ui,res,ok,aa
               in zip(wm,tm.U,tm.residual,tm.success,A)]
    write_csv('figure2_tm_spectrum_xi0p02.csv',
        ['omega','Re_U','Im_U','unsquared_residual','accepted','A11'],spec_rows)
    sums=[]
    for stride in [2,1]:
        valid=np.isfinite(A[::stride])
        weight=np.trapezoid(np.nan_to_num(A[::stride]),wm[::stride])
        sums.append([len(wm[::stride]),eta,float(np.nanmin(A)),float(np.nanmax(A)),
                     int(np.count_nonzero(~np.isfinite(A[::stride]))),weight])
    write_csv('figure2_tm_spectral_sumrule.csv',
        ['frequency_nodes','eta','min_A','max_A','rejected_points','integrated_weight_omega_minus10_to10'],sums)

    # Eta continuation at a fixed frequency uses the preceding U as the seed,
    # which is different from restarting the alpha homotopy at every eta.
    eta_rows=[];seed=None;wf=.5*D;xi=.02
    for eta in [1e-3,1e-4,1e-5,1e-6,1e-7,3e-8,1e-8,0.0]:
        tr=repro.solve_shiba_track(np.array([wf]),j,.3,.3,eta=eta,
                                   alpha_steps=1536,initial_U=seed)
        u=tr.U[0];G=repro.full_G11(xi,wf+1j*eta,j,.3,.3,u) if tr.success[0] else np.nan+1j*np.nan
        eta_rows.append([eta,u.real,u.imag,tr.residual[0],bool(tr.success[0]),
                         repro.spectral_function(G) if tr.success[0] else np.nan])
        if tr.success[0]:seed=u
    write_csv('figure2_eta_continuation.csv',
        ['eta','Re_U','Im_U','unsquared_residual','accepted','A11_at_omega_half_Delta'],eta_rows)
    tol_seed=repro.solve_shiba_track(np.array([wf]),j,.3,.3,eta=1e-3,alpha_steps=1536).U[0]
    tol_rows=[]
    for tol in [1e-8,1e-10,1e-12]:
        tr=repro.solve_shiba_track(np.array([wf]),j,.3,.3,eta=1e-6,
                                   initial_U=tol_seed,root_tol=tol)
        tol_rows.append([tol,tr.U[0].real,tr.U[0].imag,tr.residual[0],bool(tr.success[0])])
    write_csv('figure2_root_tolerance.csv',
        ['root_xtol','Re_U','Im_U','unsquared_residual','accepted'],tol_rows)

    # Full occupied-spectrum Method-B results: parameter, distance, and
    # numerical convergence sweeps. These are model outputs, not reference data.
    spec_cfg=dict(omega_min=-10.,n_omega=501,kmax=5.,n_k=251,eta=1e-5,alpha_steps=1536)
    def spectrum_row(r,jj,nn,pp,tag):
        try:
            x=repro.equal_time_full_spectrum(r,jj,nn,pp,**spec_cfg)
            return [tag,r,jj,nn,pp,x.g,x.Lambda,x.concurrence,x.F0,x.Fr,
                    x.min_A,x.min_occupation,x.max_root_residual,'ok']
        except Exception as exc:
            return [tag,r,jj,nn,pp,'','','','','','','','',f'failed: {exc}']
    tm_rows=[]
    for nu in [0,.1,.2,.3,.32,.34,.35,.36,.38,.4,.5,.6,.62,.64,.65,.66,.68,.7,.8,.9,1.]:
        tm_rows.append(spectrum_row(1.,j,nu,.3,'nu scan'))
    for pval in [.299,.3,.301]:
        tm_rows.append(spectrum_row(1.,j,.3,pval,'p scan'))
    write_csv('figure2_methodB_equal_time.csv',
        ['sweep','kF_r','j','nu','p','g','Lambda','C','F0','Fr','min_A',
         'min_occupied_weight','max_root_residual','status'],tm_rows)
    nr=[q for q in tm_rows if q[0]=='nu scan' and q[-1]=='ok']
    nux=np.asarray([q[3] for q in nr]);lamx=np.asarray([q[6] for q in nr]);cx=np.asarray([q[7] for q in nr])
    dc=np.gradient(cx,nux,edge_order=2);d2c=np.gradient(dc,nux,edge_order=2)
    dl=np.gradient(lamx,nux,edge_order=2);d2l=np.gradient(dl,nux,edge_order=2)
    deriv_rows=[[x,y,z,u,v] for x,y,z,u,v in zip(nux,dc,d2c,dl,d2l)]
    write_csv('figure2_methodB_derivatives.csv',
        ['nu','dC_dnu','d2C_dnu2','dLambda_dnu','d2Lambda_dnu2'],deriv_rows)
    deriv_conv=[]
    for target in [.35,.65]:
        lookup={round(float(q[3]),8):(float(q[6]),float(q[7])) for q in nr}
        for h in [.01,.03]:
            minus=lookup[round(target-h,8)];center=lookup[round(target,8)];plus=lookup[round(target+h,8)]
            dlam=(plus[0]-minus[0])/(2*h);d2lam=(plus[0]-2*center[0]+minus[0])/(h*h)
            dc=(plus[1]-minus[1])/(2*h);d2c=(plus[1]-2*center[1]+minus[1])/(h*h)
            deriv_conv.append([target,h,dc,d2c,dlam,d2lam])
    write_csv('figure2_methodB_derivative_convergence.csv',
        ['reported_candidate_nu','central_difference_step','dC_dnu','d2C_dnu2',
         'dLambda_dnu','d2Lambda_dnu2'],deriv_conv)
    dist=repro.equal_time_full_spectrum_many_r([.995,1.,1.005],j,.3,.3,**spec_cfg)
    write_csv('figure2_methodB_distance.csv',
        ['kF_r','j','nu','p','g','Lambda','C','F0','Fr','min_A','max_root_residual'],
        [[r,j,.3,.3,x.g,x.Lambda,x.concurrence,x.F0,x.Fr,x.min_A,x.max_root_residual]
         for r,x in zip([.995,1.,1.005],dist)])
    inset_rows=[]
    for nu in [0,.1,.2,.3,.32,.34,.35,.36,.38,.4,.5,.6,.62,.64,.65,.66,.68,.7,.8,.9,1.]:
        try:
            xs=repro.equal_time_full_spectrum_many_r([.995,1.,1.005],j,nu,.3,**spec_cfg)
            inset_rows.extend([[r,nu,x.g,x.Lambda,x.concurrence,x.F0,x.min_A,x.max_root_residual,'ok']
                               for r,x in zip([.995,1.,1.005],xs)])
        except Exception as exc:
            inset_rows.extend([[r,nu,'','','','','','',f'failed: {exc}'] for r in [.995,1.,1.005]])
    write_csv('figure2_methodB_inset_nu.csv',
        ['kF_r','nu','g','Lambda','C','F0','min_A','max_root_residual','status'],inset_rows)

    # Digitized PDF inset is validation-only. Evaluate errors only at visible
    # digitized pixels; never pass those data to the theory model.
    refpath=os.path.join(OUT,'reference_fig2_inset_digitized.csv')
    if os.path.exists(refpath):
        ref=list(csv.DictReader(open(refpath)));metrics=[]
        model=list(csv.DictReader(open(os.path.join(OUT,'figure2_methodB_inset_nu.csv'))))
        for label,rval in [('kFr_0.995',.995),('kFr_1.000',1.),('kFr_1.005',1.005)]:
            rp=[q for q in ref if q['curve']==label]
            mp=[q for q in model if float(q['kF_r'])==rval and q['status']=='ok']
            mx=np.asarray([float(q['nu']) for q in mp]);my=np.asarray([float(q['C']) for q in mp])
            rv=np.asarray([float(q['C_digitized']) for q in rp]);rx=np.asarray([float(q['nu']) for q in rp])
            pred=np.interp(rx,mx,my);err=pred-rv
            metrics.append([label,len(err),float(np.sqrt(np.mean(err*err))),float(np.max(np.abs(err))),
                            float(np.mean(np.abs(err))),float(np.min(rx)),float(np.max(rx))])
        write_csv('figure2_digitized_inset_metrics.csv',
            ['curve','visible_digitized_points','RMSE','max_abs_error','MAE','nu_min','nu_max'],metrics)

    convB=[]
    for km in [3.,4.,5.,6.,8.,12.]:
        nk=int(km*80)+1
        # Use the requested cutoff explicitly for this convergence sequence.
        try:
            x=repro.equal_time_full_spectrum(1.,j,.3,.3,omega_min=-10.,n_omega=501,
                kmax=km,n_k=nk,eta=1e-5,alpha_steps=1536)
            convB.append([km,nk,-10.,501,1e-5,x.g,x.Lambda,x.concurrence,x.F0,x.Fr,
                          x.min_A,x.max_root_residual,'ok'])
        except Exception as exc:
            convB.append([km,nk,-10.,501,1e-5,'','','','','','','',f'failed: {exc}'])
    for nw in [251,501,1001,2001]:
        try:
            x=repro.equal_time_full_spectrum(1.,j,.3,.3,omega_min=-10.,n_omega=nw,
                kmax=5.,n_k=401,eta=1e-5,alpha_steps=1536)
            convB.append([5.,401,-10.,nw,1e-5,x.g,x.Lambda,x.concurrence,x.F0,x.Fr,
                          x.min_A,x.max_root_residual,'frequency mesh'])
        except Exception as exc:convB.append([5.,401,-10.,nw,1e-5,'','','','','','','',f'failed: {exc}'])
    for omin in [-5.,-10.,-20.]:
        try:
            x=repro.equal_time_full_spectrum(1.,j,.3,.3,omega_min=omin,n_omega=501,
                kmax=5.,n_k=401,eta=1e-5,alpha_steps=1536)
            convB.append([5.,401,omin,501,1e-5,x.g,x.Lambda,x.concurrence,x.F0,x.Fr,
                          x.min_A,x.max_root_residual,'omega cutoff'])
        except Exception as exc:convB.append([5.,401,omin,501,1e-5,'','','','','','','',f'failed: {exc}'])
    for et in [1e-4,1e-5,1e-6]:
        try:
            x=repro.equal_time_full_spectrum(1.,j,.3,.3,omega_min=-10.,n_omega=501,
                kmax=5.,n_k=401,eta=et,alpha_steps=1536)
            convB.append([5.,401,-10.,501,et,x.g,x.Lambda,x.concurrence,x.F0,x.Fr,
                          x.min_A,x.max_root_residual,'eta'])
        except Exception as exc:convB.append([5.,401,-10.,501,et,'','','','','','','',f'failed: {exc}'])
    write_csv('figure2_methodB_convergence.csv',
        ['kmax','n_k','omega_min','n_omega','eta','g','Lambda','C','F0','Fr',
         'min_A','max_root_residual','sweep_status'],convB)

    # Clean spectral sum-rule convergence in broadening and frequency mesh.
    sp=[];xi=.35
    for eta in [1e-3,3e-4,1e-4]:
        for nw in [50001,100001,200001]:
            om=np.linspace(-2,2,nw)
            A=repro.spectral_function(repro.clean_G11_retarded(xi,om,eta=eta))
            sp.append([eta,nw,om[1]-om[0],A.min(),repro.spectral_weight_check(om,A)])
    write_csv('clean_spectral_convergence.csv',
        ['eta','frequency_nodes','domega','min_spectral_density','integrated_spectral_weight'],sp)

    conv=[]
    for r in [.25,.5,1.,2.,4.]:
        for kmax,g in repro.convergence_clean(r):
            conv.append([r,kmax,g,repro.concurrence_from_lambda(repro.werner_parameter(g))])
    write_csv('clean_cutoff_convergence.csv',['kF_r','kmax_over_kF','g','C'],conv)

    statuses=[
      (1,'Not reproduced: paper describes smallness conditions but gives no numeric threshold or explicit surface criterion.'),
      (2,'Fig. 2 inset is digitized and compared; Method B does not reproduce it (large RMSE) and its equal-time result is cutoff-dependent. Main p-curves remain undigitized.'),
      (3,'Not reproduced quantitatively: causal root branch is tracked, but the normalized equal-time momentum integral remains cutoff-dependent.'),
      (4,'Not reproduced: clean BCS gap dependence is calculable, but impurity curves depend on unresolved branch/prescription.'),
      (5,'No QPT claim: convergence of concurrence derivatives and independent ground-state diagnostics not established.'),
      (6,'Clean baseline computed; impurity curves not validated quantitatively.'),
      (7,'Infinite-Debye Eq. (A1) is explicit; collision times are unspecified and finite-Debye formulas are frequency-regime expressions, not an equal-time recipe.')]
    write_csv('figure_reproducibility.csv',['figure','assessment'],statuses)
    print('Wrote CSV audit results to',OUT)
    print('Digitized inset data were used only for validation metrics, never as model input.')
if __name__=='__main__':main()
