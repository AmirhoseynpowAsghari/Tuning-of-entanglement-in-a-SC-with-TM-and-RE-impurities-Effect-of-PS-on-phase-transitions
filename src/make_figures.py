"""Generate equation-audit figures; none are asserted to reproduce the paper."""
from __future__ import annotations
import os,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import repro
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG=os.path.join(ROOT,'figures');os.makedirs(FIG,exist_ok=True)
plt.rcParams.update({'figure.dpi':130,'font.size':10,'axes.grid':True,'grid.alpha':.25})

def save(fig,name):
    fig.tight_layout();fig.savefig(os.path.join(FIG,name),bbox_inches='tight');plt.close(fig)

def fig1():
    js=np.linspace(-1,-.2,100);nus=np.linspace(0,1,100)
    J,N=np.meshgrid(js,nus);E=np.abs(np.vectorize(repro.eps0_of)(J,N))
    G=np.empty_like(E)
    for i,n in enumerate(nus):
        for k,j in enumerate(js):G[i,k]=repro.smallness_ratio(j,n,.3)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for a,z,title in [(ax[0],E,'|ε₀(j, ν)|'),(ax[1],G,'maxₙ |Γₙ| at p=0.3')]:
        im=a.contourf(js,nus,z,levels=20,cmap='viridis');fig.colorbar(im,ax=a)
        a.set(xlabel='j',ylabel='ν',title=title)
    fig.suptitle('Fig. 1 audit diagnostics — not the paper allowable-region surface')
    save(fig,'fig1_parameter_region.png')

def fig2():
    import csv
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.2))
    ref=list(csv.DictReader(open(os.path.join(ROOT,'results','reference_fig2_inset_digitized.csv'))))
    model=list(csv.DictReader(open(os.path.join(ROOT,'results','figure2_methodB_inset_nu.csv'))))
    colors={'kFr_0.995':'tab:blue','kFr_1.000':'tab:orange','kFr_1.005':'tab:red'}
    for label,rval in [('kFr_0.995',.995),('kFr_1.000',1.),('kFr_1.005',1.005)]:
        q=sorted([x for x in ref if x['curve']==label],key=lambda x:float(x['nu']))
        a.plot([float(x['nu']) for x in q],[float(x['C_digitized']) for x in q],
               color=colors[label],lw=1.5,label=f'article inset, r={rval:g}')
        m=sorted([x for x in model if float(x['kF_r'])==rval and x['status']=='ok'],
                 key=lambda x:float(x['nu']))
        a.plot([float(x['nu']) for x in m],[float(x['C']) for x in m],
               color=colors[label],ls='--',marker='.',ms=3,label=f'Method B, r={rval:g}')
    a.set(xlabel='ν',ylabel='C',title='Figure 2 inset: digitized article vs Method B (kmax=5)')
    a.legend(fontsize=6,ncol=2)
    conv=list(csv.DictReader(open(os.path.join(ROOT,'results','figure2_methodB_convergence.csv'))))
    kval=[q for q in conv if q['sweep_status']=='ok' and float(q['kmax']) in [3.,4.,5.,6.,8.,12.]]
    kmax=np.array([float(q['kmax']) for q in kval]);cval=np.array([float(q['C']) for q in kval]);gval=np.array([float(q['g']) for q in kval])
    b.plot(kmax,cval,'o-',label='C');b.axhspan(.81,.83,color='tab:orange',alpha=.17,label='article-reported range')
    b.set(xlabel='momentum cutoff kmax/kF',ylabel='C',title='Method B cutoff sensitivity at ν=0.3')
    b2=b.twinx();b2.plot(kmax,gval,'s--',color='tab:green',label='g(r)');b2.set_ylabel('normalized g(r)')
    h1,l1=b.get_legend_handles_labels();h2,l2=b2.get_legend_handles_labels();b.legend(h1+h2,l1+l2,fontsize=7)
    fig.suptitle('Fig. 2 audit — computed Method B does not quantitatively reproduce the reported concurrence')
    save(fig,'fig2_concurrence_vs_nu.png')

def fig3():
    nus=np.linspace(0,1,301);fig,ax=plt.subplots(figsize=(6.5,4.2))
    for j in [-.3,-.5,-.64,-.8,-1.]:ax.plot(nus,[repro.eps0_of(j,n) for n in nus],label=f'j={j:g}')
    ax.set(xlabel='ν',ylabel='ε₀',title='Shiba parameter from Eq. (10) definition')
    ax.legend(ncol=2);fig.suptitle('Fig. 3 audit diagnostic — not the paper concurrence curves')
    save(fig,'fig3_concurrence_vs_j.png')

def fig4():
    base=repro.DELTA;ds=base*np.array([.5,1,2,4]);rs=np.linspace(0,4,161)
    fig,ax=plt.subplots(figsize=(6.5,4.2))
    for d in ds:
        repro.set_delta(float(d));ax.plot(rs,[repro.concurrence_clean(r) for r in rs],label=f'Delta/EF={d:g}')
    repro.set_delta(base)
    ax.set(xlabel='kF r',ylabel='C',title='Clean BCS gap dependence (no impurity)')
    ax.legend();fig.suptitle('Fig. 4 audit control — impurity-dependent curves not reproduced')
    save(fig,'fig4_concurrence_vs_delta.png')

def fig5():
    nus=np.linspace(.05,.99,401);c=np.full_like(nus,repro.concurrence_clean(1.0))
    d1=np.gradient(c,nus,edge_order=2);d2=np.gradient(d1,nus,edge_order=2)
    fig,(a,b)=plt.subplots(1,2,figsize=(9,3.8))
    a.plot(nus,c);a.set(xlabel='ν',ylabel='C',title='Clean control (independent of ν)')
    b.plot(nus,d1,label='dC/dν');b.plot(nus,d2,label='d²C/dν²');b.legend()
    b.set(xlabel='ν',title='No QPT diagnostic in clean control')
    fig.suptitle('Fig. 5 audit — impurity critical points not established')
    save(fig,'fig5_derivative.png')

def fig6():
    rs=np.linspace(.02,8,300);fig,ax=plt.subplots(figsize=(6.7,4.2))
    ax.plot(rs,[repro.concurrence_clean(r) for r in rs],color='black',label='clean BCS')
    ax.set(xlabel='kF r',ylabel='C',title='Clean equal-time BCS reference')
    ax.legend();fig.suptitle('Fig. 6 audit — no TM curves without validated impurity calculation')
    save(fig,'fig6_concurrence_vs_distance.png')

def fig7():
    rs=np.linspace(0,5,220);fig,(a,b)=plt.subplots(1,2,figsize=(9.5,3.9))
    a.plot(rs,[repro.concurrence_clean(r) for r in rs],color='black',label='clean')
    a.set(xlabel='kF r',ylabel='C',title='Clean control')
    x=np.linspace(0,4,200);g=repro.g_clean(1.0)*np.exp(-x/2)
    c=[repro.concurrence_from_lambda(repro.werner_parameter(gi)) for gi in g]
    b.plot(x,c,color='tab:red');b.set(xlabel='x = r/(tau vF)',ylabel='C',
        title='Appendix Eq. (A1), dimensionless scattering coordinate')
    fig.suptitle('Fig. 7 audit — finite-Debye equal-time recipe and tau unresolved')
    save(fig,'fig7_rare_earth.png')

def main():
    repro.print_setup()
    for f in [fig1,fig2,fig3,fig4,fig5,fig6,fig7]:f()
    print('Wrote seven explicitly labeled audit figures; none claim quantitative reproduction.')
if __name__=='__main__':main()
