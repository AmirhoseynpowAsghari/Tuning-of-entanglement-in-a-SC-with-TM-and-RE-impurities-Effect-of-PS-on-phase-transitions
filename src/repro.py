"""Audited equations for PRB 106, 024512 (2022); no fitted calibration."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.optimize import root
from scipy.integrate import quad
EF=1.; KF=1.; MASS=.5; VF=KF/MASS; DELTA=1e-3; OMEGA_D=.1
EULER_GAMMA=.5772156649015328606
GAMMA=float(np.exp(EULER_GAMMA))
N0=MASS*KF/(2*np.pi**2) # 3-D parabolic DOS per spin per volume

def set_delta(value):
    global DELTA
    if value<=0:raise ValueError('Delta must be positive')
    DELTA=float(value);_clean_denominator.cache_clear()
def print_setup():
    print(f'units: E_F=k_F=1, m={MASS:g}, v_F={VF:g}')
    print(f'Delta={DELTA:g}, omega_D={OMEGA_D:g}, N0(per spin)={N0:.10g}')
    print(f'gamma=exp(EulerGamma)={GAMMA:.10g}; no TM_SCALE or fitted factors')
def _vk2(k):
    xi=k*k/(2*MASS)-EF
    return .5*(1-xi/np.hypot(xi,DELTA))
@lru_cache(maxsize=1)
def _clean_denominator():
    return quad(lambda k:k*k*_vk2(k),0,40,epsabs=1e-11,epsrel=2e-10,limit=600)[0]
def g_clean(r,kmax=40.):
    r=abs(float(r))
    if r==0:return 1.
    num=quad(lambda k:k*k*_vk2(k)*np.sinc(k*r/np.pi),0,kmax,epsabs=2e-10,epsrel=2e-8,limit=1000)[0]
    den=quad(lambda k:k*k*_vk2(k),0,kmax,epsabs=1e-11,epsrel=2e-10,limit=600)[0]
    return num/den
def werner_parameter(g):
    x=float(abs(g)**2)
    if x>=2:raise ValueError('normalized Green function yields singular Werner denominator')
    return x/(2-x)
def concurrence_from_lambda(lam):return max(0.,(3*lam-1)/2)
def concurrence_clean(r):return concurrence_from_lambda(werner_parameter(g_clean(r)))

def normalized_first_order(g0_r,G0_at0,G1_r,G1_at0):
    """First-order g,Lambda from gfull=(G0+G1)(r)/(G0+G1)(0)."""
    if G0_at0==0:raise ZeroDivisionError('G0(0) must be nonzero')
    g0=g0_r/G0_at0;dg=(G1_r-g0*G1_at0)/G0_at0;x0=abs(g0)**2
    if x0>=2:raise ValueError('invalid clean normalized Green function')
    lam0=x0/(2-x0);dlam=4*np.real(np.conjugate(g0)*dg)/(2-x0)**2
    return g0+dg,float(lam0+dlam)
def normalized_exact(g0_r,G0_at0,G1_r,G1_at0):
    den=G0_at0+G1_at0
    if den==0:raise ZeroDivisionError('full local Green function vanishes')
    g=(g0_r+G1_r)/den
    return g,werner_parameter(g)
def published_eq6(g0_r,G0_at0,im_G1_r,im_G1_at0,im_G0_at0):
    """Literal printed Eq. (6)-(7), including its real-scalar squares."""
    g=g0_r/G0_at0;lam0=werner_parameter(g)
    d=im_G1_at0*im_G0_at0;q=-2*im_G1_r*g0_r
    correction=4*(g**2*d+q)/(G0_at0**2*(2-g**2)**2)
    return float(lam0+np.real(correction))

def eps0_of(j,nu):
    a=1+nu*nu-j*j
    return a/np.sqrt(a*a+4*j*j)
def t_vec(j,nu):
    t1=(nu*nu-j*j)**2+j*j+nu*nu;t2=nu*(1+nu*nu-j*j)
    return t1,t2,t1-2*j*j
def gamma_vec(j,nu,p):
    if j==0:raise ValueError('parameterization singular at j=0')
    return p*np.asarray(t_vec(j,nu))/(16*GAMMA*j*j*np.pi*N0)
def alpha_of(p):return p/(8*DELTA*GAMMA*np.pi*N0)
def zeta_vec(U,eps0):
    s=np.sqrt(1-U*U+0j);den=eps0*eps0-U*U
    return np.asarray([U*s/den,s/den,s/den],dtype=complex)
def shiba_residual(U,omega,j,nu,p,delta=None):
    D=DELTA if delta is None else delta;a=p/(8*D*GAMMA*np.pi*N0);e0=eps0_of(j,nu)
    return U-a*U*np.sqrt(1-U*U+0j)/(e0*e0-U*U)-omega/D
@dataclass
class RootTrack:
    omega:np.ndarray;U:np.ndarray;residual:np.ndarray;success:np.ndarray;eta:float

def solve_shiba_track(omega,j,nu,p,eta=1e-5,delta=None,alpha_steps=24,initial_U=None,root_tol=1e-11):
    """Complex Eq. (10) continuation. Rejects residual failures and Im(U)<0.

    initial_U seeds eta continuation at the first frequency. No omega/Delta
    fallback is used. For finite-step frequency continuation large jumps are
    sub-divided to avoid silent switching between algebraic roots.
    """
    D=DELTA if delta is None else float(delta)
    if eta<0:raise ValueError('eta must be nonnegative')
    w=np.asarray(omega,dtype=float);order=np.argsort(w)
    out=np.full(w.shape,np.nan+1j*np.nan,complex);res=np.full(w.shape,np.inf);ok=np.zeros(w.shape,bool)
    alpha=p/(8*D*GAMMA*np.pi*N0);prev=initial_U;prev_z=None;seeded=initial_U is not None;e02=eps0_of(j,nu)**2
    def solve_at(z,seed,a):
        def fun(v):
            q=v[0]+1j*v[1];f=q-a*q*np.sqrt(1-q*q+0j)/(e02-q*q)-z
            return [f.real,f.imag]
        sol=root(fun,[seed.real,seed.imag],method='hybr',options={'xtol':root_tol})
        q=sol.x[0]+1j*sol.x[1];rr=q-a*q*np.sqrt(1-q*q+0j)/(e02-q*q)-z
        return q,abs(rr),bool(np.isfinite(q) and abs(rr)<=2e-7 and q.imag>=-1e-10)
    for idx in order:
        z=(w[idx]+1j*eta)/D;good=True
        if prev is None:
            u=z
            for ah in np.linspace(0,alpha,max(2,alpha_steps+1))[1:]:
                u,_,valid=solve_at(z,u,ah)
                if not valid:good=False;break
        elif seeded:
            u,_,good=solve_at(z,prev,alpha);seeded=False
        else:
            dz=z-prev_z;nsub=max(1,int(np.ceil(abs(dz)/.5)));u=prev
            for step in range(1,nsub+1):
                u,_,valid=solve_at(prev_z+dz*step/nsub,u,alpha)
                if not valid:good=False;break
        out[idx]=u;res[idx]=abs(shiba_residual(u,w[idx]+1j*eta,j,nu,p,D))
        good=good and res[idx]<=2e-7 and u.imag>=-1e-10;ok[idx]=good
        if good:prev=u;prev_z=z
        elif prev_z is None:prev=None;seeded=False
    return RootTrack(w,out,res,ok,eta)

def renormalized_b(omega,j,nu,p,U):
    return np.asarray([omega,DELTA,0.],complex)+gamma_vec(j,nu,p)*zeta_vec(U,eps0_of(j,nu))
def full_G11(kinetic_energy,omega,j,nu,p,U):
    b=renormalized_b(omega,j,nu,p,U);eps=np.asarray(kinetic_energy,dtype=complex)
    tw,td,te=b[0],b[1],eps+b[2]
    return (tw+te)/(tw*tw-td*td-te*te)
def perturbative_G1(kinetic_energy,omega,j,nu,p):
    """Method A, Eq. (13); caller supplies causal omega+i eta."""
    eps=np.asarray(kinetic_energy,dtype=complex);D=DELTA;e0=eps0_of(j,nu);gm=gamma_vec(j,nu,p)
    s=np.sqrt(D*D-omega*omega+0j);den=(omega*omega-D*D-eps*eps)**2*(omega*omega-D*D*e0*e0)
    num=gm[0]*omega*((omega+eps)**2+D*D)-2*gm[1]*D*D*(omega+eps)-gm[2]*s*((omega+eps)**2-D*D)
    return s*num/den
def first_order_integral_epsilon(r,j,nu,p,omega_nodes=1201,epsilon_nodes=1001,eta=1e-5):
    """Retarded-regularized Eq. (14) restricted-domain diagnostic."""
    if eta<=0:raise ValueError('retarded broadening eta must be positive')
    es=np.linspace(-OMEGA_D,OMEGA_D,epsilon_nodes);ws=np.linspace(-DELTA,DELTA,omega_nodes)
    ee,ww=np.meshgrid(es,ws,indexing='ij');val=perturbative_G1(ee,ww+1j*eta,j,nu,p)
    if r==0:spatial=KF+ee/VF;pref=(2*np.pi)**2.5*N0/KF
    else:spatial=np.sin(KF*r+ee*r/VF);pref=(2*np.pi)**2.5*N0/(r*KF)
    return pref*np.trapezoid(np.trapezoid(val*spatial,ws,axis=1),es)

def clean_G11_retarded(xi,omega,eta=1e-6):
    z=np.asarray(omega,dtype=complex)+1j*eta;x=np.asarray(xi,dtype=complex)
    return (z+x)/(z*z-DELTA*DELTA-x*x)
def spectral_function(Gret):return -np.imag(Gret)/np.pi
def clean_occupied_weight(xi):
    x=np.asarray(xi,dtype=float);return .5*(1-x/np.hypot(x,DELTA))
def spectral_weight_check(omega,A):return float(np.trapezoid(A,omega))
def nm_infinite_eq_a1_multiplier(r,tau):
    if tau<=0:raise ValueError('tau must be positive')
    return float(np.exp(-r/(2*tau*VF)))
def nm_finite_eq_a4(epsilon,omega,tau,omega_D=OMEGA_D):
    e,w=np.broadcast_arrays(np.asarray(epsilon,float),np.asarray(omega,float));q=w*w-DELTA*DELTA
    out=np.full(e.shape,np.nan,dtype=float);valid=(q>0)&(omega_D<np.sqrt(np.maximum(q,0)))
    np.divide(w*omega_D*(q+e*e),tau*np.pi*q*(q-e*e)**2,out=out,where=valid)
    return out
def nm_finite_eq_a5(epsilon,omega,tau,omega_D=OMEGA_D):
    e,w=np.broadcast_arrays(np.asarray(epsilon,float),np.asarray(omega,float));q=w*w-DELTA*DELTA;sq=np.sqrt(np.maximum(q,0))
    out=np.full(e.shape,np.nan+0j);valid=q>0
    num=w*(-1j*np.pi*omega_D+2*sq)*(q+e*e);den=2*np.pi*omega_D*sq*(q-e*e)**2*tau
    np.divide(num,den,out=out,where=valid);return out
def convergence_clean(r,cutoffs=(12.,20.,40.,80.)):
    out=[]
    for km in cutoffs:
        num=quad(lambda k:k*k*_vk2(k)*np.sinc(k*r/np.pi),0,km,epsabs=2e-10,epsrel=2e-8,limit=1200)[0]
        den=quad(lambda k:k*k*_vk2(k),0,km,epsabs=1e-11,epsrel=2e-10,limit=1000)[0]
        out.append((float(km),float(num/den)))
    return out
def smallness_ratio(j,nu,p):return float(np.max(np.abs(gamma_vec(j,nu,p))))

@dataclass
class EqualTimeSpectrum:
    g:float;Lambda:float;concurrence:float;F0:float;Fr:float;min_A:float;min_occupation:float
    max_root_residual:float;eta:float;omega_min:float;kmax:float;n_omega:int;n_k:int

def _full_spectral_components(j,nu,p,omega_min,n_omega,kmax,n_k,eta,alpha_steps):
    if kmax<=0 or n_k<2 or n_omega<2 or eta<=0:raise ValueError('require kmax>0, grids>=2, eta>0')
    om=np.linspace(omega_min,0.,n_omega);track=solve_shiba_track(om,j,nu,p,eta=eta,alpha_steps=alpha_steps)
    if not np.all(track.success):raise RuntimeError(f'rejected {np.count_nonzero(~track.success)} of {n_omega} Shiba roots')
    k=np.linspace(0,kmax,n_k);xi=k*k/(2*MASS)-EF;spec=np.empty((n_k,n_omega),float)
    for q,(w,u) in enumerate(zip(om,track.U)):spec[:,q]=spectral_function(full_G11(xi,w+1j*eta,j,nu,p,u))
    occ=np.trapezoid(spec,om,axis=1)
    return k,occ,float(np.min(spec)),float(np.min(occ)),float(np.max(track.residual))

def _equal_result(r,k,occ,minA,minocc,maxres,eta,omega_min,kmax,n_omega,n_k):
    F0=float(np.trapezoid(k*k*occ,k));Fr=float(np.trapezoid(k*k*np.sinc(k*r/np.pi)*occ,k))
    if F0==0:raise ZeroDivisionError('full local occupied spectral weight is zero')
    g=Fr/F0;lam=werner_parameter(g)
    return EqualTimeSpectrum(g,lam,concurrence_from_lambda(lam),F0,Fr,minA,minocc,maxres,eta,omega_min,kmax,n_omega,n_k)

def equal_time_full_spectrum(r,j,nu,p,omega_min=-10.,n_omega=1301,kmax=8.,n_k=501,eta=1e-5,alpha_steps=1536):
    """Method B: occupied full spectrum; finite-domain controls are explicit.

    F(r) proportional to int dk k² sinc(kr) int_{omega_min}^0 A11 dw; common
    factors cancel in g. Clean contribution is already in G and not double-counted.
    Rejected roots raise; negative A is never clipped.
    """
    if r<0:raise ValueError('r must be nonnegative')
    k,occ,amin,omin,res=_full_spectral_components(j,nu,p,omega_min,n_omega,kmax,n_k,eta,alpha_steps)
    return _equal_result(r,k,occ,amin,omin,res,eta,omega_min,kmax,n_omega,n_k)
def equal_time_full_spectrum_many_r(r_values,j,nu,p,omega_min=-10.,n_omega=1301,kmax=8.,n_k=501,eta=1e-5,alpha_steps=1536):
    """Reuse one Method-B spectrum for several distances."""
    rs=np.asarray(r_values,float)
    if np.any(rs<0):raise ValueError('r must be nonnegative')
    k,occ,amin,omin,res=_full_spectral_components(j,nu,p,omega_min,n_omega,kmax,n_k,eta,alpha_steps)
    return [_equal_result(r,k,occ,amin,omin,res,eta,omega_min,kmax,n_omega,n_k) for r in rs]

if __name__=='__main__':
    print_setup()
    for r in [0,.5,1,2,5]:print(f'r={r:g}, g={g_clean(r):.8g}, C={concurrence_clean(r):.8g}')
