"""Linearised coupled step about a column at rest. H(d)=[Phi(U+eps d)-Phi(U)]/eps; branch Jacobian by centred differences at U+eps d."""
from hyb2 import *
from concurrent.futures import ProcessPoolExecutor
VAR=[0,1,4,5,6]     # dry, momentum, energy, He, H2O
class Lin:
    def __init__(s,yl,dt,mode,key=1,g=-10.,N=48,L=None,cls=Col,**kw):
        s.c=cls(N,yl=yl,key=key,g=g,L=L,**kw); s.dt,s.mode,s.N=dt,mode,N; s.U=s.c.u0; s.b=s.c.prim(s.U); s.PU=s.phi(s.U)
        s.fail=None; s.rho=s.b[1]; s.base_dT=float(abs(s.c.prim(s.PU)[3]-s.b[3]).max())
    def phi(s,u): return s.c.step(u,s.dt,s.mode,{})
    def norm(s,d):       # of a small state change d (true size, not scaled)
        a=s.c.prim(s.U+d); return max(abs(a[3]-s.b[3]).max(),348*abs(a[4]/s.b[4]-1).max(),.348*abs(a[2]-s.b[2]).max())
    def state(s,T=0.,p=0.,v=0.,y=0.):  # change of primitives (arrays) -> dU
        r,rho,v0,T0,p0=s.b; yy=s.c.yy.copy(); yy[2]+=y; f=(1-yy[2])/(1-s.c.yy[2]); yy[:2]*=f
        TT,pp=T0+T,p0*(1+p/348); ro=pp/((R@yy)*TT); q=ro*yy; vv=v0+v/.348; u=np.zeros_like(s.U); u[S3]=q; u[1]=ro*vv; u[4]=(CV@q)*TT+.5*ro*vv**2; return u-s.U
    def starts(s,n=12,eps=1e-3):
        o=[]; k=s.N//2
        for i in range(n): o.append(('rand%d'%i,s.state(v=1e-3*np.random.default_rng(100+i).standard_normal(s.N))))
        e=np.zeros(s.N); e[k]=1e-3; f=np.zeros(s.N); f[k-1]=1e-3
        for sg in (1,-1): o+=[('T%+d'%sg,s.state(T=sg*e)),('y%+d'%sg,s.state(y=sg*f/350)),('p%+d'%sg,s.state(p=sg*e)),('v%+d'%sg,s.state(v=sg*(e+f)))]
        return [(l,d*eps/(s.norm(d) if l[0]!='y' else 1e-3*348/350)) for l,d in o]
    def iterate(s,d,n=300,last=200,eps=1e-3,keep=False,early=True):
        q=s.norm(d); d=d*eps/q if q>1e-9 else d; h=[]; D=[]
        for k in range(n):
            if keep: D.append(d)
            try: x=s.phi(s.U+d)-s.PU; e=s.norm(x)
            except Exception as ex: s.fail=f'{type(ex).__name__} at iteration {k}, last factor {h[-1] if h else 0:.3g}'; return np.nan,np.array(h),d,D
            if not np.isfinite(e): return np.inf,np.array(h),d,D
            h.append(e/eps); s.amp=float(np.prod(h[-3:]))
            if e<1e-8*eps: return 0.,np.array(h),x,D      # decayed to round-off
            d=x*eps/e
            if early and k>=120 and max(h[-80:])-min(h[-80:])<1e-7*h[-1]: return float(np.mean(h[-80:])),np.array(h),d,D      # converged: the factor no longer changes
            if abs(d[S3]/s.rho).max()>.02: return float(np.exp(np.log(h[-min(len(h),10):]).mean())),np.array(h),d,D   # T,p,v decay; only a frozen composition offset is left
        h=np.array(h); return float(np.exp(np.log(h[-last:]).mean())),h,d,D
    def jac(s,d,rel=1e-3):     # columns scaled so that every unknown has size ~1 K in the norm
        n=s.N; J=np.zeros((5*n,5*n)); r,rho,v,T,p=s.b; E=(CV@r)*T
        sc=np.stack((rho/348,rho/.348,E/348,rho/348,rho/348)); s.sc=sc; h=rel*s.norm(d)
        for a in range(5):
            for i in range(n):
                q=np.zeros_like(s.U); q[VAR[a],i]=h*sc[a,i]
                J[:,a*n+i]=((s.phi(s.U+d+q)-s.phi(s.U+d-q))[VAR]/(2*h)/sc).reshape(-1)
        return J
def rho_(J): w=np.linalg.eigvals(J); i=np.argmax(abs(w)); return w[i],w[np.argsort(-abs(w))]
def fmt(z): return f'{abs(z):.4f}@{np.degrees(np.angle(z)):.0f}'
