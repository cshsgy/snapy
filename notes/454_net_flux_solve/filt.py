"""Task 1: G over starts, transient growth and 40 nonlinear steps. argv: contrasts g dts scheme:second[,..] filt eps nproc"""
from two import *
from concurrent.futures import ProcessPoolExecutor
def job(q):
    yl,g,dt,(sch,sec),filt,eps=q; s=Mesh2(yl,g=g,dt=dt,filt=filt,nc=8 if filt else 1,key=0 if sch=='off' else 1); m='CODE' if sch in('off','on') else sch; G=[]; tr=0
    for l,d in s.starts(eps):
        r=s.growth(d,m,sec,eps=eps); G.append((r[0],l)); c=np.cumprod(r[1][:50]); tr=max(tr,c.max())
        if 1.001<r[0]<=1.02: G[-1]=(s.growth(r[2],m,sec,n=500,last=250,eps=eps)[0],l+'+')      # slow approach to a frozen offset: iterate longer
        if sch=='off' and len(G)>1: break
    pk=0; br=0; dr=0; sp=0
    if eps==1e-3:
        for sd in range(4):
            g_=np.random.default_rng(900+sd); u=s.u0.copy(); u[1:3]+=5e-5*g_.standard_normal((2,s.nc,N))*s.b0[1]; t0=s.totals(u)
            for k in range(40):
                u=s.step(u,m,sec); T=s.prim(u)[3]
                if (m=='CODE' and s.redo) or not np.isfinite(T).all() or T.min()<100 or T.max()>1000 or (u[S3]<-1e-12*u[S3].sum(0)).any(): br+=1; break
                pk=max(pk,abs(T-348).max()); dr=max(dr,(abs(s.totals(u)-t0)/abs(t0)).max())
    g0=max(G); v='UNSTABLE' if g0[0]>1.02 else 'STABLE' if g0[0]<=1.001 and tr<=10 and br==0 and pk<=.1 else 'MARGINAL'
    x=[a for a,b in G]; return f'\nRES,{yl},{g:g},{dt:g},{sch}/{sec},filter {int(filt)},eps {eps:g},G {g0[0]:.4f} ({g0[1]}),median {np.median(x):.4f},min {min(x):.4f},transient {tr:.3g},peak {pk:.2e},broken {br},drift {dr:.0e},{s.stat.get("it")}/{s.stat.get("cycle",0)},{v}'
if __name__=='__main__':
    f=lambda i:[float(x) for x in sys.argv[i].split(',')]
    J=[(yl,g,dt,tuple(k.split(':')),bool(int(sys.argv[5])),float(sys.argv[6])) for g in f(2) for dt in f(3) for yl in f(1) for k in sys.argv[4].split(',')]
    with ProcessPoolExecutor(int(sys.argv[7])) as ex:
        for r in ex.map(job,J): print(r,flush=True)
