"""Discriminating tests: strong velocity noise at rest (40 steps), and passes per solve. argv: list scheme:contrast:g:dt:noise(m/s):filt"""
from two import *
from concurrent.futures import ProcessPoolExecutor
def job(a):
    sch,yl,g,dt,am,filt=a.split(':'); yl,g,dt,am=map(float,(yl,g,dt,am)); filt=bool(int(filt)); s=Mesh2(yl,g=g,dt=dt,filt=filt,nc=8 if filt else 1); m='CODE' if sch=='on' else sch; H={}
    if sch!='on':
        f0=s.solve
        def f(*q): s.stat['it']=0; r=f0(*q); H[s.stat['it']]=H.get(s.stat['it'],0)+1; return r
        s.solve=f
    pk=[]; end=[]; mn=1; br=0; dr=0
    for sd in range(3):
        u=s.u0.copy(); u[1]+=am*np.random.default_rng(50+sd).standard_normal((s.nc,N))*s.b0[1]; u[4]+=.5*u[1]**2/s.b0[1]; t0=s.totals(u); p=0
        for k in range(40):
            try: u=s.step(u,m); T=s.prim(u)[3]
            except Exception: br+=1; break
            if not np.isfinite(T).all() or T.min()<50 or T.max()>2000: br+=1; break
            p=max(p,abs(T-348).max()); mn=min(mn,(u[S3]/s.b0[1]).min()); dr=max(dr,(abs(s.totals(u)-t0)/abs(t0)).max())
        pk.append(p); end.append(abs(T-348).max())
    return f'\nRES strong {a}: peak {np.round(pk,3)} end {np.round(end,3)} K, min partial density/rho {mn:.1e}, broken {br}, drift {dr:.0e}, passes {dict(sorted(H.items()))} cycles {s.stat.get("cycle",0)}'
if __name__=='__main__':
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(job,sys.argv[1:]): print(r,flush=True)
