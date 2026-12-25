"""Task 3: moving contact 0.65/0.05, closed ends, 384 layers of 500 m, 25 s. argv: list of scheme:dt[:g[:v]]; prints the peak and saves the end and peak fields."""
from two import *
from concurrent.futures import ProcessPoolExecutor
def job(a):
    p=a.split(':'); sch,dt=p[0],float(p[1]); g=float(p[2]) if len(p)>2 else 0.; v=float(p[3]) if len(p)>3 else -40.; key=0 if sch in('off','expl') else 1
    s=Mesh2(float(os.environ.get("YL",".65")),g=g,dt=dt,key=key,filt=False,nc=1,v=v,n=384,cfl=.3,scheme=0 if sch=='expl' else 1); u=s.u0.copy(); t0=s.totals(u); pk=0; rej=0; ns=round(25/dt); h=[]
    for k in range(ns):
        u=s.step(u,'CODE' if sch in('off','on','expl') else sch); T=s.prim(u)[3][0]-348.
        if sch in('off','on','expl'): rej+=s.redo
        if not np.isfinite(T).all(): return f'\nRES {os.environ.get("YL",".65")} {a}: not finite at step {k+1}'
        h.append(abs(T[176:208]).max())
    np.savez('st_%s.npz'%a.replace(':','_'),u=u,T=T,h=h); return f'\nRES {os.environ.get("YL",".65")} {a}: steps {ns} peak {max(h):.4f} K, end {h[-1]:.4f} K, whole-column peak {abs(T).max():.2f}, rejected {rej}, drift {(abs(s.totals(u)-t0)/t0).max():.0e} {s.stat}'
if __name__=='__main__':
    with ProcessPoolExecutor(5) as ex:
        for r in ex.map(job,sys.argv[1:]): print(r,flush=True)
