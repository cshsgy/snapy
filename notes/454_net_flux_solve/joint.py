"""Joint design. argv: nproc, then rest:scheme:ct:umin:contrast:dt:seed | mov:scheme:ct:umin:g:dt[:contrast]"""
from clos import *
from concurrent.futures import ProcessPoolExecutor
def job(a):
    p=a.split(':'); k,sch,ct,um=p[0],p[1],int(p[2]),float(p[3]); m='CODE' if sch in('on','off','expl') else sch
    if k=='rest':
        yl,dt,sd=map(float,p[4:7]); s=Mesh3(yl,dt=dt,ct=ct,umin=um,n=48,sihe=False); s.cnt.zero_(); G,h,d=s.growth(s.noise(300+int(sd),1.,comps=1)*0+(s.start(int(sd))-s.u0),m,'net',n=300,last=200,eps=s.norm(s.start(int(sd))))
        c=int(s.cnt[1 if ct else 2])/(3*(len(h)+1)); u=s.start(int(sd)); pk=0
        for q in range(40): u=s.step(u,m); pk=max(pk,abs(s.prim(u)[3]-348).max())
        return f'\nRES {a}: G {G:.5f}, largest factor product {np.cumprod(h).max():.2f}, faces acting per stage {c:.1f}, 40 steps from 5e-5 m/s noise {pk:.2e} K'
    g,dt=map(float,p[4:6]); yl=float(p[6]) if len(p)>6 else .65; s=Mesh3(yl,g=g,dt=dt,ct=ct,umin=um,wind=-40.,scheme=0 if sch=='expl' else 1,key=0 if sch in('off','expl') else 1); u=s.u0.copy(); t0=s.totals(u); h=[]; c=[]
    for q in range(round(25/dt)):
        s.cnt.zero_(); u=s.step(u,m); T=s.prim(u)[3][0]-348.
        if not np.isfinite(T).all(): return f'\nRES {a}: not finite at step {q+1}'
        h.append(abs(T[176:208]).max()); c.append(int(s.cnt[1 if ct else 2]))
    return f'\nRES {a}: peak {max(h):.4g} end {h[-1]:.4g} K, faces acting/step {min(c)}-{max(c)}, conservation {(abs(s.totals(u)-t0)/abs(t0)).max():.0e}'
if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for r in ex.map(job,sys.argv[2:]): print(r,flush=True)
