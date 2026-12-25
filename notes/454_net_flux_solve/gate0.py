"""Task 1 of RULE4.md. argv: nproc file-of-jobs; job = dr:scheme:ct:gate:ylow:wind:dt:seed | mv:scheme:ct:gate:g | un:gate:g   (scheme on|off|expl|A|B1c; explicit moving contact at 0.3125 s)"""
from clos import *
import json
from concurrent.futures import ProcessPoolExecutor
def mk(yl,yu,g,dt,ct,um,wd,sch): return Mesh3(yl,yu,g=g,dt=dt,ct=ct,umin=um,wind=-wd,n=384,scheme=0 if sch=='expl' else 1,key=0 if sch in('off','expl') else 1)
def job(a):
    p=a.split(':'); k=p[0]
    if k=='un':
        o=[]
        for ct in(0,1):
            s=mk(.3,.3,float(p[2]),.3125,ct,float(p[1]),.1,'expl'); u=s.start(21)
            for q in range(20): u=s.step(u,'CODE')
            o.append(u)
        return json.dumps(dict(job=a,bitwise=bool(np.array_equal(*o)),acted=int(s.cnt[1])))
    sch,ct,um=p[1],int(p[2]),float(p[3]); m='CODE' if sch in('on','off','expl') else sch
    if k=='dr': yl,wd,dt=map(float,p[4:7]); s=mk(yl,.05,-10.,dt,ct,um,wd,sch); u=s.start(int(p[7])); ns=round(2200/dt)
    else: dt=.3125; s=mk(.65,.05,float(p[4]),dt,ct,um,40.,sch); u=s.u0.copy(); ns=80
    t0=s.totals(u); h=[]; ac=[]; wn=[]; vd=[]; rej=0; st='ok'; w=slice(176,208)
    for q in range(ns):
        s.cnt.zero_()
        try: u=s.step(u,m)
        except Exception as e: st='stopped at step %d'%(q+1); break
        z=s.prim(u); T=z[3][0]-348.; v=z[2][0,0]; rej+=int(getattr(s,'redo',0)) if m=='CODE' else 0
        if not np.isfinite(T).all() or (z[0].sum(0)<=0).any() or (z[3]<=0).any(): st='not finite at step %d'%(q+1); break
        if rej: st='rejected at step %d'%(q+1); break
        h.append(abs(T[w]).max()); ac.append(int(s.cnt[1 if ct else 2])); wn.append(v[188:196].mean()); vd.append(abs(v-(-40. if k=='mv' else 0.)).max())
    return json.dumps(dict(job=a,status=st,steps=len(h),of=ns,peak=max(h,default=9e9),end=h[-1] if h else 9e9,wmax_end=vd[-1] if vd else 0,near_end=wn[-1] if wn else 0,act_min=min(ac,default=0),act_max=max(ac,default=0),act_steps=sum(x>0 for x in ac),cons=float((abs(s.totals(u)-t0)/abs(t0)).max())))
if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for r in ex.map(job,open(sys.argv[2]).read().split()): print(r,flush=True)
