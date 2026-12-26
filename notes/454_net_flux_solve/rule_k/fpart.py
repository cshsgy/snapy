"""filt.py split by start: same Mesh2, same starts, same growth calls; one unit = one start (or one nonlinear seed). argv: nproc out g dts contrasts filt eps"""
from two import *
import json,sys,itertools
from concurrent.futures import ProcessPoolExecutor
CT=int(os.environ.get('CT','0'))     # 1: closure on, gate 0 (NEW with the filter; the recorded filter runs have no closure)
def closure(c):
    for d in ('vertical','horizontal'): c['dynamics']['reconstruct'][d].update({'consistent-temperature':True,'consistent-temperature-umin':0.})
def job(q):
    yl,g,dt,filt,eps,i=q; s=Mesh2(yl,yu=float(os.environ.get('YU','.05')),g=g,dt=dt,filt=filt,nc=8 if filt else 1,key=1,edit=closure if CT else None); s.dg={}; o=dict(yl=yl,g=g,dt=dt,filt=filt,eps=eps,i=i,rule=RULE,lim=LIM)
    if i<12:
        l,d=s.starts(eps)[i]; r=s.growth(d,'A','net',eps=eps); G=r[0]; tr=np.cumprod(r[1][:50]).max()
        if 1.001<G<=1.02: G=s.growth(r[2],'A','net',n=500,last=250,eps=eps)[0]; l+='+'
        o.update(start=l,G=float(G),tr=float(tr))
    else:
        g_=np.random.default_rng(900+i-12); u=s.u0.copy(); u[1:3]+=5e-5*g_.standard_normal((2,s.nc,N))*s.b0[1]; t0=s.totals(u); pk=dr=0; br=0
        for k in range(40):
            u=s.step(u,'A','net'); T=s.prim(u)[3]
            if not np.isfinite(T).all() or T.min()<100 or T.max()>1000 or (u[S3]<-1e-12*u[S3].sum(0)).any(): br=1; break
            pk=max(pk,abs(T-348).max()); dr=max(dr,(abs(s.totals(u)-t0)/abs(t0)).max())
        o.update(start='n',peak=float(pk),drift=float(dr),broken=br)
    o.update(stat=s.stat,dg=s.dg); return json.dumps(o)
if __name__=='__main__':
    f=lambda x:[float(z) for z in x.split(',')]; fi=bool(int(sys.argv[6])); e=float(sys.argv[7]); n=16 if e==1e-3 else 12
    J=[(yl,g,dt,fi,e,i) for g in f(sys.argv[3]) for dt in f(sys.argv[4]) for yl in f(sys.argv[5]) for i in range(n)]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex, open(sys.argv[2],'w') as o:
        for r in ex.map(job,J): o.write(r+'\n'); o.flush()
