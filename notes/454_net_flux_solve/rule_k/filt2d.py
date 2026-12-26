"""8 columns with the horizontal filter and the second solve, 0.80 over dry gas, closure on: uniform noise of +-amp m/s in x1 and x2 at rest, 40 steps. argv: nproc out dt:seed:amp ..."""
from two import *
import json
from concurrent.futures import ProcessPoolExecutor
from fpart import closure
def job(q):
    dt,sd,am=q.split(':'); s=Mesh2(.8,yu=0.,g=-10.,dt=float(dt),filt=True,nc=8,key=1,edit=closure); s.dg={}; g=np.random.default_rng(int(sd)); u=s.u0.copy(); r,rho,v,T,p=s.prim(u); v=v.copy(); v[:2]+=float(am)*(2*g.random((2,s.nc,N))-1); u=s.cons(np.concatenate((rho[None],v,p[None],r[1:]/rho)))
    t0=s.totals(u); m=dict(ms=1.,sh=0,ss=0,pk=0.); rec=s.stage
    def st(b,h,a,c): X=rec(b,h,a,c); x=(b+X)[S3]; y=x/x.sum(0); m['ms']=min(m['ms'],float(y.min())); m['sh']+=int((y<-1e-14).sum()); return X
    s.stage=st; k=0; err=''
    try:
        for k in range(40):
            u=s.step(u,'A','net'); T=s.prim(u)[3]-348.
            if not np.isfinite(T).all(): err='not finite'; break
            y=u[S3]/u[S3].sum(0); m['ss']+=int((y<-1e-14).sum()); m['pk']=max(m['pk'],float(abs(T).max()))
    except Exception as e: err=str(e)[:80]
    c=abs(s.totals(u)-t0)/abs(t0); return json.dumps(dict(job=q,rule=RULE,lim=LIM,steps=k+1,err=err,end=float(abs(T).max()),cons=c.tolist(),dg=s.dg,stat=s.stat,**m))
if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[1])) as ex, open(sys.argv[2],'w') as f:
        for r in ex.map(job,sys.argv[3:]): f.write(r+'\n'); f.flush()
