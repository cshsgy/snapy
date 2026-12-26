"""Recorded closure cases (joint.py, gate0.py) with per-stage records, and the new strong-noise case. argv: nproc out jobs-file.
mov:gate:g | rest:yl:dt:seed | dr:yl:wind:dt:seed | nz:yl:yu:amp:dt:seed (NEW: uniform noise of +-amp m/s at rest, 384 layers, 2200 s) ; OUT=<directory> also saves the final states; suffix @expl = explicit scheme, 0.3125 s"""
from clos import *
import json,time
from concurrent.futures import ProcessPoolExecutor
def job(a):
    t1=time.time(); p,ex=(a.split('@')+[''])[:2]; p=p.split(':'); k=p[0]; f=[float(x) for x in p[1:]]; m='CODE' if ex else 'A'; kw=dict(scheme=0,key=0) if ex else {}; n=384; vx=0.
    if k=='mov': dt=1.25; s=Mesh3(.65,g=f[1],dt=.3125 if ex else dt,ct=1,umin=f[0],wind=-40.,**kw); u=s.u0.copy(); ns=20; vx=-40.
    if k=='rest': n=48; dt=f[1]; s=Mesh3(f[0],dt=dt,ct=1,umin=0.,n=48,sihe=False); u=s.start(int(f[2])); ns=40
    if k=='dr': dt=f[2]; s=Mesh3(f[0],.05,g=-10.,dt=.3125 if ex else dt,ct=1,umin=0.,wind=-f[1],n=384,**kw); u=s.start(int(f[3])); ns=round(2200/dt)
    if k=='nz': dt=f[3]; s=Mesh3(f[0],f[1],g=-10.,dt=.3125 if ex else dt,ct=1,umin=0.,wind=0.,n=384,**kw); u=s.start(int(f[4]),amp=f[2]); ns=round(2200/dt)
    if k in('em','ep'):      # nearly empty layer that loses gas through both faces: em:V:dt
        dt=f[1]; s=Mesh3(.8,.05,g=-10.,dt=.3125 if ex else dt,ct=1,umin=0.,wind=0.,n=384,**kw); j=n//2+8; ns=round(2200/dt); r_,rho,v3,T0,p0=s.prim(s.u0)
        y=r_/rho; y=y.copy(); y[:2,0,j]*=(1-1e-8)/(1-y[2,0,j]); y[2,0,j]=1e-8; v3=v3.copy(); p0=p0.copy()
        if k=='em': v3[0,0]=f[0]*np.tanh((np.arange(n)-j)/2.)
        else: p0[0,j]*=1+f[0]
        u=s.cons(np.concatenate(((p0/(np.tensordot(R,y,1)*T0))[None],v3,p0[None],y[1:])))
    sub=round(dt/.3125) if ex else 1; s.dg={}; t0=s.totals(u); Y0=s.u0[S3]/s.u0[S3].sum(0); lo=Y0.min((1,2)); hi=Y0.max((1,2)); w=slice(n//2-16,n//2+16)
    r=dict(peak=0.,peak_all=0.,Tmin=0.,Tmax=0.,y_over=0.,y_under=0.,short_stage=0,short_step=0,min_y=1.,min_step_loss=1.,ysum=0.); st='ok'; hist=[]
    rec=s.stage
    def look(b,stage):
        x=b[S3]; y=x/x.sum(0); r['min_y']=min(r['min_y'],float(y.min())); r['short_stage' if stage else 'short_step']+=int((y<-1e-14).sum())
        r['y_over']=max(r['y_over'],float((y-hi[:,None,None]).max())); r['y_under']=max(r['y_under'],float((lo[:,None,None]-y).max()))
    def stage(v,h,sch,sec):       # the solve's own increment, before the Runge-Kutta average
        X=rec(v,h,sch,sec); look(v+X,1); r['min_step_loss']=min(r['min_step_loss'],float(np.where(v[S3]>1e-3*v[S3].sum(0),(v+X)[S3]/np.where(v[S3]>0,v[S3],1),1.).min())); r['ysum']=max(r['ysum'],float(abs(s.rec[4].sum(0)-s.rec[3]).max()/(abs(s.rec[3]).max()+1e-300))); return X
    s.stage=stage
    for q in range(ns):
        try:
            for _ in range(sub): u=s.step(u,m)
        except Exception as e: st='stopped at %d: %s'%(q+1,str(e)[:60]); break
        T=s.prim(u)[3][0]-348.
        if not np.isfinite(T).all(): st='not finite at %d'%(q+1); break
        look(u,0); h=float(abs(T[w]).max()); hist.append(h); r['peak']=max(r['peak'],h); r['peak_all']=max(r['peak_all'],float(abs(T).max())); r['Tmin']=min(r['Tmin'],float(T.min())); r['Tmax']=max(r['Tmax'],float(T.max()))
    y=(u[S3]/u[S3].sum(0))[:,0]; c=abs(s.totals(u)-t0)/abs(t0); OUT=os.environ.get('OUT')
    if OUT: np.savez(OUT+'/%s_%s.npz'%(RULE+'L'*two.LIM+ex,a.replace(':','_').split('@')[0]),u=u,T=T,hist=hist)
    ref=Y0[2,0]; sh=int(round(vx*ns*dt/DZ)); ye=np.roll(ref,sh); ye=np.where(np.arange(n)<n//2+sh,ref[0],ref[-1]); r.update(lim=two.LIM,job=a,rule=RULE,status=st,end=hist[-1],y_L1_layers=float(abs(y[2]-ye)[w].sum()),y_max=float(abs(y[2]-ye)[w].max()),cons_mass=c[:3].tolist(),cons_energy=float(c[3]),stat=s.stat,dg=s.dg,sec=round(time.time()-t1,1)); return json.dumps(r)
if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[1])) as ex, open(sys.argv[2],'w') as o:
        for r in ex.map(job,open(sys.argv[3]).read().split()): o.write(r+'\n'); o.flush()
