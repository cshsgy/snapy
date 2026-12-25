"""Rule table. argv: contrast. One line per case and scheme."""
from netflux import *
SCH=(('off','CODE',0),('on','CODE',1),('E','E',1),('P','P',1),('B0p','EP',1),('BVf','EV',1),('BVp','EPV',1),('Bf','Nf',1),('Bp','N',1),('Bo','No',1))
def job(q):
    yl,g,dt,(lab,mode,key)=q; g0=g; s=Lin(yl,dt,mode,key,g,cls=NCol); G=[]; tr=0.
    for l,d in s.starts():
        r=s.iterate(d); G.append((r[0],l,r[2])); c=np.cumprod(r[1][:50]); tr=max(tr,c.max() if len(c) else 0)
    ok=[x for x in G if np.isfinite(x[0])]; bad=[x[1] for x in G if not np.isfinite(x[0])]; b=max(ok,key=lambda x:x[0])
    # second round: eigenvectors of visited branches as starts (random starts can miss a growing mode with a narrow cone)
    ge=0.; X=[b[2]]+[s.iterate(s.starts()[i][1],n,n,early=False)[2] for i,n in ((0,3),(7,30))]
    if lab!='off' and b[0]<=1.02:
        for x in X:
            w,U=np.linalg.eig(s.jac(x))
            for i in np.argsort(-abs(w))[:3]:
                if abs(w[i])<1.0005: continue
                for part in ((U[:,i].real,) if abs(w[i].imag)<1e-9 else (U[:,i].real,U[:,i].imag)):
                    q=np.zeros_like(s.U); q[VAR]=part.reshape(5,48)*s.sc
                    if s.norm(q*1e-6/abs(part).max())==0: continue
                    q*=1e-3/abs(part).max(); q*=1e-3/s.norm(q)
                    if abs(q[S3]/s.rho).max()>.01: continue
                    for sg in (1,-1):
                        r=s.iterate(sg*q,140,60); c_=np.cumprod(r[1][:50]); tr=max(tr,c_.max() if len(c_) else 0)
                        if np.isfinite(r[0]) and r[0]>ge: ge=r[0]
                        if np.isfinite(r[0]) and r[0]>b[0]: b=(r[0],'eig',r[2])
    gm=np.median([x[0] for x in ok])
    J=s.jac(b[2]); ev=np.linalg.eigvals(J); P=np.eye(len(J)); sv=0.
    for n in range(50):
        P=J@P
        if n in (0,1,2,4,9,19,49): sv=max(sv,np.linalg.norm(P,2))
        if not np.isfinite(P).all() or sv>1e12: break
    c=s.c; pk=[]; br=0; K=0.      # nonlinear: 40 steps, 12 patterns
    for i in range(12):
        u=c.u0.copy(); u[1]+=5e-5*np.random.default_rng(100+i).standard_normal(48)*u[S3].sum(0); t0=c.totals(u); m=0.
        for k in range(40):
            try: u=c.step(u,dt,mode); T=c.prim(u)[3]
            except Exception: br+=1; break
            if (mode=='CODE' and c.redo) or not np.isfinite(T).all() or T.min()<100 or T.max()>1000 or (u[S3]<-1e-12*u[S3].sum(0)).any(): br+=1; break
            m=max(m,abs(T-c.T0).max()); K=max(K,abs((c.totals(u)-t0)/t0).max())
        pk.append(m)
    g=b[0]; v='UNSTABLE' if g>1.02 else 'STABLE' if g<=1.001 and tr<=10 and br==0 and max(pk)<=.1 and not bad else 'MARGINAL'
    return f'\nRES,{yl},{g0:g},{dt:g},{lab},{g:.4f},{gm:.4f},{abs(ev).max():.4f},{tr:.3g},{sv:.3g},{max(pk):.2e},{br},{K:.1e},{len(bad)},{ge:.4f},{b[1]},{v}'
if __name__=='__main__':
    J=[(float(sys.argv[1]),g,dt,k) for dt in map(float,sys.argv[2].split(",")) for g in (-10.,0.) for k in SCH if len(sys.argv)<4 or k[0] in sys.argv[3].split(",")]
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(job,J): print(r,flush=True)
