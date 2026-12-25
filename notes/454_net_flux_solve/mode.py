from netflux import *
for m in ('EP','CODE'):
    s=Lin(.9,110.,m,1,-10.,cls=NCol); b=max((s.iterate(d) for l,d in s.starts(6)),key=lambda x:x[0] if np.isfinite(x[0]) else 0); d=b[2]; a=s.c.prim(s.U+d); T,v,p=a[3]-s.b[3],a[2]-s.b[2],a[4]-s.b[4]; rh=a[1]-s.b[1]
    x=s.phi(s.U+d)-s.PU; a2=s.c.prim(s.U+x); f=np.round
    print(f'\nRES mode {m} G {b[0]:.4f}: cells 20..27 (contact between 23 and 24); T(mK)',f(T[20:28]*1e3,3),'v(mm/s)',f(v[20:28]*1e3,4),'p(Pa)',f(p[20:28],4),'drho/rho(1e-6)',f((rh/s.b[1])[20:28]*1e6,3))
    print('RES   next step T(mK)',f((a2[3]-s.b[3])[20:28]*1e3,3),'v',f((a2[2]-s.b[2])[20:28]*1e3,4),'share of |T| within 2 cells %.2f'%(abs(T[22:26]).sum()/abs(T).sum()),'factor',s.norm(x)/s.norm(d))
    w=np.linalg.eigvals(s.jac(d)); w=w[np.argsort(-abs(w))][:4]; print('RES   leading eigenvalues',f(w,3))
    # the same direction with the entry V changed, and the reversed state
    y=s.phi(s.U-d)-s.PU; print('RES   reversed state factor %.3f'%(s.norm(y)/s.norm(d)))
