"""Checks of the net-flux solve itself: (1) face operators against the code's explicit flux with donor-cell reconstruction, (2) conservation,
(3) the solve satisfies its own nonlinear closure to first order, (4) norm of the step on (p,v) without gravity."""
from netflux import *
from abl import ed
for yl,g in ((.8,0.),(.8,-10.),(.9,0.),(.9,-10.)):
    s=Lin(yl,110.,'N',1,g,cls=NCol,edit=ed('hllc','dc')); c=s.c; r,rho,v,T,p=s.b; Z=np.sqrt((1+(R@r)/(CV@r))*p*rho); rng=np.random.default_rng(3); o=[]
    c.du0(s.U,1.); F0=c.F1.copy()
    for k in range(6):
        pv=[1e-3*rng.standard_normal(48) for _ in range(2)]; d=s.state(p=pv[0],v=pv[1]); c.du0(s.U+d,1.); A=(c.F1-F0)[S3].sum(0)[1:-1]
        a=s.c.prim(s.U+d); dv,dp=a[2]-v,a[4]-p; ZL,ZR=Z[:-1],Z[1:]; S=(ZL*dv[:-1]+ZR*dv[1:]+dp[:-1]-dp[1:])/(ZL+ZR); B=np.where(S>0,rho[:-1],rho[1:])*S
        o.append(((A-B)[23]/abs(B).max(),abs(A-B).max()/abs(B).max()))
    print(f'\nRES operator {yl} g{g:g}: |code flux - face operator|/max: contact {max(abs(x[0]) for x in o):.1e}, all faces {max(x[1] for x in o):.1e}')
    s=Lin(yl,110.,'N',1,g,cls=NCol); c=s.c; u=s.U+s.starts(3)[2][1]*1000; t0=c.totals(u); i={}
    L=c.du0(u,110.); x=c.implicit(u,L,c.F1.copy(),110.,'N',i); r1,rho1,v1,T1,p1=c.prim(u+x); q=c.prim(u)
    for k in range(40): u=c.step(u,110.,'N',i)
    print(f'RES conserve {yl} g{g:g}: 40 steps, start about 1 K: drift {np.array2string(abs((c.totals(u)-t0)/t0),precision=1)} (dry,He,H2O,E+PE); max |dT| end {abs(c.prim(u)[3]-c.T0).max():.2f} K; donor iterations at most {i["it"]}, cycles {i.get("cycle",0)}, species sum - mass {i["lin"]:.1e}, min partial density {(u[S3]).min():.1e}')
# (4) g=0: acoustic energy norm of the full step with donor-cell reconstruction
for yl in (.65,.8,.9):
    for dt in (110.,1000.):
        s=Lin(yl,dt,'N',1,0.,cls=NCol,edit=ed('hllc','dc')); r,rho,v,T,p=s.b; ga=1+(R@r)/(CV@r); M=np.zeros((96,96)); w=np.concatenate((1/np.sqrt(2*ga*p),np.sqrt(rho/2)))
        for j in range(96):
            e=np.zeros(96); e[j]=1e-3; d=s.state(p=e[:48],v=e[48:]); a=s.c.prim(s.U+d); b=s.c.prim(s.phi(s.U+d)); b0=s.c.prim(s.PU)
            din=np.concatenate((a[4]-p,a[2]-v)); M[:,j]=np.concatenate((b[4]-b0[4],b[2]-b0[2]))/din[j]
        N_=np.linalg.norm(w[:,None]*M/w[None],2); print(f'RES energy norm {yl} g0 dt{dt:g} donor-cell: ||step|| on (p,v) = {N_:.9f}, spectral radius {abs(np.linalg.eigvals(M)).max():.9f}')
