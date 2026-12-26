"""Smooth profile carried through a driver-filled column, g = 0. A = part 2's net-flux solve (two.py at a9122e03) with the closure of bede14e9 in the
explicit stage, old rule, with the one-pass limit on the net flux if LIM=1; today = snapy's own column solve. solveA is two.py's scheme 'A' in sparse form (one column); check() compares the two."""
import sys, os, json
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))
import numpy as np, torch, snapy, two, scipy.sparse as sp
from scipy.sparse.linalg import splu
from two import RK,S3,R,CV,HS,MW
HAS454=hasattr(snapy.ImplicitOptions,'cancel_counterflow'); _mk=two.make_mesh
def mk(c):
    if not HAS454: assert not c['integration'].pop(two.KEY,False)
    return _mk(c)
two.make_mesh=mk; NG=3; LEN=96000.
def solveA(s,u,L,F1,h):
    N=u.shape[-1]; dz=two.DZ; g=s.g; u=u[:,0]; L=L[:,0]; F1=F1[:,0]; r,rho,v3,T,p=s.prim(u[:,None]); r,rho,v,T,p=r[:,0],rho[0],v3[0,0],T[0],p[0]
    y=r/rho; k=(R@r)/(CV@r); gam=1+k; a=F1[S3][:,1:-1]; A=a.sum(0); GA=F1[4][1:-1]; Lr=L[S3].sum(0); H=(HS@y)*T+.5*v*v; dg=sp.diags
    EL=sp.eye(N-1,N,0,format='csr'); ER=sp.eye(N-1,N,1,format='csr'); div=((EL-ER).T/dz).tocsr(); avg=.5*(EL+ER).T.tocsr(); W=sp.csr_matrix(s.W) if g else sp.csr_matrix((N,N))
    lo=lambda q:q[...,:-1]; up=lambda q:q[...,1:]; D=lambda q,d:np.where(d,up(q),lo(q)); co=T*(R[:,None]-k*CV[:,None])
    c=np.sqrt(gam*p/rho); Z=rho*c; ZL,ZR=lo(Z),up(Z); ZS=ZL+ZR
    Sv=dg(ZL/ZS)@EL+dg(ZR/ZS)@ER; Sp=dg(1/ZS)@(EL-ER); Pv=dg(ZL*ZR/ZS)@(EL-ER); Pp=dg(ZR/ZS)@EL+dg(ZL/ZS)@ER
    e0=np.zeros(N); wv=e0.copy(); wp=e0.copy(); wv[0]=Z[0]/dz; wp[0]=-1/dz; wv[-1]=Z[-1]/dz; wp[-1]=1/dz
    d0=A<=0; dn=d0; seen=[]; Af=np.where(A==0,1,A); I=sp.eye(N); sc=np.concatenate((rho,rho*c,p)); ir,vr=dg(1/rho),dg(v/rho)
    for it in range(1,30):
        rf=D(rho,dn); same=(dn==d0)&(abs(A)>1e-10*h*ZS); yf=np.where(same,a/Af,D(y,dn)); Hf=np.where(same,GA/Af,D(H,dn)); S0=A/(h*D(rho,d0)); Dc=dg(dn*1.)@ER+dg(1.-dn)@EL
        A1=np.where(dn==d0,A,A*D(rho,dn)/D(rho,d0)); vd=dg(D(v,dn)); Bv=h*dg(rf)@Sv; Bp=h*dg(rf)@Sp; Br=h*dg(S0)@Dc; Mv=h*Pv+vd@Bv+dg(A1)@Dc; Mp=h*Pp+vd@Bp; Mr=vd@Br
        B=(Br-Bv@vr,Bv@ir,Bp); M=(Mr-Mv@vr,Mv@ir,Mp); wall=(dg(-h*wv*v/rho),dg(h*wv/rho),dg(h*wp))
        gF=dg(k)@(-div@dg(Hf)+g*avg)-sum(dg(co[n])@div@dg(yf[n]) for n in range(3))
        b=np.concatenate((Lr+div@(A-A1),L[1],k*(L[4]+div@GA-g*(avg@A)-W@Lr)+sum(co[n]*(L[S3[n]]+div@a[n]) for n in range(3))+gF@A1))
        K=[[I+div@B[0],div@B[1],div@B[2]],[div@M[0]+wall[0]-h*g*I,I+div@M[1]+wall[1],div@M[2]+wall[2]],[-(gF@B[0])-dg(.5*k*v*v)-dg(k)@W,dg(k*v)-gF@B[1],I-gF@B[2]]]
        K=dg(1/sc)@sp.bmat(K)@dg(sc); q=np.arange(3*N).reshape(3,N).T.ravel(); K=K.tocsr()[q][:,q].tocsc(); X=np.empty(3*N); X[q]=splu(K,permc_spec='NATURAL').solve((b/sc)[q]); X=(X*sc).reshape(3,N)
        F=A1+sum(B[j]@X[j] for j in range(3)); new=F<=0
        if (new==dn).all(): break
        if any((new==q_).all() for q_ in seen): s.stat['cycle']=s.stat.get('cycle',0)+1; break
        seen.append(dn); dn=new
    s.stat['it']=max(s.stat.get('it',0),it); Fn=yf*F; G=Hf*F; W1=0.
    if two.LIM:
        dv=lambda q:(div@q.reshape(-1,N-1).T).T.reshape(*q.shape[:-1],N); e=lambda q:q[...,None,:]; q=s.limit(e(u),e(L),e(a),e(Fn),e(F),e(G),e(T),e(v),e(rho),dv); Fn,F,G=q[0][:,0],q[1][0],q[2][0]; W1=0. if np.isscalar(q[3]) else div@q[3][0]
    o=L.copy(); o[S3]=L[S3]-(div@(Fn-a).T).T; dr=o[S3].sum(0); o[1]=X[1]+W1; o[4]=L[4]-div@(G-GA)+g*(avg@(F-A))+W@(dr-Lr); return o[:,None]
class Sm(two.Mesh2):
    """sch A|today|expl; ct,um closure; wd wind (down is negative); prof(z)->(y,T)"""
    def __init__(s,n,sch,ct,um,wd,dt,prof,key=0):
        two.DZ=LEN/n; s.sch=sch; s.prof=prof
        def ed(c):
            for d in ('vertical','horizontal'):
                if ct: c['dynamics']['reconstruct'][d].update({'consistent-temperature':True,'consistent-temperature-umin':um})
            c['boundary-condition']['external'].update({'x1-inner':'custom','x1-outer':'custom'})
        super().__init__(.05,.05,g=0.,dt=dt,key=key,filt=False,nc=1,cfl=.3,v=wd,n=n,scheme=1 if sch=='today' else 0,edit=ed)
        s.dg={}; s.V=wd; s.z=(np.arange(-NG,n+NG)+.5)*two.DZ; s.W0=s.exact(0.); s.u0=s.cons(s.W0[...,NG:-NG]); s.k=0
    def exact(s,t):
        y,T=s.prof(s.z-s.V*t); he=(1-y)*(.15*MW[1]/(.85*MW[0]+.15*MW[1])); Rg=R[0]*(1-he-y)+R[1]*he+R[2]*y; w=np.zeros((7,1,len(y))); w[0]=1e5/(Rg*T); w[1]=s.V; w[4]=1e5; w[5]=he; w[6]=y; return w
    def full(s,u):
        r,rho,v,T,p=s.prim(u); W=np.concatenate((rho[None],v,p[None],r[1:]/rho)); a=[]
        for gh,inn in ((slice(0,NG),slice(0,NG)),(slice(-NG,None),slice(-NG,None))):
            d=W[...,inn]-s.W0[...,NG:-NG][...,inn]; d[1]=-d[1]; a.append(s.W0[...,gh]+d[...,::-1])
        return torch.from_numpy(np.concatenate((a[0],W,a[1]),-1))[:,None]
    def load(s,u): return s.m.initialize([{'hydro_w':s.full(u)}])[0]
    def explicit(s,u):
        st=s.load(u); s.m.set_cycle(1); s.m.forward(st,s.dt,0); b=dict(s.b.named_buffers()); _,k,j,i=s.sl
        return b['hydro.rec_du'][s.sl][:,0].numpy().copy(), b['hydro.rec_f1'][:,k,j,i.start:i.stop+1][:,0].numpy().copy()*s.dt
    def adv(s,u):
        s.k+=1
        if s.sch=='A':
            b=u
            for w0,w1,w2 in RK: L,F=s.explicit(b); b=w0*u+w1*b+w2*solveA(s,b,L,F,w2*s.dt)
            return b
        if s.k==1: s.S=s.load(u)
        S=s.S; H=S[0]['hydro_u']; s.m.set_cycle(s.k)
        for q in range(3): s.m.forward(S,s.dt,q); x=s.eos.compute('W->U',(s.full(H[s.sl][:,0].numpy().copy()),)); H[...,:NG]=x[...,:NG]; H[...,-NG:]=x[...,-NG:]
        assert not s.m.check_redo(S),'rejected step'
        return H[s.sl][:,0].numpy().copy()
    def run(s,ns):
        u=s.u0.copy()
        for _ in range(ns): u=s.adv(u)
        return u[:,0]
def bump(yb,ya,w,dT,zc=LEN/2,off=4000.):
    return lambda z:(yb+ya*np.exp(-((z-zc)/w)**2), 348.+dT*np.exp(-((z-zc-off)/w)**2))
def check():
    """The sparse solve against two.py, limit on. In the third case one cell has almost no He and water left, so that the limit acts."""
    o=[]
    for wd,yb,ya,am in((-40.,.05,.6,1e-2),(-.005,.05,.6,1e-2),(-.1,0.,.6,20.)):
        s=Sm(96,'A',1,0.,wd,1.25 if wd==-40. else 110.,bump(yb,ya,8000.,20.)); u=s.u0.copy()
        for _ in range(3): u=s.adv(u)
        g=np.random.default_rng(1); u=u.copy(); u[1]+=am*g.standard_normal(u[1].shape)*u[0]; L,F=s.explicit(u)
        if am>1: L=L.copy(); L[5:7,0,50]-=.9999*(u+L)[5:7,0,50]      # leaves almost nothing of He and water in one cell
        s.dg={}; X=solveA(s,u,L,F,s.dt); d=s.dg; s.dg=None; Y=two.Mesh2.solve(s,u,L,F,s.dt,'A',1)
        o.append(([float('%.1e'%(abs(X[i]-Y[i]).max()/abs(Y[i]).max())) for i in(0,1,4,5,6)],d.get('lim_solves',0),d.get('lim_cells',0)))
    return o
