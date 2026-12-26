"""Option B column solve ("net-flux solve"): unknowns per cell (drho, dm, dp); one net mass transfer F per inner face carries every
species and the energy. Modes: N = with the pressure response to composition; Nf = without it (frozen heat-capacity ratio).
Suffix o: first version, which kept the explicit mass A when the net flux reversed (wrong at leading order).
Diagnostic suffixes, each undoing one part of the match with HLLC: r = one mean impedance on both sides; d = sqrt(rho_L rho_R) instead of the
donor density in the face mass flux; k = pressure jump from the energy jump with one face heat-capacity ratio, as in the Roe matrix.
Face values, environment variable RULE. D (default, provisional): the old rule. Where F keeps the explicit flux's direction, that flux's own species and heat;
where F reverses or the explicit flux is almost zero, the donor cell's. K (withdrawn): reconstructed species on every face with the explicit flux's
heat; wrong where the explicit species limiter cut a gas. LIM=1: the one-pass limit on F. Off by default with D, which gives the results of a9122e03;
the limit is part of the design, so set LIM=1 for it. K has it on by default, needs a build that keeps the face states (diag3.patch) and the closure on;
NOCT=1 allows K without the closure, for tests of that case only."""
from lin import *
RULE=os.environ.get('RULE','D'); assert RULE in ('D','K')
LIM=int(os.environ.get('LIM','0' if RULE=='D' else '1')); NOCT=int(os.environ.get('NOCT','0'))
class NCol(Col):
    def __init__(s,*a,edit=None,**k):
        def e(c):
            if edit: edit(c)
            s.closure=bool(c['dynamics']['reconstruct']['vertical'].get('consistent-temperature',False))
        super().__init__(*a,edit=e,**k)
    def du0(s,u,dt):       # also keeps the lower and upper face states given to the Riemann solver: yr (side,gas,face), Hr (side,face)
        L=super().du0(u,dt); q=dict(s.b.named_buffers()).get('hydro.diag_face'); s.yr=None
        if q is not None:
            f=q[:,:,0,0,4:3+s.N].numpy(); s.yr=np.stack((1-f[:,5]-f[:,6],f[:,5],f[:,6]),1); s.Hr=np.einsum('n,sni->si',CV+R,s.yr)*f[:,4]/(f[:,0]*np.einsum('n,sni->si',R,s.yr))+.5*f[:,1]**2
        return L
    def limit(s,Q,Fn,F,G,T,v):       # one factor per donor cell and gas: what leaves through both faces is at most what the cell holds before the vertical transfer, Q
        dz=s.dz; Q=np.maximum(Q,0.); O=np.zeros_like(Q); O[:,:-1]+=np.maximum(Fn,0)/dz; O[:,1:]+=np.maximum(-Fn,0)/dz; need=O>Q; s.nlim=getattr(s,'nlim',0)+int(need.any())
        if not need.any(): return Fn,F,G,0*F
        th=np.where(need,Q/np.where(need,O,1.),1.); up=Fn<=0; d=lambda q:np.where(up,q[:,1:],q[:,:-1]); Wn=(1-d(th))*Fn       # withheld, with its donor's enthalpy and momentum
        return Fn-Wn,F-Wn.sum(0),G-(Wn*d((CV+R)[:,None]*T+.5*v*v)).sum(0),(Wn*d(np.broadcast_to(v,Q.shape))).sum(0)
    def implicit(s,u,L,F1,h,mode,info):
        if mode[0]!='N': return super().implicit(u,L,F1,h,mode,info)
        N,dz,g=s.N,s.dz,s.g; r,rho,v,T,p=s.prim(u); y=r/rho; k=(R@r)/(CV@r); gam=1+k; c=np.sqrt(gam*p/rho); Z=rho*c; I=np.eye(N)
        A_=F1[S3]; A=A_.sum(0); GA=F1[4]; H=(CV+R)@y*T+.5*v*v; ZL,ZR=Z[:-1],Z[1:]; ZS=ZL+ZR
        if 'r' in mode: zb=np.sqrt(ZL*ZR); ZL=ZR=zb; ZS=2*zb
        EL=I[:-1]; ER=I[1:]                                   # inner faces x cells: pick the cell below / above
        dv_m=I/rho; dv_r=-I*(v/rho)                            # dv = (dm - v drho)/rho
        # face velocity S and pressure P of the linear Riemann problem, as operators on (dv,dp)
        Sv=(ZL/ZS)[:,None]*EL+(ZR/ZS)[:,None]*ER; Sp=(EL-ER)/ZS[:,None]
        Pv=(ZL*ZR/ZS)[:,None]*(EL-ER); Pp=(ZR/ZS)[:,None]*EL+(ZL/ZS)[:,None]*ER
        if 'k' in mode: kf=.5*(k[:-1]+k[1:]); Sp=(kf[:,None]*(EL-ER)/ZS[:,None])/k[None,:]
        div=np.zeros((N,N-1)); i=np.arange(N-1); div[i,i]=1/dz; div[i+1,i]=-1/dz        # outflow - inflow
        avg=np.zeros((N,N-1)); avg[i,i]=.5; avg[i+1,i]=.5                                 # half sum of the two faces
        Pw_v=np.zeros((N,N)); Pw_p=np.zeros((N,N)); Pw_v[0,0]=Z[0]/dz; Pw_p[0,0]=-1/dz; Pw_v[-1,-1]=Z[-1]/dz; Pw_p[-1,-1]=1/dz   # walls: S=0, P=p-/+Z v
        if RULE=='K' and s.yr is None: raise RuntimeError('rule K needs the face states: build with diag3.patch, or set RULE=D')
        if RULE=='K' and not (s.closure or NOCT): raise RuntimeError('rule K is used only with the closure (consistent-temperature); RULE=D is the old rule')
        A0,GA0=A[1:-1],GA[1:-1]; dn=A0<=0; seen=[]; D=lambda q:np.where(dn,q[...,1:],q[...,:-1])
        for it in range(1,40):
            rf=D(rho) if 'd' not in mode else np.sqrt(rho[:-1]*rho[1:]); same=(dn==(A0<=0))&(abs(A0)>1e-10*h*ZS); Af=np.where(A0==0,1,A0)
            if RULE=='D': yf=np.where(same,A_[:,1:-1]/Af,D(y)); Hf=np.where(same,GA0/Af,D(H))
            else: yf=np.where(dn,s.yr[1],s.yr[0]); Hf=np.where(same,GA0/Af,np.where(dn,s.Hr[1],s.Hr[0]))
            S0=A0/(h*np.where(A0<=0,rho[1:],rho[:-1])); Dc=np.where(dn[:,None],ER,EL)
            # net flux F = h rho_d (S_A + dS): where the donor changes, the explicit part is re-expressed with the new donor's density
            A1=A0 if 'o' in mode else np.where(dn==(A0<=0),A0,A0*D(rho)/np.where(A0<=0,rho[1:],rho[:-1]))
            # B = h (rf dS + S0 drho_d);  dP* = h dP + v_d B + F0 dv_d
            Bv=h*rf[:,None]*Sv; Bp=h*rf[:,None]*Sp; Br=h*S0[:,None]*Dc
            vd=D(v); Mv=h*Pv+vd[:,None]*Bv+A1[:,None]*Dc; Mp=h*Pp+vd[:,None]*Bp; Mr=vd[:,None]*Br
            op=lambda V,Q,Rr:(V@dv_r+Rr,V@dv_m,Q)                # to (drho,dm,dp)
            B=op(Bv,Bp,Br); M=op(Mv,Mp,Mr)
            if 'a' in mode: B=(B[0],h*.5*(EL+ER),B[2])             # diagnostic (rest only): mass flux from the mean momentum, not the face velocity
            if 'j' in mode: ch=np.sqrt((ZL*ZR)/(rho[:-1]*rho[1:]))[:,None]; M=(M[0],h*.5*ch*(EL-ER),M[2])   # face pressure from the momentum jump
            W=op(h*Pw_v,h*Pw_p,0*I)
            K=np.zeros((3*N,3*N)); b=np.zeros(3*N); a=slice(0,N),slice(N,2*N),slice(2*N,3*N)
            K[a[0],a[0]]+=I; b[a[0]]=-div@A1
            K[a[1],a[1]]+=I; K[a[1],a[0]]-=h*g*I; b[a[1]]=L[1]
            # dp = k (dE - v dm + v^2/2 drho) + T sum_n (R_n - k cv_n) drho_n ; dE = -div(Hf F) + g avg F + W drho
            co=(T*(R[:,None]-k*CV[:,None])) if 'f' not in mode else np.zeros((3,N))
            gF=k[:,None]*(-div*Hf+g*avg)-sum(co[n][:,None]*div*yf[n] for n in range(3))      # dp per unit F
            K[a[2],a[2]]+=I; K[a[2],a[1]]+=np.diag(k*v); K[a[2],a[0]]-=np.diag(.5*k*v*v)+k[:,None]*s.W; b[a[2]]=gF@A1
            for j in range(3): K[a[0],a[j]]+=div@B[j]; K[a[1],a[j]]+=div@M[j]+W[j]; K[a[2],a[j]]-=gF@B[j]
            sc=np.concatenate((rho,rho*c,p)); X=np.linalg.solve(K*sc/sc[:,None],b/sc)*sc
            F=A1+sum(B[j]@X[a[j]] for j in range(3)); new=F<=0
            if (new==dn).all(): break
            if any((new==q).all() for q in seen): info['cycle']=info.get('cycle',0)+1; break
            seen.append(dn); dn=new
        info['it']=max(info.get('it',0),it); Fn=yf*F; G=Hf*F; F0=F; W1=0*F
        if LIM: Fn,F,G,W1=s.limit(u[S3]+L[S3]+(div@A_[:,1:-1].T).T,Fn,F,G,T,v)
        o=np.zeros_like(u); o[S3]=-(div@Fn.T).T; dr=o[S3].sum(0); o[1]=X[a[1]]+div@W1; o[4]=-div@G+g*avg@F+s.W@dr; s.endE=0.
        info['lin']=max(info.get('lin',0.),float(abs(div@F0+X[a[0]]).max()/(abs(dr).max()+1e-300))); info['F']=F; return o
