"""Many columns: snapy's explicit stage + own batched column solve + own horizontal filter + second solve.
Needs the diagnostic build that keeps the inputs of both solves (buffers icorr.diag_*); see diag.patch.
Schemes: CODE (snapy itself); C (model of it: Roe-type matrix, frozen pressure, #454 key in the first solve);
B1 (option B on that matrix, one momentum-row entry changed); A (net-flux solve). Second solve for B1 and A: own | net."""
import os, sys, yaml, torch, numpy as np
sys.path.insert(0, os.environ['TESTS'])
from test_vic_counterflow import CASE, make_mesh, KEY
import snapy
torch.set_num_threads(1); torch.set_grad_enabled(False)
RU=8.314462618; MW=np.array([.002016,.004002602,.018015]); R=RU/MW; CV=R*np.array([2.5,1.5,3.]); HS=CV+R; S3=[0,5,6]
RK=((0.,1.,1.),(.75,.25,.25),(1/3.,2/3.,2/3.)); N=48; DZ=500.; I_=np.eye(N)
MD=.85*.002016+.15*.004002602
# Scheme A only. RULE=D (default, provisional): the old rule. The explicit flux's own species and heat where the net flux keeps its direction, the donor
# cell's on reversed and near-zero faces. LIM=1: the one-pass limit on the net flux. Off by default with D, which gives the results of a9122e03; the limit is
# part of the design, so set LIM=1 for it. It is on by default with every other rule.
# RULE=K (withdrawn): reconstructed species on every face with the explicit flux's heat; wrong where the explicit species limiter cut a gas.
# RULE=B, P and S: tested, not chosen (rule_k/README.md). All rules but D need a build that keeps the face states (diag3.patch) and the closure on;
# NOCT=1 allows them without the closure, for tests of that case only.
RULE=os.environ.get('RULE','D'); assert RULE in ('D','S','B','K','P')
LIM=int(os.environ.get('LIM','0' if RULE=='D' else '1')); NOCT=int(os.environ.get('NOCT','0'))

class Mesh2:
    def __init__(s,yl=.8,yu=.05,g=-10.,dt=110.,key=1,filt=True,nc=8,cfl=1.2,v=0.,n=48,dx=None,scheme=1,edit=None):
        global N,I_
        N=n; I_=np.eye(N); c=yaml.safe_load(CASE); s.nc,s.g,s.dt,s.filt,s.cfl,s.v=nc,g,dt,filt,cfl,v
        c['integration'].update(cfl=cfl); c['integration']['implicit-scheme']=scheme; c['integration'][KEY]=bool(key) and scheme==1; s.key=key; c['dynamics']['acoustic-filter']=bool(filt)
        c['forcing']['const-gravity']['grav1']=g; c['geometry']['cells'].update(nx1=N,nx2=nc); c['geometry']['bounds'].update(x1max=N*DZ,x2max=nc*(dx or 1200.*dt))
        if edit: edit(c)
        s.closure=bool(c['dynamics']['reconstruct']['vertical'].get('consistent-temperature',False)); s.m=make_mesh(c); s.b=s.m.blocks[0]; s.b.to(torch.device('cpu')); s.sl=tuple(s.b.part((0,0,0),False)); s.eos=s.b.module('hydro.eos')
        w=torch.zeros(7,1,nc,N,dtype=torch.float64); w[6]=yu; w[6,...,:N//2]=yl; w[5]=(1-w[6])*(.15*.004002602/MD); w[4]=1e5; w[0]=1.; w[0]=s.eos.compute('W->T',(w,))/348.
        if g: w=snapy.balance_column(w,w.new_full((N,),DZ),-g)[0]
        w[1]=v; s.pad=(3,3)+((3,3) if nc>1 else (0,0))+(0,0); s.u0=s.cons(w[:,0].numpy().copy()); s.b0=s.prim(s.u0)
        W=np.zeros((N,N)); i=np.arange(N); W[i[1:-1],i[1:-1]+1]=.5; W[i[1:-1],i[1:-1]-1]=-.5; W[0,:3]=(-1.5,2,-.5); W[-1,-3:]=(.5,-2,1.5); s.W=W/12*DZ*g
        s.strength=(1-(.9/cfl)**2)/(1-(.9/1.8)**2); s.stat={}
        s.gm=True; s.reset=False; s.blend=0.      # hypothesis switches
    def cons(s,w):
        r=np.stack((w[0]*(1-w[5]-w[6]),w[0]*w[5],w[0]*w[6])); T=w[4]/np.tensordot(R,r,1); u=np.zeros_like(w); u[S3]=r; u[1:4]=w[0]*w[1:4]; u[4]=np.tensordot(CV,r,1)*T+.5*w[0]*(w[1:4]**2).sum(0); return u
    def prim(s,u):
        r=u[S3]; rho=r.sum(0); v=u[1:4]/rho; T=(u[4]-.5*rho*(v**2).sum(0))/np.tensordot(CV,r,1); return r,rho,v,T,T*np.tensordot(R,r,1)
    def load(s,u):
        r,rho,v,T,p=s.prim(u); w=np.concatenate((rho[None],v,p[None],r[1:]/rho)); w=torch.from_numpy(w)[:,None]
        return s.m.initialize([{'hydro_w':torch.nn.functional.pad(w,s.pad,mode='replicate')}])[0]
    def buf(s,k): return dict(s.b.named_buffers())['hydro.icorr.'+k]
    def explicit(s,u):       # L (7,nc,N) and the explicit x1 transfers (7,nc,N+1), per stage at full dt
        st=s.load(u); s.m.set_cycle(1); s.m.forward(st,s.dt,0); L=s.buf('diag_l')[s.sl][:,0].numpy().copy(); _,k,j,i=s.sl
        F=s.buf('diag_f1')[:,k,j,i.start:i.stop+1][:,0].numpy().copy()*s.dt; s.keep_faces(); return L,F
    # --- reversed-face switch (RULE): D = a9122e03; S = species from the reconstruction on F's upwind side, heat as D;
    #     B = species and heat from the reconstruction on every face; K = as B, but heat keeps the explicit flux's own value where F keeps A's direction
    def keep_faces(s):       # reconstructed states given to the Riemann solver: s.yr (side,gas,nc,N-1), s.Hr (side,nc,N-1)
        q=dict(s.b.named_buffers()).get('hydro.diag_face')
        if q is None: s.yr=None; return
        _,k,j,i=s.sl; f=q[:,:,k,j,i.start+1:i.stop][:,:,0].numpy(); s.yr=np.stack((1-f[:,5]-f[:,6],f[:,5],f[:,6]),1)
        T=f[:,4]/(f[:,0]*np.einsum('n,sn...->s...',R,s.yr)); s.Hr=np.einsum('n,sn...->s...',HS,s.yr)*T+.5*f[:,1]**2
    def solve(s,u,L,F1,h,scheme,key):
        nc=u.shape[1]; g=s.g; r,rho,v3,T,p=s.prim(u); v=v3[0]; y=r/rho; k=np.tensordot(R,r,1)/np.tensordot(CV,r,1); gam=1+k; dz=DZ
        a=F1[S3][...,1:-1]; A=a.sum(0); GA=F1[4][...,1:-1]; Lr=L[S3].sum(0); H=np.tensordot(HS,y,1)*T+.5*v*v
        div=(I_[:,:-1]-I_[:,1:])/dz; avg=.5*(I_[:,:-1]+I_[:,1:]); EL=I_[:-1]; ER=I_[1:]; dv=lambda q:q@div.T; av=lambda q:q@avg.T
        lo=lambda q:q[...,:-1]; up=lambda q:q[...,1:]; D=lambda q,d:np.where(d,up(q),lo(q)); n3=lambda q:q[...,None]
        diag=lambda q:q[...,None]*I_
        co=T*(R[:,None,None]-k*CV[:,None,None]) if scheme!='C' else np.zeros((3,nc,N))
        Wm=s.W
        if scheme=='A':
            c=np.sqrt(gam*p/rho); Z=rho*c; ZL,ZR=lo(Z),up(Z); ZS=ZL+ZR
            Sv=n3(ZL/ZS)*EL+n3(ZR/ZS)*ER; Sp=(EL-ER)/n3(ZS); Pv=n3(ZL*ZR/ZS)*(EL-ER); Pp=n3(ZR/ZS)*EL+n3(ZL/ZS)*ER
            wv=np.zeros((nc,N,N)); wp=np.zeros((nc,N,N)); wv[:,0,0]=Z[:,0]/dz; wp[:,0,0]=-1/dz; wv[:,-1,-1]=Z[:,-1]/dz; wp[:,-1,-1]=1/dz
        else:
            e=lambda q,sg=1.:np.concatenate((sg*q[...,:1],q,sg*q[...,-1:]),-1)
            re,ve,pe,ge=e(rho),e(v,-1.),e(p),e(gam); kk=ge-1; J=np.zeros((nc,N+2,3,3)); J[...,0,1]=1; J[...,1,0]=(kk/2-1)*ve**2; J[...,1,1]=(2-kk)*ve; J[...,1,2]=kk
            J[...,2,0]=((kk-1)*ve**2/2-ge/kk*pe/re)*ve; J[...,2,1]=ge/kk*pe/re+ve**2/2-kk*ve**2; J[...,2,2]=ge*ve
            sl,sr=np.sqrt(lo(re)),np.sqrt(up(re)); kf=.5*(lo(ge)+up(ge))-1; gf=kf+1; uf=(sl*lo(ve)+sr*up(ve))/(sl+sr)
            hb=((lo(pe)*gf/kf+.5*lo(re)*lo(ve)**2)/sl+(up(pe)*gf/kf+.5*up(re)*up(ve)**2)/sr)/(sl+sr); ke=.5*uf**2; hp=hb-ke; c=np.sqrt(kf*hp); o=np.ones_like(c); Hf_=hp+ke
            Rm=np.moveaxis(np.array([[o,o,o],[uf-c,uf,uf+c],[Hf_-uf*c,ke,Hf_+uf*c]]),(0,1),(-2,-1)); lam=np.stack((abs(uf-c),abs(uf),abs(uf+c)),-1); AA=(Rm*lam[...,None,:])@np.linalg.inv(Rm)
            Lo=.5*J[:,:-1]+.5*AA; Up=.5*J[:,1:]-.5*AA
            if scheme[:2]=='B1':      # face pressure from the velocity jump: dm -> u~ drho + rho^ (dm - v drho)/rho in the momentum row of |A|
                rh=sl*sr
                for M,rr,vv,sg in ((Lo,lo(re),lo(ve),.5),(Up,up(re),up(ve),-.5)): M[...,1,0]+=sg*AA[...,1,1]*(uf-rh*vv/rr); M[...,1,1]+=sg*AA[...,1,1]*(rh/rr-1)
            bn=np.array([1.,-1.,1.]); Up[:,0]+=Lo[:,0]*bn; Lo[:,-1]+=Up[:,-1]*bn
            # columns (drho,dm,dE_eff) -> (drho,dm,dp)
            def var(M,q):
                kq,vq=q; M=M.copy(); M[...,:,0]-=M[...,:,2]*(.5*vq**2)[...,None]; M[...,:,1]+=M[...,:,2]*vq[...,None]; M[...,:,2]=M[...,:,2]/kq[...,None]; return M
            kc,vc=k,v; Lc=var(Lo[:,1:],(kc,vc)); Uc=var(Up[:,:-1],(kc,vc))      # Lc[i]: face above cell i; Uc[i]: face below cell i
            op=lambda row,col:h*(n3(Lc[:,:-1,row,col])*EL+n3(Uc[:,1:,row,col])*ER)
            wall=[np.zeros((nc,N,N)) for _ in range(3)]
            for q in range(3): wall[q][:,0,0]=-h*Uc[:,0,1,q]/dz; wall[q][:,-1,-1]=h*Lc[:,-1,1,q]/dz
        key_=key and scheme=='C' or scheme in('B1','B')
        dn=A<=0; seen=[]; Af=np.where(A==0,1,A)
        for it in range(1,30):
            if scheme=='A':
                rf=D(rho,dn); same=(dn==(A<=0))&(abs(A)>1e-10*h*ZS); yf=np.where(same,a/Af,D(y,dn)); Hf=np.where(same,GA/Af,D(H,dn)); yf,Hf=s.pick(dn,same,yf,Hf); S0=A/(h*D(rho,A<=0)); Dc=np.where(n3(dn),ER,EL)
                A1=np.where(dn==(A<=0),A,A*D(rho,dn)/D(rho,A<=0)); vd=D(v,dn)
                Bv=h*n3(rf)*Sv; Bp=h*n3(rf)*Sp; Br=h*n3(S0)*Dc; Mv=h*Pv+n3(vd)*Bv+n3(A1)*Dc; Mp=h*Pp+n3(vd)*Bp; Mr=n3(vd)*Br
                ir=(1/rho)[:,None,:]; vr=(v/rho)[:,None,:]
                B=(Br-Bv*vr,Bv*ir,Bp); M=(Mr-Mv*vr,Mv*ir,Mp); wall=(-h*wv*vr,h*wv*ir,h*wp)
            else: B=tuple(op(0,q) for q in range(3)); M=tuple(op(1,q) for q in range(3)); A1=A; yf=D(y,dn); Hf=D(H,dn)
            if scheme in('B1c','Bc'): same=(dn==(A<=0))&(abs(A)>1e-10*h*rho[:,1:]*1e3); yf=np.where(same,a/Af,yf); Hf=np.where(same,GA/Af,Hf)      # the explicit flux's own face values where the direction is kept
            K=np.zeros((nc,3*N,3*N)); b=np.zeros((nc,3*N)); S=(slice(0,N),slice(N,2*N),slice(2*N,3*N)); K[:,range(3*N),range(3*N)]=1.
            b[:,S[0]]=Lr+dv(A)-dv(A1); b[:,S[1]]=L[1]
            if s.gm: K[:,S[1],S[0]]-=h*g*I_
            K[:,S[2],S[1]]+=diag(k*v); K[:,S[2],S[0]]-=diag(.5*k*v*v)+n3(k)*Wm
            if scheme=='C':
                b[:,S[2]]=k*(L[4]-Lr@Wm.T); GB=tuple(op(2,q) for q in range(3)); pF=[n3(k)*(-div@GB[q]+g*avg@B[q]) for q in range(3)]
            else:
                gF=n3(k)*(-div*Hf[:,None,:]+g*avg)-sum(n3(co[n])*(div*yf[n][:,None,:]) for n in range(3))
                b[:,S[2]]=k*(L[4]+dv(GA)-g*av(A)-Lr@Wm.T)+sum(co[n]*(L[S3[n]]+dv(a[n])) for n in range(3))+(gF@n3(A1))[...,0]; pF=[gF@B[q] for q in range(3)]
            for q in range(3): K[:,S[0],S[q]]+=div@B[q]; K[:,S[1],S[q]]+=div@M[q]+wall[q]; K[:,S[2],S[q]]-=pF[q]
            sc=np.concatenate((rho,rho*np.sqrt(gam*p/rho),p),-1); X=np.linalg.solve(K*sc[:,None,:]/sc[:,:,None],n3(b/sc))[...,0]*sc
            BB=sum((B[q]@n3(X[:,S[q]]))[...,0] for q in range(3)); F=A1+BB; new=F<=0
            if scheme=='C' or (new==dn).all(): break
            if any((new==q).all() for q in seen): s.stat['cycle']=s.stat.get('cycle',0)+1; break
            seen.append(dn); dn=new
        s.stat['it']=max(s.stat.get('it',0),it)
        if scheme=='A' and s.dg is not None: s.diag(dn,A,a,GA,F,yf,Hf,y,H,h*ZS,it,D)
        W1=0.
        if scheme in('A','B1c','Bc'):
            Fn=yf*F; G=Hf*F
            if LIM and scheme=='A': Fn,F,G,W1=s.limit(u,L,a,Fn,F,G,T,v,rho,dv)
        else:
            db=BB<=0; yb=D(y,db); fb=yb*BB
            if s.blend:       # upwind choice blended over a width proportional to the largest transfer
                sm=lambda q:.5*(1+np.tanh(q/(s.blend*abs(q).max()+1e-300))); wt=sm(BB); fb=(wt*lo(y)+(1-wt)*up(y))*BB; yb=fb/np.where(BB==0,1,BB)
            Fn=a+fb
            if key_:
                op_=A*BB<0; dom=np.where(abs(A)>=abs(BB),a/Af,yb); Fn=np.where(op_,dom*(A+BB),Fn)
            F=A+BB; G=Hf*F if scheme in('B1','B') else GA+sum((GB[q]@n3(X[:,S[q]]))[...,0] for q in range(3))
        s.rec=(A,a,GA,F,Fn,G); out=L.copy(); out[S3]=L[S3]-dv(Fn-a); dr=out[S3].sum(0); out[1]=X[:,S[1]]+(dv(W1) if LIM and scheme=='A' and not np.isscalar(W1) else 0.); out[4]=L[4]-dv(G-GA)+g*av(F-A)+(dr-Lr)@Wm.T; s.F=F; return out
    dg=None
    def limit(s,u,L,a,Fn,F,G,T,v,rho,dv):       # one theta per donor cell and species; the withheld mass keeps its donor's enthalpy and momentum
        Q=np.maximum(u[S3]+(L[S3]+dv(a)),0.); O=np.zeros_like(Q); O[...,:-1]+=np.maximum(Fn,0)/DZ; O[...,1:]+=np.maximum(-Fn,0)/DZ
        g=s.dg if s.dg is not None else {}; ad=lambda k,x:g.__setitem__(k,g.get(k,0)+int(x)); mx=lambda k,x:g.__setitem__(k,max(g.get(k,0.),float(x)))
        need=O>Q; ad('lim_solves',need.any()); mx('lim_negQ',(-(u[S3]+(L[S3]+dv(a)))/rho).max())
        if not need.any(): return Fn,F,G,0.
        th=np.where(need,Q/np.where(need,O,1.),1.); big=(O-Q)>1e-14*rho; both=np.zeros_like(need); both[...,1:-1]=(Fn[...,1:]>0)&(Fn[...,:-1]<0)
        ad('lim_cells',(need&big).sum()); ad('lim_tiny',(need&~big).sum()); ad('lim_both',(need&big&both).sum()); mx('lim_short',((O-Q)*need/rho).max()); mx('lim_1mth',((1-th)*big).max())
        up=Fn<=0; dn=lambda q:np.where(up,q[...,1:],q[...,:-1]); Wn=(1-dn(th))*Fn; h_=HS[:,None,None]*T+.5*v*v
        return Fn-Wn,F-Wn.sum(0),G-(Wn*dn(h_)).sum(0),(Wn*dn(np.broadcast_to(v,Q.shape))).sum(0)
    def pick(s,dn,same,yf,Hf):
        if RULE=='D': return yf,Hf
        if s.yr is None: raise RuntimeError('rules other than D need the face states: build with diag3.patch')
        if not (s.closure or NOCT): raise RuntimeError('rules other than D are used only with the closure (consistent-temperature)')
        yr=np.where(dn,s.yr[1],s.yr[0]); Hr=np.where(dn,s.Hr[1],s.Hr[0])
        if RULE=='P': return np.where(same,yf,yr),np.where(same,Hf,Hr)      # yf, Hf come in as A_n/A, G_A/A on these faces
        return yr,(Hf if RULE=='S' else Hr if RULE=='B' else np.where(same,Hf,Hr))
    def diag(s,dn,A,a,GA,F,yf,Hf,y,H,hZ,it,D):       # read-only: never changes the solve
        g=s.dg; mx=lambda k,v:g.__setitem__(k,max(g.get(k,0.),float(v))); ad=lambda k,v:g.__setitem__(k,g.get(k,0)+int(v))
        zero=abs(A)<=1e-10*hZ; rev=(dn!=(A<=0))&~zero; kp=~rev&~zero; ad('solves',1); ad('faces',A.size); ad('zero',zero.sum()); ad('rev',rev.sum()); ad('it%d'%it,1)
        ad('side_unsettled',((F<=0)!=dn).sum()); dy=abs(np.diff(y,axis=-1)).max(0); j=dy>1e-3; ad('rev_contact',(rev&j).sum())
        if s.yr is None: return
        yr=np.where(dn,s.yr[1],s.yr[0]); Hr=np.where(dn,s.Hr[1],s.Hr[0]); Af=np.where(A==0,1,A)
        if kp.any(): mx('kept_dy',(abs(yr-a/Af).max(0)*kp).max()); mx('kept_dH',(abs(Hr/(GA/Af)-1)*kp).max()); mx('kept_dH_FT',(abs((Hr-GA/Af)/H[...,1:]*348)*abs(F)*kp).max()/DZ)
        if rev.any(): mx('rev_dy',(abs(yr-D(y,dn)).max(0)*rev).max()); mx('rev_F_dy',(abs((yr-D(y,dn))*F).max(0)*rev).max()/DZ); mx('rev_F',(abs(F)*rev).max()/DZ); mx('rev_dH_K',(abs(Hr/D(H,dn)-1)*348*rev).max())
    def filter(s,u,X):
        r,rho,v,T,p=s.prim(u); y=r/rho; C=np.tensordot(CV,y,1); Rg=np.tensordot(R,y,1); d=X[S3]; dr=d.sum(0); K=.5*(v**2).sum(0); cpT=(C+Rg)*T
        comp=T*(C/Rg*np.tensordot(R,d,1)-np.tensordot(CV,d,1)); q=(X[4]-(v*X[1:4]).sum(0)+K*dr+comp)/cpT; H=cpT+K; out=np.zeros_like(X)
        av=np.minimum(rho,np.where((y>0)&(d<0),rho+d/np.where(y>0,y,1),rho).min(0)).clip(0)
        for w,k in ((82,1),(47,2),(-30,3)):
            for x in (k,-k):
                j=lambda f:np.roll(f,-x,-2); de=j(q)-q; sg=1. if w>0 else -1.; de=np.clip(sg*de,-av,j(av)); f=s.strength*abs(w)/512*de; dn=de>0
                out[S3]+=f*np.where(dn,j(y),y); out[1:4]+=.5*f*(v+j(v)); out[4]+=f*np.where(dn,j(H),H)
        return out
    def stage(s,u,h,scheme,second):
        L,F1=s.explicit(u); X=s.solve(u,L,F1,h,scheme,s.key)
        if not s.filt: return X
        ch=s.filter(u,X)
        if second=='net': return s.solve(u,L+ch,F1,h,scheme,s.key)
        return X+s.solve(u,ch,0*F1,h,scheme,0)
    def step(s,u,scheme='CODE',second='net'):
        if scheme=='CODE':
            st=s.load(u); s.m.set_cycle(1)
            for k in range(3): s.m.forward(st,s.dt,k)
            s.redo=int(s.m.check_redo(st)); b=st[0]['hydro_u'][s.sl][:,0].numpy().copy()
        else:
            b=u
            for w0,w1,w2 in RK: b=w0*u+w1*b+w2*s.stage(b,w2*s.dt,scheme,second)
        if s.reset: r,rho,v,T,p=s.prim(b); w=np.concatenate((rho[None]*T/348.,v,p[None],r[1:]/rho)); b=s.cons(w)
        return b
    def norm(s,u):
        a=s.prim(u); b=s.b0; return max(abs(a[3]-b[3]).max(),348*abs(a[4]/b[4]-1).max(),.348*abs(a[2]-b[2]).max())
    def noise(s,seed,amp,uniform=False,comps=1):
        g=np.random.default_rng(seed); d=np.zeros_like(s.u0); d[1:1+comps]=g.standard_normal((comps,1 if uniform else s.nc,N))*s.b0[1]; return d*amp/s.norm(s.u0+d)
    def starts(s,eps=1e-3):
        o=[('r%d'%i,s.noise(100+i,eps,comps=2)) for i in range(4)]+[('u%d'%i,s.noise(200+i,eps,True)) for i in range(2)]
        w0=np.concatenate((s.b0[1][None],s.b0[2],s.b0[4][None],(s.b0[0]/s.b0[1])[1:]))
        for lab,row,scale in (('T',0,1/348.),('p',4,1/348.),('v',1,1/.348)):
            for hz in (0,1):
                w=w0.copy(); e=np.zeros((s.nc,N)); e[:,N//2-1:N//2+1]=eps*scale; e*=(-1.)**np.arange(s.nc)[:,None] if hz else 1.
                if row==0: w[0]=w0[0]/(1+e)
                elif row==4: w[4]=w0[4]*(1+e); w[0]=w0[0]*(1+e)
                else: w[1]=w0[1]+e
                o.append((lab+str(hz),s.cons(w)-s.u0))
        return [(l,d*eps/s.norm(s.u0+d)) for l,d in o]
    def growth(s,d,scheme,second,n=240,last=160,eps=1e-3):
        if not hasattr(s,'PU') or s.PUk!=(scheme,second): s.PU=s.step(s.u0,scheme,second); s.PUk=(scheme,second)
        d=d*eps/s.norm(s.u0+d); h=[]
        for k in range(n):
            x=s.step(s.u0+d,scheme,second)-s.PU; e=s.norm(s.u0+x)
            if not np.isfinite(e): return np.inf,np.array(h),d
            h.append(e/eps)
            if e<1e-8*eps or abs(np.prod(h))<1e-9: return 0.,np.array(h),x
            d=x*eps/e
            if k>=70 and max(h[-50:])-min(h[-50:])<1e-6*h[-1]: return float(np.mean(h[-50:])),np.array(h),d
            if abs(d[S3]/s.b0[1]).max()>.02: return float(np.exp(np.log(h[-10:]).mean())),np.array(h),d
        return float(np.exp(np.log(h[-last:]).mean())),np.array(h),d
    def totals(s,u): zc=(np.arange(N)+.5)*DZ; rho=u[S3].sum(0); return np.append(u[S3].sum((1,2))*DZ,(u[4]-s.g*rho*zc-rho@s.W.T).sum()*DZ)
