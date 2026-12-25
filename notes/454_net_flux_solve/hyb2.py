"""Column step with the solve redone outside the code: extends hyb.py by gravity (body force, face work, corrected-PE work with
its wall rows), by mean flow and by open ends. Explicit stage (du0, face flux F1), RK weights and EOS are the code's own.
Modes: CODE (snapy itself); code (model of it); E = addendum test (a): face energy total = H_d (A+B), d = donor of A+B;
D = energy follows the species CHANGE only: G = G_A + sum_n h_n (F_n - a_n), explicit energy flux untouched;
P = addendum test (b): composition part of the pressure response with F_n = y_d (A+B); Q = the same with the F_n the key really posts."""
from col import *
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl_
RK=((0.,1.,1.),(.75,.25,.25),(1/3.,2/3.,2/3.)); R=(RU/MW).numpy(); CV=R*CVR.numpy(); S3=[0,5,6]
class Col:
    def __init__(s,N,key=1,L=None,yl=.8,yu=.05,T=348.,g=0.,v=0.,bc='reflecting',k0=None,edit=None):
        L=L or 500.*N; s.N,s.dz,s.key,s.g,s.T,s.bc=N,L/N,key,g,T,bc
        def ed(c):
            c['geometry']['bounds']['x1max']=L; c['forcing']['const-gravity']['grav1']=g; c['boundary-condition']['external'].update({'x1-inner':bc,'x1-outer':bc})
            if edit: edit(c)
        s.m,s.b,s.sl=build(N,key,edit=ed); s.eos=s.b.module('hydro.eos'); s.y=np.full(N,yu); s.y[:N//2 if k0 is None else k0]=yl; s.v=v
        s.T0=np.full(N,T); w=s.y; md=.85*.002016+.15*.004002602; he=(1-w)*(.15*.004002602/md); s.yy=np.stack((1-w-he,he,w))
        i=np.arange(N); s.zc=(i+.5)*s.dz
        # slope of a cell field: centred inside, 3-point one-sided at the walls; corrected-PE work = g sigma^2 slope
        W=np.zeros((N,N)); W[i[1:-1],i[1:-1]+1]=.5; W[i[1:-1],i[1:-1]-1]=-.5; W[0,:3]=(-1.5,2,-.5); W[-1,-3:]=(.5,-2,1.5); s.W=W/s.dz*s.dz**2/12*g
        s.p0=np.full(N,1e5); s.balance() if g else None; s.u0=s.cons(s.p0)
    def cons(s,p,T=None,v=None):
        T=s.T0 if T is None else T; v=s.v if v is None else v; rho=p/((R@s.yy)*T); r=rho*s.yy; return np.stack((r[0],rho*v,0*p,0*p,(CV@r)*T+.5*rho*v**2,r[1],r[2]))
    def balance(s):
        rho=lambda p:p/((R@s.yy)*s.T0)
        s.p0=1e5*np.exp(np.cumsum(np.concatenate(([.5*s.g*s.dz/(R@s.yy[:,0])/s.T],s.g*s.dz/s.T/(.5*((R@s.yy)[1:]+(R@s.yy)[:-1]))))))
        w=torch.zeros(7,1,1,s.N,dtype=torch.float64); w[0,0,0]=torch.from_numpy(rho(s.p0)); w[4,0,0]=torch.from_numpy(s.p0); w[5:,0,0]=torch.from_numpy(s.yy[1:])
        import snapy; wb,_,s.nbal=snapy.balance_column(w,torch.full((s.N,),s.dz,dtype=torch.float64),-s.g,rtol=1e-13,max_iter=2000)
        s.p0=wb[4,0,0].numpy().copy(); s.u0=s.cons(s.p0); s.res=float('nan')
        if hasattr(s.m,'x') or 'hydro.icorr.du0' in dict(s.b.named_buffers()): s.res=float(abs(s.du0(s.cons(s.p0),1.)[1]/rho(s.p0)/s.g).max())
    def prim(s,u):
        r=u[S3]; rho=r.sum(0); v=u[1]/rho; e=u[4]-.5*rho*v*v; T=e/(CV@r); return r,rho,v,T,T*(R@r)
    def load(s,u):
        r,rho,v,T,p=s.prim(u); w=torch.zeros(7,1,1,s.N,dtype=torch.float64)
        for k,a in ((0,rho),(1,v),(4,p),(5,r[1]/rho),(6,r[2]/rho)): w[k,0,0]=torch.from_numpy(np.array(a))
        W=torch.nn.functional.pad(w,(3,3,0,0,0,0),mode='replicate')
        if s.bc=='reflecting': s.st=s.m.initialize([{'hydro_w':W}])[0]; return
        # open ends: the code's ghosts are held to the INITIAL end pressures, so start from the initial column once and install the state with its ghosts
        if not hasattr(s,'st0'):
            r0=s.prim(s.u0); w0=w.clone(); 
            for k,a in ((0,r0[1]),(1,r0[2]),(4,r0[4]),(5,r0[0][1]/r0[1]),(6,r0[0][2]/r0[1])): w0[k,0,0]=torch.from_numpy(np.array(a))
            s.st0=s.m.initialize([{'hydro_w':torch.nn.functional.pad(w0,(3,3,0,0,0,0),mode='replicate')}])[0]; s.bg=r0
        s.st=s.st0
        for top,sl in ((0,slice(0,3)),(1,slice(-3,None))):
            gr,gv,gp,gy=s.ghost(r,rho,v,p,top); W[0,0,0,sl]=float(gr); W[1,0,0,sl]=float(gv); W[4,0,0,sl]=float(gp); W[5,0,0,sl]=float(gy[1]); W[6,0,0,sl]=float(gy[2])
        s.st[0]['hydro_w'].copy_(W); s.st[0]['hydro_u'].copy_(s.eos.compute('W->U',(W,)))
    def ghost(s,r,rho,v,p,top):      # the code's radiating end: outgoing characteristics relative to the initial end state
        i=-1 if top else 0; sg=1. if top else -1.; b=s.bg; rb,vb,pb=b[1][i],b[2][i],b[4][i]; yb=b[0][:,i]/rb; g=1+(R@yb)/(CV@yb); c2=g*pb/rb; Z=rb*np.sqrt(c2)
        dr,dv,dp,dy=rho[i]-rb,v[i]-vb,p[i]-pb,r[:,i]/rho[i]-yb; adv=sg*v[i]>=0; pl=sg*dv+dp/Z; ent=dr-dp/c2 if adv else 0.; dP=.5*Z*pl
        return rb+ent+dP/c2,vb+sg*.5*pl,pb+dP,yb+(dy if adv else 0.)
    def du0(s,u,dt):
        s.load(u); s.m.set_cycle(1); s.m.forward(s.st,dt,0); B=dict(s.b.named_buffers()); s.F1=B['hydro.F1'][:,0,0,3:3+s.N+1].numpy().copy()*dt
        L=B['hydro.icorr.du0'][s.sl][:,0,0].numpy().copy(); F=s.F1; bot,top=F[:,0].copy(),F[:,-1].copy()   # F1 also holds the implicit transfers; its two end faces are explicit only
        F=np.zeros((7,s.N+1)); F[S3,1:]=-(L[S3]*s.dz).cumsum(-1); F[S3]+=bot[S3][:,None]; A=F[S3].sum(0); W=.5*s.g*(A[1:]+A[:-1])
        F[4,1:]=-((L[4]-W-(s.W@L[S3].sum(0) if s.g else 0.))*s.dz).cumsum(); F[4]+=bot[4]
        s.close=float(max(abs(F[S3,-1]-top[S3]).max()/max(abs(A).max(),1e-30),abs(F[4,-1]-top[4])/max(abs(F[4]).max(),1e-30))); s.F1=F; return L
    def code_step(s,u,dt):
        s.load(u); s.m.set_cycle(1)
        for k in range(3): s.m.forward(s.st,dt,k)
        s.redo=int(s.m.check_redo(s.st)); return s.st[0]['hydro_u'][s.sl][:,0,0].numpy().copy()
    def implicit(s,u,L,F1,h,mode,info):
        N,dz,grav=s.N,s.dz,s.g; r,rho,v,T,p=s.prim(u); y=r/rho; g=1+(R@r)/(CV@r)
        e=lambda a,sg=1.: np.concatenate((sg*a[...,:1],a,sg*a[...,-1:]),-1)
        re,ve,pe,ge,ye=e(rho),e(v,-1. if s.bc=='reflecting' else 1.),e(p),e(g),e(y); Te=e(T); k=ge-1
        if s.bc!='reflecting':
            re,ve,pe,ge,ye,Te=[x.copy() for x in (re,ve,pe,ge,ye,Te)]
            for top in (0,1): i=-1 if top else 0; gr,gv,gp,gy=s.ghost(r,rho,v,p,top); re[i],ve[i],pe[i],ye[:,i]=gr,gv,gp,gy; ge[i]=1+(R@gy)/(CV@gy); Te[i]=gp/gr/(R@gy)
            k=ge-1
        D=np.zeros((N+2,3,3)); D[:,0,1]=1; D[:,1,0]=(k/2-1)*ve**2; D[:,1,1]=(2-k)*ve; D[:,1,2]=k
        D[:,2,0]=((k-1)*ve**2/2-ge/k*pe/re)*ve; D[:,2,1]=ge/k*pe/re+ve**2/2-k*ve**2; D[:,2,2]=ge*ve
        sl,sr=np.sqrt(re[:-1]),np.sqrt(re[1:]); kf=.5*(ge[:-1]+ge[1:])-1; gf=kf+1
        uf=(sl*ve[:-1]+sr*ve[1:])/(sl+sr); hb=((pe[:-1]*gf/kf+.5*re[:-1]*ve[:-1]**2)/sl+(pe[1:]*gf/kf+.5*re[1:]*ve[1:]**2)/sr)/(sl+sr)
        ke=.5*uf**2; hp=hb-ke; c=np.sqrt(kf*hp); o=np.ones(N+1); H=hp+ke
        Rm=np.array([[o,o,o],[uf-c,uf,uf+c],[H-uf*c,ke,H+uf*c]]).transpose(2,0,1); AA=(Rm*np.stack((abs(uf-c),abs(uf),abs(uf+c)),1)[:,None,:])@np.linalg.inv(Rm)
        Lo=.5*D[:-1]+.5*AA; Up=.5*D[1:]-.5*AA; bn=np.array([1.,-1.,1.])
        if 'V' in mode:      # rest only: face pressure from the velocity jump, rho^ c^ (dm_L/rho_L - dm_R/rho_R)/2, not the momentum jump c^ (dm_L - dm_R)/2
            rh=np.sqrt(re[:-1]*re[1:]); Lo[:,1,1]=.5*c*rh/re[:-1]; Up[:,1,1]=-.5*c*rh/re[1:]
        mode=mode.replace('V','')
        a=F1[S3]; A=a.sum(0); GA=F1[4]; Lr=L[S3].sum(0); q=h/dz; f=np.arange(N+1)
        def matrix(Lo,Up):
            Lo=Lo.copy(); Up=Up.copy(); Up[0]+=Lo[0]*bn; Lo[0]=0; Lo[-1]+=Up[-1]*bn; Up[-1]=0      # walls mirrored, as in the code
            M=np.zeros((3*N,3*N)); 
            for i in range(N):
                I=slice(3*i,3*i+3)
                for ff,sg in ((i+1,1.),(i,-1.)):
                    for j,B in ((ff-1,Lo[ff]),(ff,Up[ff])):
                        if 0<=j<N:
                            J=slice(3*j,3*j+3); M[I,J]+=sg*q*B
                            if grav: M[3*i+2,J]-=.5*h*grav*B[0]        # work of the face mass flux
                M[I,I]+=np.eye(3)
                if grav: M[3*i+1,3*i]-=h*grav
            if grav: M[2::3,0::3]-=s.W
            return sl_.splu(sp.csc_matrix(M)),Lo,Up
        rhs0=np.stack((Lr,L[1],L[4]-s.W@Lr if grav else L[4]),1)
        def rhs(ex):      # ex: extra face transfers (N+1,3)
            b=rhs0-(ex[1:]-ex[:-1])/dz
            if grav: b[:,2]+=.5*grav*(ex[1:,0]+ex[:-1,0])
            return b.reshape(-1)
        def trans(Lo2,Up2,ex,X): 
            Xe=np.concatenate((X[:1],X,X[-1:])); return h*(np.einsum('fij,fj->fi',Lo2,Xe[:-1])+np.einsum('fij,fj->fi',Up2,Xe[1:]))+ex
        def species(B):
            F=A+B; b=np.where(B>0,ye[:,:-1],ye[:,1:])*B
            if not s.key: return a+b,b
            op=A*B<0; dom=np.where(abs(A)>=abs(B),a/np.where(A==0,1,A),b/np.where(B==0,1,B)); return np.where(op,dom*F,a+b),b
        hs=CV+R
        def solve(Lo2,Up2,ex,comp):      # comp(B)->(slopes c_n, consts k_n): F_n = c_n B + k_n ; None = code's frozen ratio
            lu,Lw,Uw=matrix(Lo2,Up2); ex=ex.copy(); ex[[0,-1]]=0
            if comp is None:
                X=lu.solve(rhs(ex)).reshape(N,3); return X,trans(Lw,Uw,ex,X)
            cn,kn=comp; co=T*(R[:,None]-(g-1)*CV[:,None])
            act=np.where((abs(np.diff(ye[2]))[:-1]+abs(np.diff(ye[2]))[1:])>1e-9)[0]; act=np.unique(np.clip(np.concatenate([act+j for j in (-2,-1,0,1,2)]),0,N-1)) if len(act) else act
            def resp(z,ex,base):   # z: (N,m) values of pi; the E column acts on dE + pi/(g-1)
                x=z/(g-1)[:,None]; xe=np.concatenate((x[:1],x,x[-1:])); t=h*(Lw[:,:,2,None]*xe[:-1,None]+Uw[:,:,2,None]*xe[1:,None])+(ex[...,None] if base else 0.)
                t[[0,-1]]=t[[0,-1]] if not base else t[[0,-1]]
                b=-(t[1:]-t[:-1])/dz
                if grav: b[:,2]+=.5*grav*(t[1:,0]+t[:-1,0])
                if base: b=b+rhs0[...,None]
                X=lu.solve(b.reshape(3*N,-1)).reshape(N,3,-1); Xe=np.concatenate((X[:1],X,X[-1:]))
                T3=h*(np.einsum('fij,fjm->fim',Lw,Xe[:-1])+np.einsum('fij,fjm->fim',Uw,Xe[1:]))+t; B=T3[:,0]
                Fn=cn[...,None]*B+(kn[...,None] if base else 0.); return X,T3,-(co[...,None]*(Fn[:,1:]-Fn[:,:-1])).sum(0)/dz
            X0,T0,p0=resp(np.zeros((N,1)),ex,True); I=np.zeros((N,len(act))); I[act,range(len(act))]=1; J=resp(I,ex*0,False)[2]
            z=np.zeros((N,1)); 
            if len(act): z[act]=np.linalg.solve(np.eye(len(act))-J[act],p0[act])
            X1,T1,p1=resp(z,ex,True); info['pires']=max(info.get('pires',0.),float(abs(p1-z).max()/(abs(p1).max()+1e-300)))
            return X1[...,0],T1[...,0]
        X,TB=solve(Lo,Up,np.zeros((N+1,3)),None); it=0
        if mode!='code':
            st=None; seen=[]
            yA=np.where(A!=0,a/np.where(A==0,1,A),np.where(A>0,ye[:,:-1],ye[:,1:])); keh=.5*ve**2
            for it in range(1,40):
                B=TB[:,0]; F=A+B; dF=F<=0; dA=A<=0; dB=B<=0; op=(A*B<0) if s.key else np.zeros(N+1,bool); Adom=abs(A)>=abs(B)
                new=np.stack((dF,dB,op,Adom)) if ('D' in mode or 'Q' in mode) else dF[None]; new=new[:,1:-1]
                if st is not None and (new==st).all(): break
                if any((new==o).all() for o in seen): info['cycle']=info.get('cycle',0)+1; break
                seen.append(new); st=new
                side=lambda q,d:np.where(d,q[...,1:],q[...,:-1]); yd,yB=side(ye,dF),side(ye,dB)
                L2,U2,x2=Lo.copy(),Up.copy(),np.zeros((N+1,3)); comp=None
                # species transfer the key posts, linear in B on this branch
                cn=np.where(op,np.where(Adom,yA,yB),yB); kn=np.where(op,np.where(Adom,a,yB*A),a)
                if 'E' in mode:
                    Hd=(hs@yd)*side(Te,dF)+side(keh,dF); L2[:,2]=Hd[:,None]*Lo[:,0]; U2[:,2]=Hd[:,None]*Up[:,0]; x2[:,2]=Hd*A-GA
                if 'D' in mode:
                    h1=lambda yy,d:(hs@yy)*side(Te,d)+(yy.sum(0))*side(keh,d); dd=np.where(op,dF,dB)
                    sB=np.where(op,h1(cn,dd),h1(yB,dB)); cst=np.where(op&~Adom,h1(yB*A-a,dF),0.)
                    L2[:,2]=sB[:,None]*Lo[:,0]; U2[:,2]=sB[:,None]*Up[:,0]; x2[:,2]=cst
                if 'P' in mode: comp=(yd,yd*A)
                if 'Q' in mode: comp=(cn,kn)
                X,TB=solve(L2,U2,x2,comp)
        info['it']=max(info.get('it',0),it); phi=(X[:,0]-Lr)*dz; res=phi.sum(); info['wall']=max(info.get('wall',0.),float(abs(res)/abs(phi).sum()))
        B=np.concatenate(([0.],-(phi-res*rho/rho.sum()).cumsum())); B[-1]=0; Fn,b=species(B)      # column residual spread over the cells, as in the code
        chk=phi+(TB[1:,0]-TB[:-1,0]); info['mchk']=max(info.get('mchk',0.),float(abs(chk).max()/(abs(rho).max()*dz)))
        G=GA+TB[:,2]; s.endE=TB[0,2]-TB[-1,2]; d=-(Fn-a)[:,1:]+(Fn-a)[:,:-1]; out=np.zeros_like(u); out[S3]=L[S3]+d/dz; out[1]=X[:,1]; out[4]=X[:,2]
        qq=G-(hs@Fn)*s.T; j=int(np.argmax(abs(qq[1:-1])))+1; info.setdefault('q',[]).append((qq[j],G[j],A[j],B[j],j)); return out
    def step(s,u,dt,mode,info=None):
        info={} if info is None else info
        if mode=='CODE': return s.code_step(u,dt)
        b=u; s.inflow=np.zeros(7)
        for (w0,w1,w2) in RK:
            L=s.du0(b,dt); F1=s.F1.copy(); s.inflow=w1*s.inflow+w2*(F1[:,0]-F1[:,-1]); b=w0*u+w1*b+w2*s.implicit(b,L,F1,w2*dt,mode,info); s.inflow[4]+=w2*s.endE
        return b
    def dT(s,u): return s.prim(u)[3]-s.T0
    def totals(s,u):      # dry, He, H2O, energy + potential energy + corrected-PE term, all per area
        rho=u[S3].sum(0); return np.append(u[S3].sum(1)*s.dz,(u[4]-s.g*rho*s.zc-(s.W@rho if s.g else 0.)).sum()*s.dz)
if __name__=='__main__':
    import time
    for lab,kw,dts in (('rest g=0',dict(yl=.8),(110.,)),('rest g=-10 .65',dict(yl=.65,g=-10.),(110.,60.)),('rest g=-10 .8',dict(yl=.8,g=-10.),(110.,60.)),('rest g=-10 .9',dict(yl=.9,g=-10.),(110.,40.)),
        ('open v=1',dict(yl=.8,v=1.,bc='outflow'),(110.,)),('open v=-1',dict(yl=.9,v=-1.,bc='outflow'),(110.,40.)),('closed v=40',dict(yl=.65,v=40.),(1.25,)),('closed v=-40',dict(yl=.65,v=-40.),(1.25,)),('closed v=-40 key0',dict(yl=.65,v=-40.,key=0),(1.25,))):
        c=Col(48,**kw); rng=np.random.default_rng(1); u=c.u0.copy(); u[1]+=5e-3*rng.standard_normal(48)*u[S3].sum(0)
        for dt in dts:
            i={}; a=c.code_step(u,dt); t=time.time(); b=c.step(u,dt,'code',i); t=time.time()-t
            print(f"\nRES {lab} dt {dt}: bal {getattr(c,'res',0):.1e}/{getattr(c,'nbal',0)} |model-code|/|change| rows dry,m,E,He,H2O {np.array2string((abs(a-b).max(1)/abs(a-u).max(1))[[0,1,4,5,6]],precision=1)}, change dT {abs(c.dT(a)-c.dT(u)).max():.2e} K, mass {i['mchk']:.1e}, face closure {c.close:.1e}, {t:.2f}s redo {c.redo}",flush=True)
