from netflux import *
from abl import ed
# (a) energy norm against perturbation size, and the exact linear operator
for yl in (.8,.9):
    for amp in (1e-2,1e-3,1e-4,1e-5):
        s=Lin(yl,110.,'N',1,0.,cls=NCol,edit=ed('hllc','dc')); r,rho,v,T,p=s.b; ga=1+(R@r)/(CV@r); w=np.concatenate((1/np.sqrt(2*ga*p),np.sqrt(rho/2))); M=np.zeros((96,96))
        for j in range(96):
            e=np.zeros(96); e[j]=amp; o=[]
            for sg in (1,-1):
                d=s.state(p=sg*e[:48],v=sg*e[48:]); a=s.c.prim(s.U+d); b=s.c.prim(s.phi(s.U+d)); o.append((np.concatenate((b[4],b[2])),np.concatenate((a[4],a[2]))[j]))
            M[:,j]=(o[0][0]-o[1][0])/(o[0][1]-o[1][1])
        print(f'\nRES norm {yl} amp {amp:g} K: centred ||step|| {np.linalg.norm(w[:,None]*M/w[None],2):.9f}')
    Z=np.sqrt(ga*p*rho); N=48; ZL,ZR=Z[:-1],Z[1:]; q=110/500.; A=np.zeros((2*N,2*N))
    for f in range(N-1):
        s_=ZL[f]+ZR[f]; S=np.zeros(2*N); P=np.zeros(2*N); S[[f,f+1]]=1/s_,-1/s_; S[[N+f,N+f+1]]=ZL[f]/s_,ZR[f]/s_; P[[f,f+1]]=ZR[f]/s_,ZL[f]/s_; P[[N+f,N+f+1]]=ZL[f]*ZR[f]/s_,-ZL[f]*ZR[f]/s_
        A[f]+=q*ga[f]*p[f]*S; A[f+1]-=q*ga[f+1]*p[f+1]*S; A[N+f]+=q/rho[f]*P; A[N+f+1]-=q/rho[f+1]*P
    A[N,0]-=q/rho[0]; A[N,N]+=q*Z[0]/rho[0]; A[2*N-1,N-1]+=q/rho[-1]; A[2*N-1,2*N-1]+=q*Z[-1]/rho[-1]
    W=w[:,None]*A/w[None]; I=np.eye(2*N); r1=np.linalg.inv(I+W); r2=.75*(I-r1)+np.linalg.solve(I+W/4,r1); r3=(I-r2)/3+np.linalg.solve(I+2*W/3,r2)
    print(f'RES exact linear {yl}: smallest eigenvalue of sym part {np.linalg.eigvalsh(W+W.T).min():.1e}, ||R(A)|| {np.linalg.norm(r3,2):.12f}, |code step - R(A)| {abs(w[:,None]*M/w[None]-r3).max():.1e}')
# (b) operator with gravity, face by face
for yl in (.8,.05):
    s=Lin(yl,110.,'N',1,-10.,cls=NCol,edit=ed('hllc','dc')); c=s.c; r,rho,v,T,p=s.b; Z=np.sqrt((1+(R@r)/(CV@r))*p*rho); rng=np.random.default_rng(3); c.du0(s.U,1.); F0=c.F1.copy(); o=[]
    for k in range(8):
        d=s.state(p=1e-3*rng.standard_normal(48),v=1e-3*rng.standard_normal(48)); c.du0(s.U+d,1.); A=(c.F1-F0)[S3].sum(0)[1:-1]; a=c.prim(s.U+d); dv,dp=a[2]-v,a[4]-p; ZL,ZR=Z[:-1],Z[1:]; S=(ZL*dv[:-1]+ZR*dv[1:]+dp[:-1]-dp[1:])/(ZL+ZR); o.append(A/(np.where(S>0,rho[:-1],rho[1:])*S)*np.where(S>0,1,1)); 
    o=np.array(o); print(f'RES op g-10 {yl}/.05: code/face-operator ratio, faces 20..27 (contact is 23): min',np.round(o.min(0)[20:28],3),'max',np.round(o.max(0)[20:28],3))
# (c) bandwidth of the system matrix (drho,dm,dp)
