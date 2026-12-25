from netflux import *
from abl import ed
s=Lin(.9,110.,'N',1,0.,cls=NCol,edit=ed('hllc','dc')); c=s.c; r,rho,v,T,p=s.b; N=48; ga=1+(R@r)/(CV@r); Z=np.sqrt(ga*p*rho); ZL,ZR=Z[:-1],Z[1:]; q=110/500.; A=np.zeros((2*N,2*N))
for f in range(N-1):
    s_=ZL[f]+ZR[f]; S=np.zeros(2*N); P=np.zeros(2*N); S[[f,f+1]]=1/s_,-1/s_; S[[N+f,N+f+1]]=ZL[f]/s_,ZR[f]/s_; P[[f,f+1]]=ZR[f]/s_,ZL[f]/s_; P[[N+f,N+f+1]]=ZL[f]*ZR[f]/s_,-ZL[f]*ZR[f]/s_
    A[f]+=q*ga[f]*p[f]*S; A[f+1]-=q*ga[f+1]*p[f+1]*S; A[N+f]+=q/rho[f]*P; A[N+f+1]-=q/rho[f+1]*P
A[N,0]-=q/rho[0]; A[N,N]+=q*Z[0]/rho[0]; A[2*N-1,N-1]+=q/rho[-1]; A[2*N-1,2*N-1]+=q*Z[-1]/rho[-1]
rng=np.random.default_rng(0); I=np.eye(2*N)
for lab,x in (('p',np.concatenate((1e-3*rng.standard_normal(N),np.zeros(N)))),('v',np.concatenate((np.zeros(N),1e-3*rng.standard_normal(N))))):
    d=s.state(p=x[:N],v=x[N:]); u=s.U+d; a=c.prim(u); z=np.concatenate((a[4]-p,a[2]-v)); L=c.du0(u,110.); i={}
    b=c.prim(u+L); ex=np.concatenate((b[4]-a[4],b[2]-a[2])); e2=-A@z; X=c.implicit(u,L,c.F1.copy(),110.,'N',i); b=c.prim(u+X); im=np.concatenate((b[4]-p,b[2]-v)); i2=np.linalg.solve(I+A,z)
    for k,sl in (('p',slice(0,N)),('v',slice(N,2*N))): print(f'\nRES start {lab}, {k} rows: explicit {abs(ex-e2)[sl].max()/abs(e2[sl]).max():.1e}  implicit {abs(im-i2)[sl].max()/abs(i2[sl]).max():.1e} at cell {abs(im-i2)[sl].argmax()} cyc {i.get("cycle",0)}')
