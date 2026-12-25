"""What the 0.01 m/s gate does: explicit face fluxes of one smeared, balanced contact for uniform winds around the gate."""
from clos import *
s0=Mesh3(dt=110.,ct=0,wind=-.1); u=s0.start(1)
for k in range(4): u=s0.step(u,'A')
r,rho,v,T,p=s0.prim(u); y=r[1:]/rho
w=torch.zeros(7,1,1,384,dtype=torch.float64); w[5:]=torch.from_numpy(y)[:,None]; Rg=np.tensordot(R,r/rho,1); q=1e5*np.exp(np.cumsum(-10*DZ/(Rg*348.),-1)); w[4,0]=torch.from_numpy(q); w[0,0]=torch.from_numpy(q/(Rg*348.)); w=snapy.balance_column(w,torch.full((384,),DZ,dtype=torch.float64),10.,rtol=1e-13,max_iter=2000)[0]
print('\nRES vapour around the contact',np.round(y[1,0,188:196],4))
M=[(n,Mesh3(dt=110.,ct=c,umin=um)) for n,c,um in(('off',0,.01),('on',1,.01),('gate0',1,0.))]
for wd in(.005,.0099,.0101,.02,.1):
    w[1]=-wd; x=s0.cons(w[:,0].numpy().copy()); o=[]
    for n,m in M:
        m.cnt.zero_(); L,F=m.explicit(x); f=m.face(); j=slice(189,194); A=F[S3][...,1:-1].sum(0)[0,j]; h=F[4][...,1:-1][0,j]; a=F[S3][...,1:-1][:,0,j]; g=f[1][:,190:195]; Tf=g[4]/(g[0]*(R[0]*(1-g[5]-g[6])+R[1]*g[5]+R[2]*g[6])); o.append(f'{n}: A {np.round(A,4)} T_face {np.round(Tf,1)}')
    print(f'RES wind {wd}: '+' | '.join(o))
