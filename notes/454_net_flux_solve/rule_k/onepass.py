"""One-pass guarantee of the limit, without snapy: random fluxes and contents, 3 species, closed column of 40 cells, dz=1."""
import numpy as np
g=np.random.default_rng(1); N=40
def lim(Q0,F):
    Q=np.maximum(Q0,0); O=np.zeros_like(Q); O[:,:-1]+=np.maximum(F,0); O[:,1:]+=np.maximum(-F,0)
    th=np.where(O>Q,Q/np.where(O>0,O,1),1.); return np.where(F<=0,th[:,1:],th[:,:-1])*F
def end(Q,F): q=Q.copy(); q[:,:-1]-=F; q[:,1:]+=F; return q
lo=9.; lor=9.; cons=0.; nl=0; w=9.; nr=0; T=20000
for _ in range(T):
    Q=g.random((3,N))*10.**g.uniform(-10,0,(3,N)); Q[g.random((3,N))<.1]=0; F=g.standard_normal((3,N-1))*10.**g.uniform(-6,1,(3,N-1))
    f=lim(Q,F); e=end(Q,f); lo=min(lo,(e/Q.max()).min()); cons=max(cons,abs(e.sum(1)-Q.sum(1)).max()/Q.sum()); nl+=(f!=F).any()
    # same total flux kept: withheld amount given to the other species in proportion to what they carry
    y=g.random((3,N-1)); y/=y.sum(0); M=g.standard_normal(N-1)*10.**g.uniform(-3,-.5,N-1); Fr=y*M; q=g.random((3,N)); q[2]*=1e-3; fr=lim(q,Fr); s=fr.sum(0); k=np.where(s!=0,M/np.where(s!=0,s,1),1.); x=end(q,fr*k).min(); lor=min(lor,x); nr+=x<-1e-12
    # content already negative before the x1 transfer
    Q[0,5]=-1e-3; w=min(w,end(Q,lim(Q,F))[0,5]) if False else w
print('RES chosen limit: %d columns, limited in %d, lowest content after ONE pass %.1e of the largest, conservation %.1e'%(T,nl,lo,cons))
print('RES total flux kept instead: short in %d of %d columns, lowest %.3g'%(nr,T,lor))
# smallest counterexample when the total flux is kept: middle cell, gases A and B
Q=np.array([[1.,.5,1.],[1.,1e-3,1.]]); F=np.array([[-.25,.25],[-.25,.25]]); f=lim(Q,F); k=F.sum(0)/f.sum(0); print('RES counterexample, total kept: cell holds A .5, B .001; asked A .25 and B .25 per face; limited',f[:,1],'rescaled',(f*k)[:,1],'left',end(Q,f*k)[:,1],'; chosen limit leaves',end(Q,f)[:,1])
Q=np.array([[1.,-1e-3,1.]]); F=np.array([[-.1,.1]]); print('RES cell already short (-1e-3) before the x1 transfer: after the limit',end(Q,lim(Q,F))[0,1])
