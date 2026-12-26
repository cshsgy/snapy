"""Kernel tests of the one-pass limit on the net flux; criteria in criteria_kernel.md. INST and TESTS as in README.md, and g++. About 10 s.
Calls Mesh2.limit (../two.py) and NCol.limit (../netflux.py), and the source lines of the limit in ../bench.cpp, copied out unchanged and compiled in a small frame."""
import os,sys,re,subprocess,tempfile,hashlib
from types import SimpleNamespace as NS
H=os.path.dirname(os.path.abspath(__file__)); UP=os.path.join(H,'..'); sys.path.insert(0,UP)
import numpy as np, two, netflux
HS,DZ,S3=two.HS,two.DZ,two.S3; EPS=1e-14; REL=1e-13; bad=[]
sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()
for f in('../two.py','../netflux.py','../bench.cpp','criteria_kernel.md'): print(sha(os.path.join(H,f)),f)
# --- the lines of bench.cpp
src=open(os.path.join(UP,'bench.cpp')).read(); i=src.index('   if(lim){ bool any=false;'); j=src.index('   double pr[7]={0};'); body=src[i:j]
print('bench.cpp: lines %d to %d used'%(src[:i].count('\n')+1,src[:j].count('\n')))
frame='''#include <vector>
#include <cstdio>
#include <algorithm>
using D=std::vector<double>;
int main(int c,char**v){ FILE*f=fopen(v[1],"rb"),*o=fopen(v[2],"wb"); int nc,n; double dz; D H(3); fread(&nc,4,1,f); fread(&n,4,1,f); fread(&dz,8,1,f); fread(H.data(),8,3,f); bool lim=true,trial=false; int r=0;
 for(int k=0;k<nc;++k){ D rho(n),y(3*n),T(n),u(n),L(7*n),F(7*(n+1)),Fn(3*(n-1)),Fx(n-1),Gn(n-1),W1(n-1,0.),th(3*n,1.); int nlim=0; for(D*q:{&rho,&y,&T,&u,&L,&F,&Fn,&Fx,&Gn}) fread(q->data(),8,q->size(),f);
'''+body+'''
  for(D*q:{&Fn,&Fx,&Gn,&W1}) fwrite(q->data(),8,q->size(),o); double z=nlim; fwrite(&z,8,1,o); } fclose(o); }'''
tmp=tempfile.TemporaryDirectory(); exe=os.path.join(tmp.name,'k'); cc=os.path.join(tmp.name,'k.cpp'); open(cc,'w').write(frame); subprocess.run(['g++','-O2','-w','-o',exe,cc],check=True)
# --- one call for all: contents c (3,nc,n), explicit transfers a, transfers Fn, total F, heat G, T, v. Returns Fn',F',G',withheld momentum, counters
dv=lambda q:np.concatenate((q,0*q[...,:1]),-1)/DZ-np.concatenate((0*q[...,:1],q),-1)/DZ
def call(k,c,a,Fn,F,G,T,v,dg=True):
    rho=c.sum(0); nc,n=rho.shape; u=np.zeros((7,nc,n)); u[S3]=c; L=np.zeros_like(u); L[S3]=-dv(a)
    if k=='two.py': s=NS(dg={} if dg else None); r=two.Mesh2.limit(s,u,L,a,Fn.copy(),F.copy(),G.copy(),T,v,rho,dv); return r[0],r[1],r[2],r[3]+0*F,s.dg
    if k=='netflux.py':
        R=[]; m=0
        for q in range(nc): s=NS(dz=DZ); R.append(netflux.NCol.limit(s,(u[S3]+L[S3]+dv(a))[:,q],Fn[:,q].copy(),F[q].copy(),G[q].copy(),T[q],v[q])); m+=s.nlim
        return np.stack([x[0] for x in R],1),*(np.stack([x[i] for x in R]) for i in(1,2,3)),{'nlim':m}
    fi,fo=os.path.join(tmp.name,'i'),os.path.join(tmp.name,'o')
    with open(fi,'wb') as f:
        np.array([nc,n],np.int32).tofile(f); np.r_[DZ,HS].tofile(f); X=np.zeros((7,nc,n+1)); X[S3,:,1:-1]=a
        for q in range(nc):
            for z in(rho[q],c[:,q]/rho[q],T[q],v[q],L[:,q],X[:,q],Fn[:,q],F[q],G[q]): np.ascontiguousarray(z).tofile(f)
    subprocess.run([exe,fi,fo],check=True); o=np.fromfile(fo).reshape(nc,-1); m=n-1; return np.moveaxis(o[:,:3*m].reshape(nc,3,m),1,0),o[:,3*m:4*m],o[:,4*m:5*m],o[:,5*m:6*m],{'nlim':int(o[:,-1].sum())}
def say(case,k,exp,got,ok):
    print('%-9s| %-10s| %-46s| %-74s| %s'%(case,k,exp,got,'reported' if ok is None else 'pass' if ok else 'FAIL'))
    if ok is False: bad.append((case,k))
print('\n%-9s| %-10s| %-46s| %-74s| %s'%('case','kernel','expected','measured','result'))
KS=('two.py','netflux.py','bench.cpp')
def three(mid,lo,hi,gas,ex):
    c=np.ones((3,1,3)); c[gas,0,1]=mid; Fn=np.zeros((3,1,2)); Fn[gas,0]=lo*DZ,hi*DZ; T=np.array([[350.,348.,346.]]); v=np.array([[1.,-2.,3.]]); up=Fn<=0; h=HS[:,None,None]*T+.5*v*v
    a=np.zeros_like(Fn) if not ex else np.array([[[.11,-.07]],[[.02,.05]],[[-.03,.04]]])*DZ; return c,a,Fn,Fn.sum(0),(Fn*np.where(up,h[...,1:],h[...,:-1])).sum(0),T,v
def a_line(case,k,Fk,exp,th):       # worst of the six set-ups
    e=0; g=None
    for gas in range(3):
        for ex in(0,1):
            p=three(.5,-.3,.3,gas,ex); f=Fk(p); w=(p[0]-dv(f))[gas,0]; t=f[gas,0,1]/(.3*DZ); d=w-np.array([1,.5,1]); q=max(abs(d[0]-exp[0]),abs(w[1]-exp[1]),abs(d[2]-exp[0]),abs(d.sum()),abs(t-th)); oth=abs(np.delete(f,gas,0)).max(); q=max(q,oth)
            if g is None or q>e: g=(w[1],d[0],d[2],t,d.sum())
            e=max(e,q)
    say(case,k,'middle %g, outer +%g, theta %.6f, total 0'%(exp[1],exp[0],th),'middle %.3g, outer %+.15g %+.15g, theta %.6f, total %.1e; worst %.1e'%(*g,e),e<=EPS)
a_line('a, off','none',lambda p:p[2],(.3,-.1),1.)
for k in KS: a_line('a, on',k,lambda p:call(k,*p)[0],(.25,0.),5/6)
for k in KS:
    p=three(-.01,-.3,.3,2,0); f,F,G,W,d=call(k,*p); w=(p[0]-dv(f))[2,0,1]; q=.01/p[0].sum(0)[0,1]; cnt=abs(d['lim_negQ']-q)<=EPS and d['lim_cells']==1 if k=='two.py' else d['nlim']==1
    say('b1',k,'transfers 0, middle -0.01, flagged','transfers %g %g, middle %g, %s'%(*f[2,0],w,'lim_negQ %.6g (0.01/rho %.6g), lim_cells %d'%(d['lim_negQ'],q,d['lim_cells']) if k=='two.py' else 'nlim %d'%d['nlim']),bool((f==0).all() and (F==0).all() and (G==0).all() and w==-.01 and cnt))
    p=three(-.01,.005,0.,2,0); f,F,G,W,d=call(k,*p); same=bool((f==p[2]).all() and (F==p[3]).all() and (G==p[4]).all())
    if k=='two.py': say('b2',k,'transfers unchanged, flagged','unchanged %s, lim_negQ %.6g, lim_solves %d'%(same,d['lim_negQ'],d['lim_solves']),same and abs(d['lim_negQ']-q)<=EPS)
    else: say('b2',k,'transfers unchanged; no counter for this','unchanged %s, nlim %d'%(same,d['nlim']),same if not same else None)
f=[call('two.py',*three(-.01,-.3,.3,2,0),dg=g) for g in(True,False)]; print('two.py without a recorder (dg None): same transfers %s, nothing is counted'%all((x==y).all() for x,y in zip(f[0][:4],f[1][:4])))
# --- random columns
g=np.random.default_rng(454); nc,n=500,40; c=g.uniform(0,1,(3,nc,n))*10**g.uniform(-6,0,(3,nc,n)); a=g.normal(0,.2,(3,nc,n-1))*DZ; Fn=g.normal(0,.3,(3,nc,n-1))*DZ*10**g.uniform(-3,0,(3,nc,n-1)); F=Fn.sum(0)
T=g.uniform(150,600,(nc,n)); v=g.normal(0,30,(nc,n)); G=F*g.uniform(5e5,5e6,F.shape); P=g.normal(0,30,F.shape)*F; E0=c.sum(0)*g.uniform(1e6,4e6,(nc,n)); M0=c.sum(0)*v; keep=None
up=Fn<=0; don=lambda q:np.where(up,q[...,1:],q[...,:-1]); hd=don(HS[:,None,None]*T+.5*v*v); vd=don(np.broadcast_to(v,c.shape)); ts=lambda q0,q1:(abs((q1-q0).sum(-1))/(abs(q0).sum(-1)+abs(q1).sum(-1))).max()
for k in KS:
    f,F1,G1,W1,d=call(k,c,a,Fn,F,G,T,v); Wn=Fn-f; e1=abs((G-G1)-(Wn*hd).sum(0)).max()/abs(G).max(); e2=abs(W1-(Wn*vd).sum(0)).max()/abs(P).max(); act=int((abs(Wn)>0).any((0,2)).sum())
    say('c1',k,'donor heat and momentum, 1e-13','energy %.1e, momentum %.1e; limit acts in %d of %d columns'%(e1,e2,act,nc),e1<=REL and e2<=REL and act==nc)
    x,y=ts(E0,E0-dv(G1)),ts(M0,M0-dv(P)+dv(W1)); say('c2',k,'column energy and momentum, 1e-13','energy %.1e, momentum %.1e'%(x,y),x<=REL and y<=REL)
    Gd=(Fn*hd).sum(0); r=call(k,c,a,Fn,F,Gd,T,v); x=abs(r[2]-(r[0]*hd).sum(0)).max()/abs(Gd).max(); say('c3',k,'donor-cell face state: 0 left, 1e-13','%.1e'%x,x<=REL)
    x=abs(f.sum(0)-F1).max()/abs(F).max(); say('d1',k,"sum of F_n' = F', 1e-13",'%.1e'%x,x<=REL)
    r=call(k,c,a,Fn,1.05*F,G,T,v); x=abs((r[1]-r[0].sum(0))-.05*F).max()/abs(F).max(); say('d2',k,'5 % mismatch comes out unchanged, 1e-13','%.1e; largest mismatch %.3g of the largest F'%(x,abs(r[1]-r[0].sum(0)).max()/abs(F).max()),x<=REL)
    w=c-dv(f); x=ts(c,w); keep=keep or (f,F1,G1,W1); y=max(abs(p-q).max()/abs(q).max() for p,q in zip((f,F1,G1,W1),keep)); say('e',k,'lowest >= -1e-14, totals and agreement 1e-13','lowest %.1e (limit off %.2g), totals %.1e, against two.py %.1e'%(w.min(),(c-dv(Fn)).min(),x,y),w.min()>=-EPS and x<=REL and y<=REL)
print('\nRESULT:','ALL SCORED CASES PASS' if not bad else 'FAILED: %s'%bad); sys.exit(bool(bad))
