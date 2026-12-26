"""Rules P, K, B and D on the same cases, limit on, with the bound on the heat left by the limit and the search for shares of opposite sign.
argv: nproc out.jsonl rules(e.g. PKBD) set [text a job must contain]; set = limit | contacts | growth_on | growth_off. INST and TESTS as in README.md.
Reads only: uses the wrappers of leftover.py; the solve is ../two.py. One line per run: the usual output plus
 b_solve_K, b_run_K  bound on the heat left by the limit if all gases' shares have one sign: max_n(w_n/F_n) |E| on faces with explicit heat, E = G - sum_n F_n h_donor,n;
                     the heat itself on faces with reconstructed heat. Both faces of a cell added; run: Runge-Kutta weights
 mis_*               faces that keep the explicit flux's heat and whose species differ from that flux's own (> 1e-10): count, largest cell effect in one solve, K
 neg_<face>          faces where one gas's part of E, e_n = F_n^ h_f,n - F_n h_donor,n, has the sign opposite to E (above 1e-12 of its heat and of E):
                     [faces, all faces of the kind, most negative share, largest |e_n| of opposite sign as K in a cell]. rev, zero: reconstructed heat; exp: explicit heat,
                     F_n^ = F A_n/A (the flux's own species), h_f at the face state; the Riemann pressure work has no owner and is left out of e_n
 worst               the face with the largest bound"""
import os,sys,json
from leftover import *
import leftover,two,cases,filt2d,fpart
o2={k:getattr(M,k) for k in('solve','stage','step')}
def solve(s,u,L,F1,h,scheme,key):
    X=o2['solve'](s,u,L,F1,h,scheme,key); Fn,G,F2,G2,T,v,rho=s.l_; dn,same,yf,Hf=s.p_; c=HS[:,None,None]
    if two.RULE=='B': same=np.zeros_like(same)
    a=F1[S3][...,1:-1]; A=a.sum(0); F=Fn.sum(0); up=Fn<=0; d=lambda q:np.where(up,q[...,1:],q[...,:-1]); hd=d(c*T+.5*v*v); E=G-(Fn*hd).sum(0); W=Fn-F2; ya=a/np.where(A==0,1,A)
    wf=np.where(dn,s.wf_[1],s.wf_[0]); Tf=np.where(dn,s.Tf_[1],s.Tf_[0]); hf=c*Tf+.5*wf**2; C=np.tensordot(CV,(u+X)[S3],1); cell=lambda f:(np.pad(f,((0,0),(0,1)))+np.pad(f,((0,0),(1,0))))/DZ
    x=np.where(W!=0,W/np.where(Fn==0,1,Fn),0.); own=np.where(same,F*ya,Fn); e=own*hf-Fn*hd; b=np.where(same,x.max(0)*abs(E),abs((x*e).sum(0))); s.bq_=cell(b); D=s.D; mx=lambda k,z:D.__setitem__(k,max(D.get(k,0.),float(z)))
    bc=s.bq_/C
    if bc.max()>D.get('b_solve_K',0.):
        i=np.unravel_index(b.argmax(),b.shape); g=(slice(None),)+i
        D['worst']=dict(face=[int(i[1]),int(i[1])+1],stage=s.k_+1,step=getattr(s,'n_',0),heat='explicit' if same[i] else 'reconstructed',F=Fn[g].tolist(),x=x[g].tolist(),y_used=(yf[g]).tolist(),y_explicit=ya[g].tolist(),T_face=float(Tf[i]),T_donor=float(d(np.broadcast_to(T,(3,)+T.shape))[(0,)+i]),E=float(E[i]),E_mismatch=float((F*(ya-yf)*hf).sum(0)[i]) if same[i] else 0.,E_thermal=float((Fn*(hf-hd)).sum(0)[i]),share=(e[g]/E[i]).tolist() if E[i] else None)
    mx('b_solve_K',bc.max()); m=same&(abs(ya-yf).max(0)>1e-10); D['mis_faces']=D.get('mis_faces',0)+int(m.sum()); cap=DZ*np.minimum(C[:,1:],C[:,:-1]); mx('mis_cell_K',(abs((F*(ya-yf)*hf).sum(0))/cap*m).max())
    zero=(abs(A)<=1e-10*h*s.ZS_); rev=~same&~zero&(dn!=(A<=0))
    for k,q in(('rev',rev),('zero',~same&zero),('exp',same)):
        S=e.sum(0); sc=abs(Fn)*hd; bad=(e*S<0)&(abs(e)>1e-12*sc)&(abs(e)>1e-12*abs(S))&(abs(S)>1e-12*sc.sum(0))&q; r=D.setdefault('neg_'+k,[0,0,0.,0.]); r[1]+=int(q.sum())
        if bad.any(): r[0]+=int(bad.any(0).sum()); r[2]=min(r[2],float(np.where(bad,e/np.where(S==0,1,S),0.).min())); r[3]=max(r[3],float((abs(e)*bad/cap).max()))
    return X
pr_=M.prim
def solve_z(s,u,L,F1,h,scheme,key):
    r,rho,v,T,p=pr_(s,u); Z=rho*np.sqrt((1+np.tensordot(two.R,r,1)/np.tensordot(CV,r,1))*p/rho); s.ZS_=Z[...,1:]+Z[...,:-1]; return solve(s,u,L,F1,h,scheme,key)
def stage(s,*a): k=s.k_; X=o2['stage'](s,*a); s.bacc_+=(1/6,1/6,2/3)[k]*s.bq_; return X
def step(s,u,*a):
    if not hasattr(s,'n_'): s.n_=0; s.bsum_=0.
    s.n_+=1; s.bacc_=np.zeros((u.shape[1],two.N)); b=o2['step'](s,u,*a); s.bsum_=s.bsum_+s.bacc_/np.tensordot(CV,b[S3],1); s.D['b_run_K']=float(s.bsum_.max()); return b
for k,f in dict(solve=solve_z,stage=stage,step=step).items(): setattr(M,k,f)
KEEP=('solves_acted','faces_above_roundoff','b_solve_K','b_run_K','mis_faces','mis_cell_K','neg_rev','neg_zero','neg_exp','worst')
def one(a):
    rule,(k,x)=a
    for m in(two,cases,filt2d,fpart): m.RULE=rule
    last_=leftover.last; last_[0]=None; r=json.loads({'case':cases,'filter':filt2d,'growth':fpart}[k].job(x)); r['dg'].pop('j_log',None); D=last_[0].D if last_[0] else {}; return json.dumps(dict(set=k,**r,**{q:D[q] for q in KEEP if q in D}))
H=os.path.dirname(os.path.abspath(__file__)); rd=lambda f:open(os.path.join(H,f)).read().split()
def jobs(n):
    if n=='limit': return J+[('case','nz:.8:.05:5:110:2')]
    if n=='contacts': return [('case',x) for x in dict.fromkeys(rd('jobs.txt')+rd('more.txt')+rd('rest.txt')+rd('nz.txt')) if x[:2] not in('em','ep')]
    f=n=='growth_on'; return [('growth',(yl,-10.,dt,f,1e-4 if f else 1e-3,i)) for dt in(250.,200.,150.,110.) for yl in(.65,.8,.9) for i in range(12)]
if __name__=='__main__':
    t=[(r,j) for j in jobs(sys.argv[4]) for r in sys.argv[3] if len(sys.argv)<6 or sys.argv[5] in str(j)]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex, open(sys.argv[2],'w') as f:
        for r in ex.map(one,t): f.write(r+'\n'); f.flush()
