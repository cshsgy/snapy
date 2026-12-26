"""Size of the heat left over where the limit on the net flux acts (PART2.md, section 2). Reads only: the solve, the rule and the limit are untouched.
Repeats every rule K run of records/ in which the limit acted (38 runs) and writes two files: the usual output, for same.py, and the leftover.
argv: nproc usual.jl leftover.jl [text a job name must contain]; needs INST and TESTS as in README.md. The environment is set here.

Leftover heat of a face, J/m2 per solve:  Q = G' - sum_n F_n' h_n,  h_n = cp_n T* + w_f^2/2,  T* = (H_f - w_f^2/2)/sum_n cp_n y_n,f,
with G', F_n' as the limit returns them and H_f, y_n,f as the solve used them. On faces with reconstructed heat T* is the reconstructed T_f.
The same number without cancellation is q = sum_n w_n [cp_n (T* - T_d) + (w_f^2 - w_d^2)/2], w_n the withheld transfer; q is what is reported, and
|Q - q| is checked against the rounding of G. 'formula' is q with the reconstructed T_f on every face.
Cell effect of a solve: dT = -(q_up - q_lo)/dz / sum_n cv_n rho_n, rho_n after that solve; relative: dT/T. Over a run: the solves that enter the state
are weighted as in the Runge-Kutta step (1/6, 1/6, 2/3), divided by the heat capacity after the step, and summed in each cell, with sign and as |dT|."""
import os,sys,json
os.environ.update(RULE='K',LIM='1',CT='1',YU='0')
from two import *
import two,cases,filt2d,fpart
from concurrent.futures import ProcessPoolExecutor
M=two.Mesh2; HS=two.HS; CV=two.CV; o_={k:getattr(M,k) for k in('keep_faces','pick','limit','solve','stage','step')}; last=[None]
def keep_faces(s):
    o_['keep_faces'](s); q=dict(s.b.named_buffers())['hydro.diag_face']; _,k,j,i=s.sl; f=q[:,:,k,j,i.start+1:i.stop][:,:,0].numpy(); s.wf_=f[:,1].copy(); s.Tf_=f[:,4]/(f[:,0]*np.einsum('n,sn...->s...',two.R,s.yr))
def pick(s,dn,same,yf,Hf): r=o_['pick'](s,dn,same,yf,Hf); s.p_=(dn.copy(),same.copy(),r[0].copy(),r[1].copy()); return r
def limit(s,u,L,a,Fn,F,G,T,v,rho,dv): r=o_['limit'](s,u,L,a,Fn,F,G,T,v,rho,dv); s.l_=(Fn.copy(),G.copy(),r[0],r[2],T,v,rho); return r
def solve(s,u,L,F1,h,scheme,key):
    s.l_=None; X=o_['solve'](s,u,L,F1,h,scheme,key); nc=u.shape[1]; s.q_=np.zeros((nc,two.N))
    Fn,G,F2,G2,T,v,rho=s.l_; W=Fn-F2
    if not (W!=0).any(): return X
    dn,same,yf,Hf=s.p_; up=Fn<=0; d=lambda q:np.where(up,q[...,1:],q[...,:-1]); wf=np.where(dn,s.wf_[1],s.wf_[0]); Tf=np.where(dn,s.Tf_[1],s.Tf_[0]); c=HS[:,None,None]
    Ts=(Hf-.5*wf**2)/np.tensordot(HS,yf,1); kin=.5*(wf**2-d(np.broadcast_to(v,(3,)+v.shape))**2); Td=d(np.broadcast_to(T,(3,)+T.shape))
    q=(W*(c*(Ts-Td)+kin)).sum(0); qf=(W*(c*(Tf-Td)+kin)).sum(0); Q=G2-(F2*(c*Ts+.5*wf**2)).sum(0)
    scale=abs(G)+(abs(F2)*(c*Ts+.5*wf**2)).sum(0)+(abs(W)*(c*Td)).sum(0); on=(W!=0).any(0); re=on&~same; big=(abs(W).max(0)>1e-14*DZ*np.where(dn,rho[:,1:],rho[:,:-1]))
    z=np.zeros((nc,1)); s.q_=-np.diff(np.concatenate((z,q,z),1),axis=1)/DZ; after=(u+X)[S3]; dT=s.q_/np.tensordot(CV,after,1); Tb=s.prim(u+X)[3]
    D=s.D; mx=lambda k,x:D.__setitem__(k,max(D.get(k,0.),float(x))); ad=lambda k,x:D.__setitem__(k,D.get(k,0)+int(x))
    ad('solves_acted',1); ad('solves_above_roundoff',big.any()); ad('faces',on.sum()); ad('faces_above_roundoff',big.sum()); ad('faces_reconstructed_heat',(big&~same).sum()); ad('faces_explicit_heat',(big&same).sum())
    if abs(q).max()>D.get('q_max_Jm2',0.):
        m=np.unravel_index(abs(q).argmax(),q.shape); D['at_max']=dict(face_heat='explicit' if same[m] else 'reconstructed',withheld_kgm2=W[(slice(None),)+m].tolist(),T_star=float(Ts[m]),T_f=float(Tf[m]),T_donor=float(Td[(0,)+m]),w_f=float(wf[m]),w_donor=float(v[m[0],m[1]+int(dn[m])]),heat_transfer_Jm2=float(G2[m]))
    mx('q_max_Jm2',abs(q).max()); mx('q_max_reconstructed',(abs(q)*~same).max()); mx('q_max_explicit',(abs(q)*same).max()); mx('formula_diff_reconstructed',(abs(qf-q)*~same).max()); mx('formula_diff_explicit',(abs(qf-q)*same).max())
    mx('array_check_over_rounding',(abs(Q-q)/scale).max()/2.2e-16); mx('dT_solve_K',abs(dT).max()); mx('dT_over_T',abs(dT/Tb).max()); mx('withheld_over_density',(abs(W).max(0)/(DZ*np.where(dn,rho[:,1:],rho[:,:-1]))).max()); mx('energy_sum',abs(s.q_.sum(1)).max()*DZ); return X
def stage(s,*a): X=o_['stage'](s,*a); s.acc_+=(1/6,1/6,2/3)[s.k_]*s.q_; s.k_+=1; return X
def step(s,u,*a):
    if not hasattr(s,'D'): s.D={}; s.sum_=0.; s.abs_=0.; last[0]=s
    s.acc_=np.zeros((u.shape[1],two.N)); s.k_=0; b=o_['step'](s,u,*a); dT=s.acc_/np.tensordot(CV,b[S3],1); s.sum_=s.sum_+dT; s.abs_=s.abs_+abs(dT)
    s.D['dT_step_K']=max(s.D.get('dT_step_K',0.),float(abs(dT).max())); s.D['dT_run_K']=max(s.D.get('dT_run_K',0.),float(abs(s.sum_).max())); s.D['dT_run_abs_K']=float(s.abs_.max()); return b
for k,f in dict(keep_faces=keep_faces,pick=pick,limit=limit,solve=solve,stage=stage,step=step).items(): setattr(M,k,f)
def run(a):
    k,x=a; last[0]=None; r={'case':cases,'filter':filt2d,'growth':fpart}[k].job(x); return r,json.dumps(dict(set=k,job=x,**last[0].D))
J=[('case',x) for f in('em.txt','ep.txt','dry.txt') for x in open(os.path.join(os.path.dirname(os.path.abspath(__file__)),f)).read().split()]
J+=[('filter',x) for x in('250:1:5','250:2:5','110:1:5','110:2:5')]+[('growth',(.8,-10.,dt,True,1e-4,i)) for dt in(110.,250.) for i in range(12)]
if __name__=='__main__':
    J=[j for j in J if len(sys.argv)<5 or sys.argv[4] in str(j)]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex, open(sys.argv[2],'w') as f, open(sys.argv[3],'w') as g:
        for a,b in ex.map(run,J): f.write(a+'\n'); g.write(b+'\n'); f.flush(); g.flush()
