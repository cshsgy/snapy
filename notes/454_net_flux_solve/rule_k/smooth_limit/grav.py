"""Case G of RULE5 (reported, not scored). argv: nproc"""
from smooth import *
import math
from concurrent.futures import ProcessPoolExecutor
g=-10.; V=-.1; T=1100.; pr=bump(.05,.6,8000.,0.)
class Gr(Sm):
    def __init__(s,n,sch,ct,um,dt):
        two.DZ=LEN/n
        def ed(c):
            for d in ('vertical','horizontal'):
                if ct: c['dynamics']['reconstruct'][d].update({'consistent-temperature':True,'consistent-temperature-umin':um})
            c['boundary-condition']['external'].update({'x1-inner':'custom','x1-outer':'custom'})
        two.Mesh2.__init__(s,.05,.05,g=g,dt=dt,key=0,filt=False,nc=1,cfl=.3,v=V,n=n,scheme=1 if sch=='today' else 0,edit=ed)
        s.dg={}; s.sch=sch; s.prof=pr; s.V=V; s.k=0; s.t=0.; s.z=(np.arange(-NG,n+NG)+.5)*two.DZ; w=Sm.exact(s,0.); s.Rg=Rg=R[0]*(1-w[5,0]-w[6,0])+R[1]*w[5,0]+R[2]*w[6,0]; p=1e5*np.exp(np.cumsum(g*two.DZ/(Rg*348.))); w[4,0]=p; w[0,0]=p/(Rg*348.)
        w=snapy.balance_column(torch.from_numpy(w[:,None]),torch.full((n+2*NG,),two.DZ,dtype=torch.float64),-g,rtol=1e-13,max_iter=8000)[0][:,0].numpy().copy()
        f=1e5/math.sqrt(w[4,0,NG-1]*w[4,0,NG]); w[4]*=f; w[0]*=f; w[1]=V; s.W0=w; s.u0=s.cons(w[...,NG:-NG])
    def full(s,u):
        r,rho,v,TT,p=s.prim(u); W=np.concatenate((rho[None],v,p[None],r[1:]/rho)); a=[]
        for gh,inn,Rr in ((slice(0,NG),slice(0,NG),s.Rg[0]),(slice(-NG,None),slice(-NG,None),s.Rg[-1])):
            f=math.exp(-g*V*s.t/(Rr*348.)); B=s.W0[...,NG:-NG][...,inn]; d=W[...,inn]-B; G=s.W0[...,gh].copy()
            for q in(0,4): d[q]=W[q][...,inn]-f*B[q]; G[q]=f*G[q]
            d[1]=-d[1]; a.append(G+d[...,::-1])
        return torch.from_numpy(np.concatenate((a[0],W,a[1]),-1))[:,None]
    def run(s,ns):
        u=s.u0.copy()
        for k in range(ns):
            t0=k*s.dt
            if s.sch=='A':
                b=u
                for (w0,w1,w2),c in zip(RK,(0.,1.,.5)): s.t=t0+c*s.dt; L,F=s.explicit(b); b=w0*u+w1*b+w2*solveA(s,b,L,F,w2*s.dt)
                u=b
            else:
                if k==0: s.S=s.load(u)
                S=s.S; H=S[0]['hydro_u']; s.m.set_cycle(k+1)
                for q,c in enumerate((1.,.5,1.)): s.m.forward(S,s.dt,q); s.t=t0+c*s.dt; x=s.eos.compute('W->U',(s.full(H[s.sl][:,0].numpy().copy()),)); H[...,:NG]=x[...,:NG]; H[...,-NG:]=x[...,-NG:]
                assert not s.m.check_redo(S); u=H[s.sl][:,0].numpy().copy()
        return u
def go(a):
    n,sch,ct,um,div=a
    try:
        s=Gr(n,sch,ct,um,110./div); q0=s.prim(s.u0); u=s.run(10*div); q=s.prim(u); print('limit acts',a,s.dg.get('lim_solves',0),flush=True); return np.stack((q[1][0]-q0[1][0],q[0][2,0]/q[1][0]-q0[0][2,0]/q0[1][0],q[3][0]-q0[3][0]))
    except Exception as e: return str(e)[:90]
if __name__=='__main__':
    NS=(48,96,192,384,768); C=[('A',1,0.),('A',1,.01),('A',0,0.)]; J=[(n,*c,d) for c in C for d in(1,4) for n in NS]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex: r=dict(zip(J,ex.map(go,J)))
    for c in C:
        for d in(1,4):
            e=[]
            for a,b in zip(NS,NS[1:]):
                x,y=r[(a,*c,d)],r[(b,*c,d)]
                if isinstance(x,str) or isinstance(y,str): e.append([np.nan]*3); print(x if isinstance(x,str) else y); continue
                y=y.reshape(3,a,2).mean(-1); m=abs((np.arange(a)+.5)*LEN/a-LEN/2)<=32000; e.append(abs(x-y)[:,m].mean(1))
            e=np.array(e); print('G',c,'step',110/d,'|',' ; '.join(q+' '+' '.join('%.2e'%v for v in e[:,i])+' ord '+' '.join('%.2f'%o for o in np.log2(e[:-1,i]/e[1:,i])) for i,q in enumerate(('rho','y','T'))),'| Tmax768 %.3g'%(abs(r[(768,*c,d)][2]).max() if not isinstance(r[(768,*c,d)],str) else 0))
