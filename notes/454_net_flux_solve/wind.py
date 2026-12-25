"""Contact or uniform gas in a lasting wind, driver-filled x1 ends of sustained-wind-setup.md. argv: nproc file-of-jobs; job = scheme:ct:gate:wind:dt:seed:ylo:yhi ; scheme on|C|A|B1c"""
from two import *
import two, math, json
from concurrent.futures import ProcessPoolExecutor
NG=3; NL=48; NC=8; CST=(1.,.5,1.)
class Wind(Mesh2):
    def __init__(s,sch,ct,um,wd,dt,sd,yl,yu,g=-10.):
        def ed(c):
            for d in ('vertical','horizontal'):
                if ct: c['dynamics']['reconstruct'][d].update({'consistent-temperature':True,'consistent-temperature-umin':um})
            c['boundary-condition']['external'].update({'x1-inner':'custom','x1-outer':'custom'})
        super().__init__(yl,yu,g=g,dt=dt,key=1,filt=False,nc=NC,cfl=.3,v=-wd,n=NL,dx=8e5,scheme=1,edit=ed); s.V=-wd
        n=NL+2*NG; y=torch.full((n,),yu,dtype=torch.float64); y[:NG+NL//2]=yl; he=(1-y)*(.15*MW[1]/(.85*MW[0]+.15*MW[1])); s.Rg=Rg=(torch.from_numpy(R)*torch.stack((1-he-y,he,y),-1)).sum(-1)
        w=torch.zeros(7,1,1,n,dtype=torch.float64); w[5],w[6]=he,y; p=1e5*torch.exp(torch.cumsum(g*DZ/(Rg*348.),0)); w[4],w[0]=p,p/(Rg*348.)
        w=snapy.balance_column(w,torch.full((n,),DZ,dtype=torch.float64),-g,rtol=1e-13,max_iter=4000)[0]; w[1]=s.V; s.W0=w[:,0].expand(7,NC,n).numpy().copy()
        q=(5e-5*torch.randn((2,1,NC,NL),dtype=torch.float64,generator=torch.Generator().manual_seed(sd))).numpy()[:,0]; x=s.W0[...,NG:-NG].copy(); x[1:3]+=q; s.u0=s.cons(x); s.b0=s.prim(s.cons(s.W0[...,NG:-NG]))
        s.cnt=next(v for k,v in s.b.named_buffers() if k.endswith('recon1.ct_count')); s.cnt.zero_(); s.t=0.
    def w_of(s,u): r,rho,v,T,p=s.prim(u); return np.concatenate((rho[None],v,p[None],r[1:]/rho))
    def full(s,u,t):       # interior + ghosts of the set-up note, periodic halos in x2
        W=s.w_of(u); a=[]
        for gh,inn,r in ((slice(0,NG),slice(0,NG),float(s.Rg[0])),(slice(-NG,None),slice(-NG,None),float(s.Rg[-1]))):
            f=math.exp(-s.g*s.V*t/(r*348.)); B=s.W0[...,NG:-NG][...,inn]; d=W[...,inn]-B; G=s.W0[...,gh].copy()
            for q in (0,4): d[q]=W[q][...,inn]-f*B[q]; G[q]=f*G[q]
            d[1]=-d[1]; a.append(G+d[...,::-1])
        X=np.concatenate((a[0],W,a[1]),-1); return torch.from_numpy(np.concatenate((X[:,-NG:],X,X[:,:NG]),1))[:,None]
    def load(s,u): return s.m.initialize([{'hydro_w':s.full(u,s.t)}])[0]
    def advance(s,u,sch,t0):
        if sch!='on':
            b=u
            for (w0,w1,w2),c in zip(RK,(0.,1.,.5)): s.t=t0+c*s.dt; b=w0*u+w1*b+w2*s.stage(b,w2*s.dt,sch,'net')
            return b,0
        S=s.S; H=S[0]['hydro_u']; s.k+=1; s.m.set_cycle(s.k)
        for q in range(3):
            s.m.forward(S,s.dt,q); x=s.eos.compute('W->U',(s.full(H[s.sl][:,0].numpy().copy(),t0+CST[q]*s.dt),)); H[...,:NG]=x[...,:NG]; H[...,-NG:]=x[...,-NG:]
        return H[s.sl][:,0].numpy().copy(),int(s.m.check_redo(S))
def job(a):
    p=a.split(':'); sch,ct,um=p[0],int(p[1]),float(p[2]); wd,dt=float(p[3]),float(p[4]); sd=int(p[5]); yl,yu=map(float,p[6:8]); s=Wind(sch,ct,um,wd,dt,sd,yl,yu); u=s.u0.copy(); ns=math.ceil((5000. if wd==.1 else 25000.)/dt-1e-9); o=[]; st='ok'; s.k=0
    if sch=='on': s.S=s.load(u)
    for k in range(ns):
        s.cnt.zero_()
        try: u,rd=s.advance(u,sch,k*dt)
        except Exception as e: st='error: '+str(e)[:80]; break
        q=s.prim(u); T=q[3]-348.; v=q[2][0]
        if rd or not np.isfinite(T).all() or (q[0].sum(0)<=0).any() or (q[3]<=0).any(): st='rejected or not finite at step %d'%(k+1); break
        i=int(round(NL//2+(k+1)*dt*s.V/DZ)); nr=v[:,i-4:i+4]; o.append((abs(T[:,i-16:i+16]).max(),abs(T).max(),nr.mean(),int(s.cnt[1]),int(s.cnt[2])))
    z=np.array(o) if o else np.zeros((1,5)); act=z[:,3 if ct else 4]; W=z[:,2]; V=s.V
    return json.dumps(dict(job=a,status=st,steps=len(o),of=ns,peak=z[:,0].max(),end=z[-1,0],peak_all=z[:,1].max(),wind_mean=W.mean(),wind_min=W.min(),wind_max=W.max(),in20=float((abs(W-V)<=.2*abs(V)).mean()),act_steps=float((act>0).mean()),act_last10=bool((act[-10:]>0).all()),act_min=int(act.min()),act_max=int(act.max()),stat=s.stat))
if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for r in ex.map(job,open(sys.argv[2]).read().split()): print(r,flush=True)
