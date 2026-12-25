"""Column model of two.py on snapy with Sihe's closure (cshsgy/snapy 27ee739d + diag3.patch). ct: 0 off, 1 on (vertical and horizontal); umin: gate."""
from two import *
import two
class Mesh3(Mesh2):
    def __init__(s,yl=.8,yu=.05,g=-10.,dt=110.,ct=0,umin=.01,wind=0.,n=384,scheme=1,key=1,sihe=True):
        def ed(c):
            for d in ('vertical','horizontal'):
                if ct: c['dynamics']['reconstruct'][d].update({'consistent-temperature':True,'consistent-temperature-umin':umin})
        super().__init__(yl,yu,g=g,dt=dt,key=key,filt=False,nc=1,cfl=.3,v=wind,n=n,scheme=scheme,edit=ed); s.ct=ct; s.wind=wind
        if sihe:      # Sihe's column(): analytic first guess, tight balance
            w=torch.zeros(7,1,1,n,dtype=torch.float64); w[6]=yu; w[6,...,:n//2]=yl; w[5]=(1-w[6])*(.15*MW[1]/(.85*MW[0]+.15*MW[1])); Rg=(torch.from_numpy(R)*torch.stack((1-w[5]-w[6],w[5],w[6]),-1)).sum(-1)[0,0]
            w[4]=1e5; w[0]=w[4]/(Rg*348.)
            if g:
                p=1e5*torch.exp(torch.cumsum(g*DZ/(Rg*348.),0)); w[4,0,0]=p; w[0,0,0]=p/(Rg*348.)
                w=snapy.balance_column(w,torch.full((n,),DZ,dtype=torch.float64),-g,rtol=1e-13,max_iter=2000)[0]
            w[1]=wind; s.u0=s.cons(w[:,0].numpy().copy()); s.b0=s.prim(s.u0)
        s.cnt=next(v for k,v in s.b.named_buffers() if k.endswith('recon1.ct_count')); s.cnt.zero_()
    def start(s,seed,amp=5e-5,kind='pm'):       # noise: 'pm' uniform in +-amp, 'normal'
        g=torch.Generator().manual_seed(seed); n=s.u0.shape[-1]; q=(2*torch.rand(n,dtype=torch.float64,generator=g)-1 if kind=='pm' else torch.randn(n,dtype=torch.float64,generator=g)).numpy()*amp
        r,rho,v,T,p=s.prim(s.u0); v=v.copy(); v[0,0]+=q; return s.cons(np.concatenate((rho[None],v,p[None],r[1:]/rho)))
    def face(s):       # (2,7,N+1): lower and upper state at each interior-owned face
        _,k,j,i=s.sl; return dict(s.b.named_buffers())['hydro.diag_face'][:,:,k,j,i.start:i.stop+1][:,:,0,0].numpy().copy()
