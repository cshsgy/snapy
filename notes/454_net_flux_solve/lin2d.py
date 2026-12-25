"""Filter on, 8 columns, key in the first solve: Euler identity M(d) d = H(d) along the orbit and leading eigenvalue. argv as contact_growth_clamp.py"""
exec(open('cgc.py').read().split("rest = load(A, u0)")[0])
import scipy.sparse.linalg as sl_
def Phi(d): q=load(A,u0+d); A.step(q,1); return q[0]["hydro_u"][A.sl].clone()-u0
base=Phi(torch.zeros_like(u0)); H=lambda d:Phi(d)-base
d=torch.zeros_like(u0); gen=torch.Generator().manual_seed(seed); d[1:3]=5e-5*torch.randn(d[1:3].shape,dtype=d.dtype,generator=gen)*u0[R3].sum(0); d*=AMP/norm(u0+d); g=[]; gl=[]; de=[]
for n in range(ns):
    x=H(d); f=norm(u0+x)/AMP; g.append(f)
    if n>=ns-last and n%4==0:
        r=.002; m=(H(d*(1+r))-H(d*(1-r)))/(2*r); gl.append(norm(u0+m)/AMP); de.append((f,norm(u0+m-x)/AMP/f))
    d=x*AMP/norm(u0+x)
ee=np.array([b for a,b in de]); sc=torch.stack([u0[R3].sum(0)/348]+[u0[R3].sum(0)/.348]*3+[u0[4]/348]+[u0[R3].sum(0)/348]*(u0.shape[0]-5)); h=1e-3*AMP
keep=[0,1,2,4,5,6]
def mv(v):
    q=torch.zeros_like(u0); q[keep]=torch.from_numpy(np.asarray(v,float).reshape(q[keep].shape)); q=q*sc*h; return ((H(d+q)-H(d-q))/(2*h)/sc)[keep].numpy().reshape(-1)
nn=u0[keep].numel(); 
try: w=sl_.eigs(sl_.LinearOperator((nn,nn),matvec=mv,dtype=float),k=2,ncv=14,maxiter=3,tol=1e-3,return_eigenvectors=False)
except Exception as ex: w=getattr(ex,'eigenvalues',np.array([]))
print(f'\nRES filter on dt {dt:g} seed {seed}: G {math.exp(np.mean(np.log(g[-last:]))):.4f} | Euler defect median {np.median(ee):.1e} 90% {np.quantile(ee,.9):.1e} | eig {np.array2string(w,precision=3)}')
