"""Read-only diagnostic for the faces at the composition jump (neighbouring cells differ by > 1e-3 in mass fraction).
Wraps Mesh2.diag, which runs after the side iteration and whose return value is unused. two.py is not edited.
Per solve and jump face: near-zero branch |A| <= 1e-10 h (Z_L+Z_R); reversed = above the threshold and F against A."""
import numpy as np, two
from two import Mesh2, HS, S3, DZ
_diag, _solve = Mesh2.diag, Mesh2.solve
def solve(s,u,*a,**k): s._u=u; return _solve(s,u,*a,**k)
def diag(s,dn,A,a,GA,F,yf,Hf,y,H,hZ,it,D):
    _diag(s,dn,A,a,GA,F,yf,Hf,y,H,hZ,it,D); g=s.dg
    ad=lambda k,v:g.__setitem__(k,g.get(k,0)+int(v)); mx=lambda k,v:g.__setitem__(k,max(g.get(k,0.),float(v))); mn=lambda k,v:g.__setitem__(k,min(g.get(k,1e99),float(v)))
    j=abs(np.diff(y,axis=-1)).max(0)>1e-3; z=(abs(A)<=1e-10*hZ)&j; opp=(dn!=(A<=0))&j; rv=opp&~z; q=abs(A)/hZ
    ad('j_faces',j.sum()); ad('j_zero',z.sum()); ad('j_rev',rv.sum()); ad('j_zero_opp',(z&opp).sum()); ad('j_solves_zero',z.any()); ad('j_solves_rev',rv.any()); ad('j_exact0',((A==0)&j).sum())
    mx('j_perA_max',(q*j).max()); mn('j_perA_min',np.where(j,q,1e99).min())
    if A.shape[0]==1: g.setdefault('j_log',[]).append([int(j.sum()),int(z.sum()),int(rv.sum()),int((z&opp).sum()),float((q*j).max()),float((abs(F)/hZ*j).max())])
    if s.yr is None: return
    r,rho,v,T,p=s.prim(s._u); c=rho*np.tensordot(HS,y,1); c=np.minimum(c[...,1:],c[...,:-1]); m=np.minimum(rho[...,1:],rho[...,:-1])
    dy=abs(np.where(dn,s.yr[1],s.yr[0])-D(y,dn)).max(0); dH=abs(np.where(dn,s.Hr[1],s.Hr[0])-D(H,dn))      # face value against donor cell, on F's upwind side
    for n,w in (('zero',z),('rev',rv)):       # largest effect of that choice in one solve: mass fraction, and heat as K at constant pressure
        mx('j_%s_dy'%n,(dy*w).max()); mx('j_%s_Fdy'%n,(abs(F)*dy/DZ/m*w).max()); mx('j_%s_FdH_K'%n,(abs(F)*dH/DZ/c*w).max())
def install(): Mesh2.diag=diag; Mesh2.solve=solve
