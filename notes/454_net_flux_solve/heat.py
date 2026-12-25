"""Task 2: what enters the current solve at the contact and what it adds. First stage of each step, 0.80/0.05, 0.1 m/s, 110 s, seed 1. Heat error of a transfer = enthalpy moved minus that of the same species at 348 K, J/m2."""
from clos import *
S={}
for ct in(0,1):
    s=Mesh3(dt=110.,ct=ct,wind=-.1); u=s.start(1); S[ct]=s
    for k in range(6):
        L,F1=s.explicit(u); f=s.face(); s.solve(u,L,F1,110.,'C',1); A,a,GA,F,Fn,G=[q[...,:] for q in s.rec]; hs=348.*HS[:,None,None]
        ee=(GA-(hs*a).sum(0))[0]; ei=(G-GA-(hs*(Fn-a)).sum(0))[0]; T=lambda x:x[4]/(x[0]*(R[0]*(1-x[5]-x[6])+R[1]*x[5]+R[2]*x[6])); q=s.prim(u)
        print(f'\nRES closure {ct} step {k+1}: cell T-348 around the contact {np.round(q[3][0,188:196]-348,2)}')
        for j in range(188,195):
            d=1 if A[0,j]<=0 else 0; x=f[d][:,j+1]; o=f[1-d][:,j+1]; B=F[0,j]-A[0,j]
            if abs(A[0,j])+abs(B)>1e-4: print(f'RES   face {j-191:+d}: donor {"above" if d else "below"}, rho {x[0]:.5f} y {x[6]:.4f} T {T(x):.1f} K v {x[1]:.4f} (other side rho {o[0]:.5f} T {T(o):.1f}); H {GA[0,j]/A[0,j]:.4e}; explicit A {A[0,j]:+.3f} implicit {B:+.3f} net {F[0,j]:+.3f} kg/m2; heat error explicit {ee[j]/1e3:+.1f} implicit {ei[j]/1e3:+.1f} sum {(ee+ei)[j]/1e3:+.1f} kJ/m2')
        u=s.step(u,'C')
