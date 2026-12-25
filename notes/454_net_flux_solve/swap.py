"""Task 2: which explicit input makes the current solve fail with the closure. argv: nproc scheme seed what[,what..]
what: letters taken from the closure-on explicit stage: r (density of the mass flux), s (its face speed), y, h (enthalpy per mass), p (momentum increment); 'off' = none, 'all'."""
from clos import *
from concurrent.futures import ProcessPoolExecutor
class Mix:
    def __init__(m,what,dt=110.,wind=.1,g=-10.):
        m.a=Mesh3(dt=dt,ct=0,wind=-wind,g=g); m.b=Mesh3(dt=dt,ct=1,wind=-wind,g=g); m.w=what; m.chk=0.; m.e0=m.a.explicit; m.a.explicit=m.explicit; m.log=[]
    def explicit(m,u):
        s=m.a; L0,F0=m.e0(u); f0=s.face(); L1,F1=m.b.explicit(u); f1=m.b.face(); dv=lambda q:(q[...,:-1]-q[...,1:])/DZ; I=slice(1,-1)
        def parts(F,f):
            a=F[S3][...,I]; A=a.sum(0); Af=np.where(A==0,1e-300,A); d=np.where(A>0,f[0,0][1:-1],f[1,0][1:-1]); return A,a/Af,F[4][...,I]/Af,d
        A0,y0,h0,r0=parts(F0,f0); A1,y1,h1,r1=parts(F1,f1); w=m.w
        S0,S1=A0/r0,A1/r1; A=(r1 if 'r' in w else r0)*(S1 if 's' in w else S0)
        if 'r' in w and 's' not in w: A=np.where((S0>0)==(S1>0),A,A0)
        y=y1 if 'y' in w else y0; h=h1 if 'h' in w else h0; F=F0.copy(); F[S3]=0; F[S3[0]][...,I]=y[0]*A; F[S3[1]][...,I]=y[1]*A; F[S3[2]][...,I]=y[2]*A; F[4]=F0[4].copy(); F[4][...,I]=h*A
        L=L0.copy(); d=F-F0; L[S3]=L0[S3]+dv(d[S3]); dA=d[S3].sum(0); dr=dv(dA); L[4]=L0[4]+dv(d[4])+s.g*.5*(dA[...,:-1]+dA[...,1:])+dr@s.W.T
        if 'p' in w: L[1]=L1[1]
        if set('rsyhp')<=set(w): m.chk=max(m.chk,max(abs((L-L1)[q]).max()/abs(L1[q]).max() for q in (0,1,4,5,6)))
        m.log.append((A0,A1,r0,r1,y0[2],y1[2],h0,h1)); return L,F
def job(q):
    sch,sd,w=q; m=Mix({'off':'','all':'rsyhp'}.get(w,w)); s=m.a; u=s.start(sd); h=[]; M=slice(176,208)
    for k in range(20): u=s.step(u,sch); T=s.prim(u)[3][0]-348.; h.append(abs(T[M]).max())
    return f'\nRES swap {sch} seed {sd} from closure-on: {w:5s} peak {max(h):.3f} end {h[-1]:.3f} K; first steps '+' '.join('%.2f'%x for x in h[:5])+(f'; rebuilt increments vs closure-on {m.chk:.0e}' if m.chk else '')
if __name__=='__main__':
    J=[(sys.argv[2],int(sys.argv[3]),w) for w in sys.argv[4].split(',')]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for r in ex.map(job,J): print(r,flush=True)
