"""Is the growing eigenvector of a visited branch inside its own branch? H(+e), H(-e) against lambda e. Also flips of T' at the contact."""
from lin import *
def job(dt):
    s=Lin(.8,dt,'CODE',1,-10.); B=None
    for l,d in s.starts(12):
        g,h,x,D=s.iterate(d,300,200,keep=True,early=False)
        if B is None or g>B[0]: B=(g,h,x,D)
    D=B[3][-60:]; Tp=np.array([(s.c.prim(s.U+d)[3]-s.b[3])[22:26] for d in D]); V=np.array([(s.c.prim(s.U+d)[2])[22:26] for d in D]); fl=np.mean([(a@b)<0 for a,b in zip(V[:-1],V[1:])]); flT=np.mean([(a@b)<0 for a,b in zip(Tp[:-1],Tp[1:])]); best=[]
    for d in D[-1::-12][:5]:
        J=s.jac(d); w,U=np.linalg.eig(J)
        for i in np.argsort(-abs(w))[:4]:
            if abs(w[i])<1.02 or abs(w[i].imag)>1e-9: continue
            q=np.zeros_like(s.U); q[VAR]=(U[:,i].real.reshape(5,48)*s.sc); q*=1e-3/s.norm(q)
            for sg in (1,-1):
                x=s.phi(s.U+sg*q)-s.PU; best.append((s.norm(x-w[i].real*sg*q)/1e-3/abs(w[i]),w[i].real))
    best.sort(); k=[f'{a:.2f}({b:+.2f})' for a,b in best[:3]]
    return f'\nRES cone {dt:g} s: G max {B[0]:.3f} | sign flips per step of v at contact {fl:.2f}, of T {flT:.2f} | factor min/max over 60 steps {min(B[1][-60:]):.2f}/{max(B[1][-60:]):.2f} | mismatch (eigenvalue) of best growing eigenvectors {" ".join(k) or "none above 1.02"}'
if __name__=='__main__':
    with ProcessPoolExecutor(5) as ex:
        for r in ex.map(job,[float(x) for x in sys.argv[1].split(',')]): print(r,flush=True)
