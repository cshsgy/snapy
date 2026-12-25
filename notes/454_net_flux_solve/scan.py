"""Key on, filter off, 0.80/0.05, -10 m/s2: growth against the step, sign of the leading branch eigenvalue, and how often the state flips."""
from lin import *
def job(dt):
    s=Lin(.8,dt,'CODE',1,-10.); B=None; gs=[]
    for l,d in s.starts(12):
        g,h,x,D=s.iterate(d,300,200,keep=True,early=False); gs.append(g)
        if B is None or g>B[0]: B=(g,h,x,D)
    D=B[3][-40:]; f=lambda d:(d[S3+[4]]/s.rho).reshape(-1); w=lambda d:np.concatenate(((d[S3].sum(0)/s.rho),d[4]/s.b[4]))
    fl=np.mean([w(a)@w(b)<0 for a,b in zip(D[:-1],D[1:])]); L=[]
    for d in D[-1::-8][:4]: z=np.linalg.eigvals(s.jac(d)); z=z[np.argsort(-abs(z))]; L.append(f'{z[0].real:+.2f}'+(f'{z[0].imag:+.2f}i' if abs(z[0].imag)>1e-6 else ''))
    a=s.phi(s.U-D[-1])-s.PU; q=np.array(gs)
    return f'\nRES {dt:g} s: G max {q.max():.3f} median {np.median(q):.3f} starts>1.02 {(q>1.02).sum()}/20 | flips {fl:.2f} | leading eigenvalue on 4 states {" ".join(L)} | same state, sign reversed: factor {s.norm(a)/1e-3:.3f}, forward {s.norm(s.phi(s.U+D[-1])-s.PU)/1e-3:.3f}'
if __name__=='__main__':
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(job,[float(x) for x in sys.argv[1].split(',')]): print(r,flush=True)
