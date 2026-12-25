from lin import *
def job(q):
    yl,dt,mode,key,g=q; s=Lin(yl,dt,mode,key,g); G=[]
    for l,d in s.starts(): G.append(s.iterate(d))
    g_=np.array([x[0] for x in G]); j=int(g_.argmax()); d=G[j][2]; h=G[j][1][-200:]
    W,w=rho_(s.jac(d)); W2,_=rho_(s.jac(d,1e-4)); g2=s.iterate(d,eps=1e-4)[0]
    return f'\nRES {yl} g{g:g} dt{dt:g} key{key} {mode}: G max {g_[j]:.4f} med {np.median(g_):.4f} min {g_.min():.4f} step-range [{h.min():.3f},{h.max():.3f}] | eps/10 {g2:.4f} | rho(M) {fmt(W)} next {fmt(w[1])} {fmt(w[2])}, inc/10 {abs(W2):.4f} | base {s.base_dT:.0e}'
if __name__=='__main__':
    J=[(.8,dt,m,k,-10.) for dt in map(float,sys.argv[1].split(",")) for m,k in (('CODE',1),('code',1),('CODE',0),('code',0))]
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(job,J): print(r,flush=True)
