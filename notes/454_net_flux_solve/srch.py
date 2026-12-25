"""Wider search for growth of the net-flux solve with gravity: noise in all variables, 40 starts per case."""
from netflux import *
def job(q):
    yl,dt,m,k=q; s=Lin(yl,dt,m,1,-10.,cls=NCol); G=[]
    for i in range(k,k+10):
        r=np.random.default_rng(1000+i); e=[r.standard_normal(48)*10**r.uniform(-1,1) for _ in range(4)]; d=s.state(T=1e-3*e[0],p=1e-3*e[1],v=1e-3*e[2],y=1e-3/350*e[3]); G.append(s.iterate(d)[0])
    return yl,dt,m,max(G)
if __name__=='__main__':
    J=[(yl,dt,m,k) for yl in (.8,.9) for dt in (110.,150.,200.,250.) for m in ('N',) for k in (0,10,20,30)]; D={}
    with ProcessPoolExecutor(8) as ex:
        for yl,dt,m,g in ex.map(job,J): D.setdefault((yl,dt,m),[]).append(g)
    for k,v in D.items(): print('\nRES search',k,'G max over 40 starts %.5f'%max(v),flush=True)
