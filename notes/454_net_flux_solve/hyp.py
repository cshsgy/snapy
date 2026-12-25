"""Task 4. argv: H1|H2|H3."""
from two import *
from netflux import NCol, Lin
import hyb2
from concurrent.futures import ProcessPoolExecutor
def top(s,sch,n=240,last=160): 
    x=[s.growth(d,sch,'net',n=n,last=last)[0] for l,d in s.starts()]; return max(x),float(np.median(x))
def job(q):
    k,yl,dt,sch,sw=q; s=Mesh2(yl,g=-10.,dt=dt,filt=False,nc=1)
    if k=='H1': s.gm=not sw
    if k=='H2': s.reset=bool(sw)
    if k=='H3': s.blend=sw
    g=top(s,sch); return f'\nRES {k} {sch} {yl} dt{dt:g} switch {sw}: G {g[0]:.4f} median {g[1]:.4f}'
if __name__=='__main__':
    J=dict(H1=[('H1',yl,dt,sch,sw) for sch in('B','Bc') for yl in(.8,.9) for dt in(110.,200.) for sw in(0,1)],
           H3=[('H3',.8,float(dt),'C',sw) for dt in range(100,260,10) for sw in(0.,.01,.1,.5)])[sys.argv[1]]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for r in ex.map(job,J): print(r,flush=True)
