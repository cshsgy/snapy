"""Moving contact, closed ends, 384 layers, 20 steps of 1.25 s, key on: peak |T-348| over the central 32 layers."""
from netflux import *
def job(q):
    yl,v,mode,g=q; c=NCol(384,yl=yl,v=v,g=g); 
    if g: c.u0=c.cons(c.p0,v=v)
    u=c.u0.copy(); t0=c.totals(u); pk=0.; i={}
    for k in range(20):
        u=c.step(u,1.25,mode,i); pk=max(pk,abs(c.prim(u)[3]-348.)[176:208].max())
    return f'\nRES moving {yl}/.05 v{v:+g} g{g:g} {mode}: peak {pk:.2f} K, drift {abs((c.totals(u)-t0)/t0).max():.0e}, donor it {i.get("it")} cyc {i.get("cycle",0)}'
if __name__=='__main__':
    J=[(yl,v,m,0.) for yl,v in ((.65,-40.),(.65,40.),(.9,-40.)) for m in ('CODE','EP','N','Nf')]+[(.65,-40.,m,-.001) for m in ('CODE','N')]
    with ProcessPoolExecutor(5) as ex:
        for r in ex.map(job,J): print(r,flush=True)
