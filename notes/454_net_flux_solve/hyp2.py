"""H2: pressure change alone (mode P of stage 1), temperature reset to 348 K after each step with p and composition kept."""
from netflux import *
class L2(Lin):
    rs=False
    def phi(s,u):
        u=s.c.step(u,s.dt,s.mode,{})
        if s.rs: r,rho,v,T,p=s.c.prim(u); y=r/rho; ro=p/((R@y)*348.); u=u.copy(); u[S3]=ro*y; u[1]=ro*v; u[4]=(CV@(ro*y))*348.+.5*ro*v*v
        return u
def job(q):
    yl,dt,g,rs=q; s=L2(yl,dt,'P',1,g); s.rs=rs; s.PU=s.phi(s.U); G=[s.iterate(d,240,160)[0] for l,d in s.starts(6)]; return f'\nRES H2 P {yl} dt{dt:g} g{g:g} reset {int(rs)}: G {np.nanmax(G):.4f} median {np.nanmedian(G):.4f}'
if __name__=='__main__':
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(job,[(yl,dt,g,rs) for yl,dt in ((.8,200.),(.8,250.),(.9,110.),(.9,150.),(.9,200.)) for g,rs in ((-10.,False),(-10.,True),(-1e-6,False))]): print(r,flush=True)
