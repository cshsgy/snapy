"""H1 follow-up: option B on today's matrix at rest, by gravity and reconstruction setting (SNAP_DIAG_WB)."""
from hyp import *
def j1(q): yl,g,sch,gm=q; s=Mesh2(yl,g=g,dt=110.,filt=False,nc=1); s.gm=gm; a=top(s,sch); return f'\nRES H1b wb{os.environ.get("SNAP_DIAG_WB","0")} {sch} {yl} g{g:g} momentum-row gravity {int(gm)}: G {a[0]:.4f} median {a[1]:.4f}'
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(j1,[(yl,g,sch,gm) for yl in(.8,.9) for sch in ('Bc','B') for g,gm in ((-10.,True),(-10.,False),(-1.,True),(-1e-6,True),(0.,True))]): print(r,flush=True)
