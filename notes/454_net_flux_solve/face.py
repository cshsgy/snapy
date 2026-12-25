"""Task 2: growth at rest per seed. SNAP_DIAG_WB: 0 as is, 2 density reference off, 4 consistent face density. argv: scheme[:second] contrast g dt filt nc seeds"""
from two import *
a=sys.argv; sch,sec=(a[1].split(':')+['net'])[:2]; yl,g,dt=map(float,a[2:5]); filt=bool(int(a[5])); nc=int(a[6]); s=Mesh2(yl,g=g,dt=dt,filt=filt,nc=nc); m='CODE' if sch=='on' else sch; o=[]
for sd in range(int(a[7])): o.append(s.growth(s.noise(300+sd,1e-3,comps=1),m,sec,n=300,last=200)[0])
PU=s.PU; dr=s.norm(PU); pk=0
u=s.u0.copy()
for k in range(40): u=s.step(u,m,sec); pk=max(pk,abs(s.prim(u)[3]-348).max())
v=s.u0+s.noise(1,1e-3); q=0; 
for k in range(40): v=s.step(v,m,sec); q=max(q,abs(s.prim(v)[3]-348).max())
print(f'\nRES face{os.environ.get("SNAP_DIAG_WB","0")} {sch}/{sec} {yl} g{g:g} dt{dt:g} filt{int(filt)}: G {min(o):.4f}-{max(o):.4f} all {np.round(o,4)} | rest step {dr:.1e}, 40 steps from rest {pk:.1e} K, from 1e-3 K noise {q:.1e} K')
