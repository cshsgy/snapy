"""V1: model of the current scheme against snapy: explicit parts, first solve, filter, whole step."""
from two import *
for yl,g,dt,cfl,filt in ((.8,-10.,110.,1.2,True),(.8,-10.,200.,1.5,True),(.9,-10.,150.,1.2,True),(.65,-10.,250.,1.2,True),(.8,-1e-6,110.,1.2,True),(.8,-10.,200.,1.2,False)):
    s=Mesh2(yl,g=g,dt=dt,cfl=cfl,filt=filt); u=s.u0+s.noise(1,float(sys.argv[1]),comps=int(sys.argv[2])); q=lambda a,b,r=slice(None):f'{(abs(a-b)[r].max((1,2))/(abs(b)[r].max((1,2))+1e-300)).max():.1e}'
    L,F1=s.explicit(u); R_=[0,1,4,5,6]; X=s.solve(u,L,F1,dt,'C',1); o=''
    if filt: xc=s.buf('diag_x')[s.sl][:,0].numpy(); cc=s.buf('diag_change')[s.sl][:,0].numpy()
    # stage 0 of the code uses h = dt (first RK weight 1)
    if filt: o=f'first solve {q(X,xc,R_)}, filter on the code\'s X {q(s.filter(u,xc),cc,[0,1,4,5,6])}, '
    a=s.step(u); b=s.step(u,'C','own'); d=abs(a-u)[R_].max((1,2)); print(f'\nRES {yl} g{g:g} dt{dt:g} cfl{cfl} filter {filt}: {o}whole step |model-code|/|change| {np.array2string(abs(a-b)[R_].max((1,2))/d,precision=1)} redo {s.redo}')
