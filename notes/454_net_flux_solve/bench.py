from two import *
for lab,kw,amp in (('rest',dict(yl=.8,g=-10.,dt=200.),1e-2),('move',dict(yl=.65,g=0.,dt=1.25,v=-40.),1e-2)):
    s=Mesh2(filt=False,nc=1,**kw); u=s.u0+s.noise(1,amp); L,F1=s.explicit(u); h=s.dt; X=s.solve(u,L,F1,h,'C',1); Y=s.solve(u,L,F1,h,'A',1); r,rho,v,T,p=s.prim(u); w=np.concatenate((rho[None],v,p[None],r[1:]/rho))[:,0]
    with open(f'bench_{lab}.bin','wb') as f: f.write(np.int32(N).tobytes()); f.write(np.array([h,s.g,DZ]).tobytes()); [f.write(np.ascontiguousarray(a).tobytes()) for a in (w,L[:,0],F1[:,0],X[:,0],Y[:,0])]
    print('\nRES',lab,s.stat)
