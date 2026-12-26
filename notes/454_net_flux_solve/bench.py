"""Input columns and check values for bench.cpp, closure on, gate 0: a contact at rest, a moving one, and a nearly empty layer
(1e-8 vapour, 5 % over-pressure) under 5 m/s noise, where faces reverse and the limit acts.
Needs the face states: a build with diag3.patch. The check values cover the old rule, K with the limit and K without it, on the same explicit flux."""
import two; from two import *
def ed(c):
    for d in ('vertical','horizontal'): c['dynamics']['reconstruct'][d].update({'consistent-temperature':True,'consistent-temperature-umin':0.})
for lab,kw,amp,vn in (('rest',dict(yl=.8,g=-10.,dt=200.),1e-2,0.),('move',dict(yl=.65,g=0.,dt=1.25,v=-40.),1e-2,0.),('empty',dict(yl=.8,g=-10.,dt=110.),1e-2,5.)):
    s=Mesh2(filt=False,nc=1,edit=ed,**kw); u=s.u0+s.noise(1,amp); u[1]+=vn*u[S3].sum(0)*(2*np.random.default_rng(3).random((1,N))-1); u[4]+=.5*(u[1]**2)/u[S3].sum(0)*bool(vn)
    if vn: r,rho,v,T,p=s.prim(u); y=(r/rho).copy(); j=N//2+8; y[:2,0,j]*=(1-1e-8)/(1-y[2,0,j]); y[2,0,j]=1e-8; p=p.copy(); p[0,j]*=1.05; u=s.cons(np.concatenate(((p/(np.tensordot(R,y,1)*T))[None],v,p[None],y[1:])))
    L,F1=s.explicit(u); h=s.dt; two.RULE,two.LIM='D',0; X=s.solve(u,L,F1,h,'C',1); s.dg={}; Y=s.solve(u,L,F1,h,'A',1); q=s.dg; two.RULE='K'; Z0=s.solve(u,L,F1,h,'A',1); two.LIM=1; s.dg={}; Z=s.solve(u,L,F1,h,'A',1)
    r,rho,v,T,p=s.prim(u); w=np.concatenate((rho[None],v,p[None],r[1:]/rho))[:,0]; _,k,j,i=s.sl; fs=dict(s.b.named_buffers())['hydro.diag_face'][:,:,k,j,i.start+1:i.stop][:,[0,1,4,5,6],0,0].numpy()
    with open(f'bench_{lab}.bin','wb') as f: f.write(np.int32(N).tobytes()); f.write(np.array([h,s.g,DZ]).tobytes()); [f.write(np.ascontiguousarray(a).tobytes()) for a in (w,L[:,0],F1[:,0],X[:,0],Y[:,0],fs,Z[:,0],Z0[:,0])]
    print('\nRES',lab,s.stat,'reversed faces %d, near zero %d; limited cells %d'%(q['rev'],q['zero'],s.dg.get('lim_cells',0)))
