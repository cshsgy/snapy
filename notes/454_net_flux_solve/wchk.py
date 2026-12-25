"""Compare the driver with the saved run step by step, C with snapy from the same state, and the effect of round-off. argv: ct saved.json"""
from wind import *
ct=int(sys.argv[1]); a=(ct,.01,.1,44.,12,.8,.05); ser=json.loads(open(sys.argv[2]).readline()).get('series') if len(sys.argv)>2 else None
s=Wind('on',*a); q=Wind('C',*a); r=Wind('on',*a); u=s.u0.copy(); s.k=r.k=0; s.S=s.load(u); ur=u*(1+1e-13*np.random.default_rng(0).standard_normal(u.shape)); r.S=r.load(ur)
for k in range(114):
    one=q.advance(u,'C',k*44.)[0]; u,_=s.advance(u,'on',k*44.); ur,_=r.advance(ur,'on',k*44.); A=s.prim(u); B=s.prim(one); C=s.prim(ur); y=A[0]/A[1]
    if k in(0,1,2,5,10,20,30,40,60,80,100,113): print(ct,k+1,'peak %.6f'%abs(A[3]-348).max(),'round-off run differs %.1e'%abs(A[3]-C[3]).max(),'saved %s'%(ser[k][1:4] if ser and len(ser)>k else None),'here wind %.7g'%A[2][0][:,int(round(24-(k+1)*.0088))-4:int(round(24-(k+1)*.0088))+4].mean(),'one-step C-snapy %.1e'%abs(B[3]-A[3]).max(),'min y %.1e %.1e %.1e'%tuple(y.min((1,2))),flush=True)
