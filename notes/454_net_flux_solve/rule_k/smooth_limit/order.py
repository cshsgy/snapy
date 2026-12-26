"""argv: outdir nproc jobs..  job = profile:scheme:ct:gate:V:n:div[:key] ; scheme A|today|expl ; div divides the base step"""
from smooth import *
from concurrent.futures import ProcessPoolExecutor
PR={'P1':bump(.05,.6,8000.,0.),'P2':bump(.05,.6,8000.,20.)}
out=sys.argv[1]
def go(a):
    p=a.split(':'); pr,sch,ct,um,V,n,div=p[0],p[1],int(p[2]),float(p[3]),float(p[4]),int(p[5]),int(p[6]); key=int(p[7]) if len(p)>7 else 0; dz=LEN/n
    if sch=='expl': T=20. if V==-40 else 2200.; ns=int(np.ceil(T/(.3*dz/1200.)))*div; dt=T/ns
    elif V==-40.: T=20.; dt=.0025*dz/div; ns=round(T/dt)
    else: T=2200.; dt=110./div; ns=round(T/dt)
    f=f"{out}/{a.replace(':','_')}.npz"
    if os.path.exists(f): return
    s=Sm(n,sch,ct,um,V,dt,PR[pr],key); u=s.run(ns); np.savez(f,u=u,e=s.exact(T)[...,NG:-NG][:,0],T=s.prof(s.z[NG:-NG]-V*T)[1],z=s.z[NG:-NG],it=s.stat.get('it',0),lim=[s.dg.get(k,0) for k in('lim_solves','lim_cells','lim_tiny')]); return a
if __name__=='__main__':
    out=sys.argv[1]; os.makedirs(out,exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for r in ex.map(go,sys.argv[3:]): pass
    print('done',len(sys.argv)-3)
