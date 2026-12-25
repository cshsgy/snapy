"""V2/V3 like for like: velocity noise in every column, 500 steps, last 400, as in the measurement. argv: scheme:second eps dts seeds nproc"""
from two import *
from concurrent.futures import ProcessPoolExecutor
def job(q):
    dt,sd,sch,sec,eps=q; s=Mesh2(.8,dt=dt); return dt,sd,s.growth(s.noise(sd,eps,comps=2),sch,sec,n=500,last=400,eps=eps)[0]
if __name__=='__main__':
    sch,sec=sys.argv[1].split(':'); eps=float(sys.argv[2]); J=[(float(d),sd,sch,sec,eps) for d in sys.argv[3].split(',') for sd in range(1,1+int(sys.argv[4]))]
    with ProcessPoolExecutor(int(sys.argv[5])) as ex:
        for d,sd,g in ex.map(job,J): print(f'\nRES V2 {sch}/{sec} eps {eps:g} dt{d:g} seed {sd}: G {g:.4f}',flush=True)
