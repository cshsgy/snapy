from two import *
from concurrent.futures import ProcessPoolExecutor
def job(i):
    s=Mesh2(.8,dt=150.); l,d=s.starts()[i]; r=s.growth(d,'A','net',n=600,last=500); h=np.log(r[1]); a=s.prim(s.u0+r[2]); b=s.b0
    return f'\nRES {l}: n {len(h)} G by 100: {[round(float(np.exp(h[k:k+100].mean())),5) for k in range(0,len(h),100)]} minmax last {np.exp(h[-50:].min()):.4f} {np.exp(h[-50:].max()):.4f}; end state max dT {abs(a[3]-b[3]).max():.1e} p {348*abs(a[4]/b[4]-1).max():.1e} v {.348*abs(a[2]-b[2]).max():.1e} colvar {np.ptp(a[3],0).max():.1e} dT at {np.unravel_index(abs(a[3]-b[3]).argmax(),a[3].shape)}'
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(job,(1,0,8)): print(r,flush=True)
