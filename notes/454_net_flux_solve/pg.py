from netflux import *
def job(q):
    m,g,dt=q; s=Lin(.9,dt,m,1,g,cls=NCol); G=[s.iterate(d)[0] for l,d in s.starts(4)]; return f'\nRES pg {m} g{g:g} dt{dt:g}: G max {np.nanmax(G):.3f} median {np.nanmedian(G):.3f}'
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(job,[(m,g,200.) for m in ('P','PV') for g in (0.,-.01,-1.,-3.,-10.)]): print(r,flush=True)
