from netflux import *
def ed(rs,rec):
    def f(c):
        if rs!='hllc': c['dynamics']['riemann-solver']['type']=rs
        if rec!='weno5':
            for q in ('vertical','horizontal'): c['dynamics']['reconstruct'][q]['type']=rec
    return f
def job(q):
    yl,g,dt,mode,rs,rec=q; s=Lin(yl,dt,mode,1,g,cls=NCol,edit=ed(rs,rec)); G=np.array([s.iterate(d,100,60)[0] for l,d in s.starts(4)])
    return f'\nRES {yl} g{g:g} dt{dt:g} {mode:5s} {rs:5s} {rec}: G max {np.nanmax(G):.4f} med {np.nanmedian(G):.4f} nan {np.isnan(G).sum()} | base {s.base_dT:.0e} {s.fail or ""}'
if __name__=='__main__':
    w=sys.argv[1]
    if w=='a': J=[(yl,g,dt,m,'hllc','weno5') for yl in (.8,.9) for g in (0.,-10.) for dt in (110.,200.) for m in ('Nr','Nd','Nk','Nrdk')]
    if w=='d': J=[(yl,-10.,dt,m,'hllc','weno5') for yl,dt in ((.8,110.),(.8,200.),(.9,110.),(.9,40.)) for m in ('EP','Najrdk','Na','Nj','Naj','E','Nfajrdk')]
    if w=='s':
        import itertools; J=[(yl,-10.,dt,'N'+(sys.argv[4] if len(sys.argv)>4 else '')+''.join(c),'hllc','weno5') for yl,dt in ((float(sys.argv[2]),float(sys.argv[3])),) for n in range(6) for c in itertools.combinations('ajrdk',n)]
    if w=='v': J=[(yl,float(sys.argv[2]),dt,m,'hllc','weno5') for yl,dt in ((.8,110.),(.8,200.),(.9,110.),(.9,40.),(.9,250.)) for m in ('code','codeV','EV','PV','EPV')]
    if w=='b': J=[(yl,g,dt,m,rs,'weno5') for yl in (.8,.9) for g in (-10.,) for dt in (110.,200.) for m in ('code','E','EP','N') for rs in ('roe','lmars')]
    if w=='n': J=[(yl,-10.,dt,m,'hllc','weno5') for yl in (.65,.8,.9) for dt in (110.,200.) for m in ('N','Nf','No','Nfo')]
    if w=='c': J=[(yl,g,110.,m,'hllc',rec) for yl in (.8,.9) for g in (0.,-10.) for m in ('code','EP','N') for rec in ('dc','plm')]
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(job,J): print(r,flush=True)
