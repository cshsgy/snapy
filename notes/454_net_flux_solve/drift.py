"""Closed column, decaying wind. argv: nproc, then scheme:ct:wind:dt:seed[:n[:noise kind]] ; scheme on|off|expl|A|B1c"""
from clos import *
from concurrent.futures import ProcessPoolExecutor
def job(a):
    p=a.split(':'); sch,ct,wd,dt,sd=p[0],int(p[1]),float(p[2]),float(p[3]),int(p[4]); n=int(p[5]) if len(p)>5 else 384; kind=p[6] if len(p)>6 else 'pm'; um=float(os.environ.get('UMIN','.01'))
    s=Mesh3(dt=dt,ct=ct,umin=um,wind=-wd,n=n,scheme=0 if sch=='expl' else 1,key=0 if sch in('off','expl') else 1); u=s.start(sd,kind=kind); t0=s.totals(u); ns=round(2200/dt); h=[]; wn=[]; ac=[]; vd=[]; m=slice(n//2-16,n//2+16); rej=0; st=''
    for k in range(ns):
        s.cnt.zero_()
        try: u=s.step(u,'CODE' if sch in('on','off','expl') else sch)
        except Exception as e: st='stopped at %d: %s'%(k+1,str(e)[:60]); break
        q=s.prim(u); T=q[3][0]-348.
        if not np.isfinite(T).all(): st='not finite at step %d'%(k+1); break
        if sch in('on','off','expl'): rej+=s.redo
        h.append(abs(T[m]).max()); v=q[2][0,0]; wn.append(v[n//2-4:n//2+4].mean()); vd.append(abs(v[m]).max()); ac.append(int(s.cnt[1 if ct else 2]))
    i=[0,1,ns//4-1,ns//2-1,3*ns//4-1,ns-1]; i=[x for x in i if x<len(h)]
    np.savez('dr_%s.npz'%a.replace(':','_'),u=u,h=h,wn=wn,ac=ac)
    return f'\nRES {a} umin {um:g}: peak {max(h):.4g} end {h[-1]:.4g} K at cell {abs(T[m]).argmax()-16:+d}, growth last half {(h[-1]/h[len(h)//2-1])**(1/(len(h)-len(h)//2)):.4f}, near wind '+'/'.join('%.4f'%wn[x] for x in i)+f', max |w| end {vd[-1]:.3g}, faces acting/step {min(ac)}-{max(ac)} steps {sum(x>0 for x in ac)}/{ns}, redo {rej}, conservation {(abs(s.totals(u)-t0)/abs(t0)).max():.0e} {s.stat} {st}'
if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for r in ex.map(job,sys.argv[2:]): print(r,flush=True)
