from netflux import *
from abl import ed
exec(open('be.py').read().split("rng=np.random")[0].split("from abl import ed\n")[1])
I=np.eye(2*N); B=lambda k:np.linalg.inv(I+A*k)
for amp in (1e-3,1e-5):
    x=amp*np.random.default_rng(0).standard_normal(2*N); d=s.state(p=x[:N],v=x[N:]); u=s.U+d; g_=lambda u:np.concatenate((c.prim(u)[4]-p,c.prim(u)[2]-v)); z=g_(u); b=u; zb=z; o=[]
    for (w0,w1,w2) in RK:
        L=c.du0(b,110.); X=c.implicit(b,L,c.F1.copy(),w2*110.,'N',{}); b=w0*u+w1*b+w2*X
        zb=w0*z+w1*zb+(B(w2)@zb-zb); e=g_(b); o.append((abs(e-zb)[:N].max()/abs(zb[:N]).max(),abs(e-zb)[N:].max()/abs(zb[N:]).max(),int(abs(e-zb)[N:].argmax())))
    print('\nRES stages amp',amp,o)
x=1e-3*np.random.default_rng(0).standard_normal(2*N)
for lab,m in (('both',x),('p',np.concatenate((x[:N],0*x[N:]))),('v',np.concatenate((0*x[:N],x[N:])))):
    d=s.state(p=m[:N],v=m[N:]); u=s.U+d; z=g_(u); L=c.du0(u,110.); i={}; X=c.implicit(u,L,c.F1.copy(),110.,'N',i); e=g_(u+X); i2=np.linalg.solve(I+A,z); zz=z+(B(1.)@z-z)
    print('RES one',lab,abs(e-i2)[:N].max()/abs(i2[:N]).max(),abs(e-i2)[N:].max()/abs(i2[N:]).max(),'B vs solve',abs(zz-i2).max()/abs(i2).max(),i.get('cycle',0),abs(z[:N]).max(),abs(z[N:]).max())
