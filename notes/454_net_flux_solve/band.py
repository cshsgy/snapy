import re,netflux; from netflux import *
src=open('netflux.py').read().replace("X=np.linalg.solve(K*sc","info['K']=K.copy(); X=np.linalg.solve(K*sc"); exec(src.split("from lin import *")[1])
c=NCol(48,yl=.8,g=-10.); u=c.u0+c.state_ if hasattr(c,'state_') else c.u0.copy(); u[1]+=1e-3*u[S3].sum(0)*np.random.default_rng(0).standard_normal(48); i={}; L=c.du0(u,110.); c.implicit(u,L,c.F1.copy(),110.,'N',i); K=i['K']
o=set()
for a in range(3):
    for b in range(3):
        r,q=np.nonzero(K[a*48:(a+1)*48,b*48:(b+1)*48]); far=[(int(x),int(y)) for x,y in zip(r,q) if abs(x-y)>1]; print('\nRES block row',a,'col',b,'entries beyond the neighbours:',far)
