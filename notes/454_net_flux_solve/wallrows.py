"""Implicit change of one stage summed over the column, from a developed lasting-wind contact state: mass, helium, vapour must be zero if the ends keep the explicit flux only."""
from wind import *
for sch in('A','B1c'):
    s=Wind(sch,1,.01,.1,44.,12,.8,.05); u=s.u0.copy()
    for k in range(20): u=s.advance(u,sch,k*44.)[0]
    s.t=20*44.; L,F=s.explicit(u); X=s.solve(u,L,F,44.,sch,1); d=X-L
    print(sch,'implicit column sum / column exchange',{n:'%.1e'%(abs(d[i].sum())/np.abs(d[i]).sum()) for n,i in(('H2',0),('He',5),('H2O',6),('energy',4))},'explicit end mass flux dt*F',['%.4g'%F[S3].sum(0)[0,j] for j in(0,-1)],'rho V dt at the ends %.4g %.4g'%(-.1*44*s.prim(u)[1][0,0],-.1*44*s.prim(u)[1][0,-1]))
