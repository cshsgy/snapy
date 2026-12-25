"""Helpers: closed 1-D columns through snapy's own RK stages; face transfers from the cell increments."""
import sys, copy, math, torch, yaml, os
sys.path.insert(0, os.environ['TESTS'])
from test_vic_counterflow import CASE, make_mesh, KEY
torch.set_num_threads(1)
RU=8.314462618; MW=torch.tensor([.002016,.004002602,.018015],dtype=torch.float64); CVR=torch.tensor([2.5,1.5,3.],dtype=torch.float64)
def build(nx1,key,nx2=1,edit=None):
    c=yaml.safe_load(CASE); c['geometry']['cells'].update(nx1=nx1,nx2=nx2); c['integration'][KEY]=bool(key)
    if edit: edit(c)
    m=make_mesh(c); b=m.blocks[0]; b.to(torch.device('cpu')); return m,b,tuple(b.part((0,0,0),False))
def state(m,b,sl,yv,T=348.,p=1e5,vel=None):
    w=torch.zeros_like(dict(b.named_buffers())['hydro.D'])[sl].contiguous()
    w[6]=yv; md=.85*.002016+.15*.004002602; w[5]=(1-w[6])*(.15*.004002602/md); w[4]=p; w[0]=1.
    e=b.module('hydro.eos'); w[0]=e.compute('W->T',(w,))/T
    if vel is not None: w[1]=vel
    return m.initialize([{'hydro_w':torch.nn.functional.pad(w,(3,3)+((3,3) if w.shape[2]>1 else (0,0))+(0,0),mode='replicate')}])[0]
def temp(b,sl,u):
    e=b.module('hydro.eos'); return e.compute('W->T',(e.compute('U->W',(u,)),))[sl[1:]]
def faces(b,sl,dz):
    """rows dry,He,H2O,E: explicit and implicit transfers through inner faces [per area, per stage]"""
    B=dict(b.named_buffers()); R=[0,5,6,4]
    f=lambda t:-(t[sl][R][:,0,0]*dz).cumsum(-1)[:,:-1]
    return f(B['hydro.icorr.du0']),f(B['hydro.icorr.corr'])
