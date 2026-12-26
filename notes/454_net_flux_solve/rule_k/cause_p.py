"""Where does P differ from D? em:20:110 with hybrids that differ only on one kind of face. Diagnosis only, not proposed rules."""
import sys; sys.path.insert(0,'rule_k'); sys.path.insert(0,'.')
import json,numpy as np,two,cases
from concurrent.futures import ProcessPoolExecutor
M=two.Mesh2; pk=M.pick; so=M.solve; two.RULE='P'
def solve(s,u,L,F1,h,scheme,key):
    r,rho,v,T,p=s.prim(u); Z=rho*np.sqrt((1+np.tensordot(two.R,r,1)/np.tensordot(two.CV,r,1))*p/rho); A=F1[two.S3][...,1:-1].sum(0); s.zr=abs(A)<=1e-10*h*(Z[...,1:]+Z[...,:-1]); return so(s,u,L,F1,h,scheme,key)
def pick(s,dn,same,yf,Hf):
    yr=np.where(dn,s.yr[1],s.yr[0]); Hr=np.where(dn,s.Hr[1],s.Hr[0]); z=s.zr; rev=~same&~z; zero=~same&z
    use={'D':0*same>0,'B':same|True,'P':~same,'P_rev':rev,'P_zero':zero,'P_species':~same,'P_heat':~same}[MODE]
    return (yf if MODE=='P_heat' else np.where(use,yr,yf)),(Hf if MODE=='P_species' else np.where(use,Hr,Hf))
M.solve=solve; M.pick=pick
def one(a):
    global MODE
    MODE,job=a; H=[]; st=M.step
    def step(s,u,*q): b=st(s,u,*q); T=s.prim(b)[3][0]-348; i=int(abs(T).argmax()); H.append((i,round(float(T[i]),4),round(float(T[200]),4),round(float(T[199]),4))); return b
    M.step=step
    try: r=json.loads(cases.job(job))
    finally: M.step=st
    return MODE,job,r['peak'],r['end'],H
if __name__=='__main__':
    out=open(sys.argv[2],"w")
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for m,j,p,e,H in ex.map(one,[(m,j) for j in sys.argv[3:] for m in('D','B','P','P_rev','P_zero','P_species','P_heat')]): print(json.dumps(dict(mode=m,job=j,peak=p,end=e,first=H[0])),file=out,flush=True)
