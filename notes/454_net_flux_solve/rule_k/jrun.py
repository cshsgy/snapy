"""argv: nproc out cases jobs-file | nproc out fpart g dts contrasts filt eps [i0,i1]. JUMP=1 installs the jump diagnostic; JUMP=0 runs the same code without it."""
import os,sys,json
from concurrent.futures import ProcessPoolExecutor
import two,jump
if os.environ.get('JUMP','1')=='1': jump.install()
kind=sys.argv[3]
if kind=='cases': from cases import job; J=open(sys.argv[4]).read().split()
else:
    from fpart import job; f=lambda x:[float(z) for z in x.split(',')]; g,dts,yls=map(f,sys.argv[4:7]); fi=bool(int(sys.argv[7])); e=float(sys.argv[8]); R=range(*map(int,sys.argv[9].split(','))) if len(sys.argv)>9 else range(12)
    J=[(yl,a,dt,fi,e,i) for a in g for dt in dts for yl in yls for i in R]
with ProcessPoolExecutor(int(sys.argv[1])) as ex, open(sys.argv[2],'w') as o:
    for r in ex.map(job,J): o.write(r+'\n'); o.flush()
