"""../wind.py (lasting wind) with the face rule and the limit counters in the output; nothing in the solve is changed.
argv: nproc out.jsonl rules(e.g. PBKD) set; set = all | control | text a job must contain. D_LIM=1: the limit with rule D too (off by default, as in the records of rule D). Jobs: design A, closure off, closure on at gate 0.01 and at gate 0; 3 winds, 3 steps, 3 seeds."""
import os,sys,json
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); os.environ.update(RULE='K',LIM='1',NOCT='1')
import two,wind
from concurrent.futures import ProcessPoolExecutor
last=[None]; init=wind.Wind.__init__
def __init__(s,*a): init(s,*a); s.dg={}; last[0]=s
wind.Wind.__init__=__init__
def one(a):
    r,j=a
    two.RULE=r; two.LIM=int(os.environ.get('D_LIM','0')) if r=='D' else 1; q=json.loads(wind.job(j)); return json.dumps(dict(rule=r,lim=two.LIM,**q,dg=last[0].dg))
J=['A:%s:%s:%s:%d:.8:.05'%(c,w,dt,sd) for c in('0:.01','1:.01','1:0') for w in('0.1','0.02','0.005') for dt in('110','44','27.5') for sd in(12,13,14)]
C=['A:%s:%s:%s:12:%s'%(c,w,dt,y) for y in('.8:.8','.05:.05') for w in('0.1','0.02','0.005','0') for dt in('27.5','44','110') for c in('0:.01','1:.01','1:0')]      # control runs, uniform gas
if __name__=='__main__':
    t=[(r,j) for j in(C if sys.argv[4]=='control' else J) for r in sys.argv[3] if sys.argv[4] in('all','control') or sys.argv[4] in j]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex,open(sys.argv[2],'w') as f:
        for x in ex.map(one,t): f.write(x+'\n'); f.flush()
