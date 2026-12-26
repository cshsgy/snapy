"""Where the one-pass limit acts under each rule, in the 39 limit cases. argv: nproc out.jsonl rules(e.g. PBKD) [text a job must contain]. Reads only; counters of leftover.py.
acted: the limit scales a transfer; big: the withheld share is above 1e-14 of the donor cell's density."""
from leftover import *
import leftover
J=J+[('case','nz:.8:.05:5:110:2')]
def one(a):
    r,j=a
    for m in(two,cases,filt2d,fpart): m.RULE=r
    last[0]=None; o=json.loads(leftover.run(j)[0]); D=last[0].D; g=o['dg']
    return json.dumps(dict(rule=r,set=j[0],job=j[1],solves=g.get('solves',0),faces=g.get('faces',0),solves_acted=D.get('solves_acted',0),faces_acted=D.get('faces',0),solves_big=D.get('solves_above_roundoff',0),faces_big=D.get('faces_above_roundoff',0),withheld=D.get('withheld_over_density',0.),withheld_kgm2=D.get('at_max',{}).get('withheld_kgm2')))
if __name__=='__main__':
    t=[(r,j) for j in J for r in sys.argv[3] if len(sys.argv)<5 or sys.argv[4] in str(j)]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex,open(sys.argv[2],'w') as f:
        for x in ex.map(one,t): f.write(x+'\n'); f.flush()
