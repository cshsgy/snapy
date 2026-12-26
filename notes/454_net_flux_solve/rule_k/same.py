"""Compares the output of your own runs with records/, field by field (run time excepted). argv: output files. Needs Python only."""
import json,sys,glob,os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'records','*.jsonl'); R={}
def key(j): return (j['rule'],j['lim'])+((j['job'],) if 'job' in j else (j['yl'],j['g'],j['dt'],bool(j['filt']),j['i']))
def cut(j): j=dict(j); j.pop('sec',0); j['dg']={k:v for k,v in j['dg'].items() if k!='j_log'}; return j
def eq(a,b):     # the jump counts (j_...) are compared only if both runs have them
    p,q=a['dg'],b['dg']; w=any(k[:2]=='j_' for k in p) and any(k[:2]=='j_' for k in q); f=lambda d:{k:v for k,v in d.items() if w or k[:2]!='j_'}
    return {k:v for k,v in a.items() if k!='dg'}=={k:v for k,v in b.items() if k!='dg'} and f(p)==f(q)
# one key can occur in several files: with or without the jump counts, closure on or off, 0.05 or dry gas above the contact
for f in glob.glob(D):
    for l in open(f): j=json.loads(l); j.setdefault('lim',0); R.setdefault(key(j),[]).append((os.path.basename(f),cut(j)))
n=ok=0
for f in sys.argv[1:]:
    for l in open(f):
        j=json.loads(l); j.setdefault('lim',0); k=key(j); n+=1; hit=[a for a,b in R.get(k,[]) if eq(b,cut(j))]; ok+=bool(hit)
        if not hit: print('DIFFERENT' if k in R else 'NO RECORD',f,k,[[(q,b.get(q),cut(j)[q]) for q in cut(j) if b.get(q)!=cut(j)[q] and q!='dg'] for a,b in R.get(k,[])][:2])
print('identical to a record: %d of %d'%(ok,n))
