"""Attribute GPU kernels to NVTX stage ranges via the nsys sqlite export: kernel.correlationId -> runtime launch call -> thread + time inside an NVTX range 'step<n>/stage<k>'. Per-stage GPU kernel ms for step 10, kernel table per head, side-by-side diff."""
import sqlite3, re, collections, sys, glob, csv
P='$WS/aam/advlim470/pr480/prof'
def short(name):
    n=re.sub(r'^void ','',name)
    m=re.search(r'snap::([A-Za-z_]+)(<[^>]*>)?',n)
    if m:
        inner=re.findall(r'snap::([A-Za-z_]+)',n); tmpl=re.search(r'columns<\(int\)(\d+), \(int\)(\d+)',n)
        tag=''.join(f'<{a},{b}>' for a,b in [tmpl.groups()] ) if tmpl else ''
        st=re.search(r'VicStage\)(\d)',n)
        return 'snap::'+'/'.join(dict.fromkeys(inner)) + tag + (f' stage={st.group(1)}' if st else '')
    n=n.replace('at::native::','').replace('(anonymous namespace)::','')
    n=re.sub(r'\(.*$','',n); n=n.split('<')[0]
    for key in ('pow_tensor_scalar','MinNanFunctor','MaxNanFunctor','sum_functor','where','copy_','fill','abs','sqrt','mul','add','sub','div','clamp','exp','log','gather','scatter','cat','index'):
        if key in name: return n+'/'+key
    return n[:60]
def analyze(head, step=10):
    db=sqlite3.connect(f'{P}/out/nsys_{head}.sqlite'); c=db.cursor()
    tabs=[r[0] for r in c.execute("select name from sqlite_master where type='table'")]
    if 'NVTX_EVENTS' not in tabs: return None, tabs
    strings={r[0]:r[1] for r in c.execute('select id,value from StringIds')}
    allr=[]
    for s,e,tid,txt,tid2 in [(r[0],r[1],r[2],r[3],r[4]) for r in c.execute('select start,end,globalTid,text,textId from NVTX_EVENTS')]:
        name = txt if txt else strings.get(tid2,'')
        m=re.match(r"step(\d+)/stage(\d)$", name or "")
        if m and e: allr.append((int(m.group(1)),int(m.group(2)),s,e,tid))
    steps=sorted(set(r[0] for r in allr)); target=steps[step-1]  # the 10th step of the run (cycle numbers continue from the restart)
    rng=[(st,s,e,tid) for (sn,st,s,e,tid) in allr if sn==target]
    print(f"{head}: run steps {steps[0]}..{steps[-1]}, profiled step = cycle {target}")
    kern={}
    for r in c.execute('select start,end,correlationId,demangledName from CUPTI_ACTIVITY_KIND_KERNEL'): kern[r[2]]=(r[0],r[1],strings.get(r[3],str(r[3])))
    per=collections.defaultdict(float); kt=collections.defaultdict(float); kc=collections.defaultdict(int); n_attr=0
    for s0,e0,cid,tid in c.execute('select start,end,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME'):
        if cid not in kern: continue
        for st,s,e,rtid in rng:
            if s<=s0<=e:  # launches come from the Mesh's block worker threads, so attribute by launch time inside the stage range (stages are sequential with host syncs)
                ks,ke,kn=kern[cid]; d=(ke-ks)/1e6; per[st]+=d; k=short(kn); kt[k]+=d; kc[k]+=1; n_attr+=1; break
    return (per,kt,kc,n_attr,len(rng),len(kern)), tabs
heads=['6da3c4f0','final']; res={}
for h in heads:
    r,tabs=analyze(h)
    if r is None: print(h,'no NVTX_EVENTS table; tables:',tabs[:12]); sys.exit(1)
    res[h]=r; per,kt,kc,n,nr,nk=r
    print(f"{h}: NVTX stage ranges for step 10: {nr}; kernels attributed {n} of {nk} total in the run; per-stage GPU kernel ms: " + ", ".join(f"stage{s} {per[s]:.2f}" for s in sorted(per)) + f"; step total {sum(per.values()):.2f} ms")
keys=sorted(set(res['6da3c4f0'][1])|set(res['final'][1]), key=lambda k:-(res['6da3c4f0'][1][k]+res['final'][1][k]))
print("\nkernel | 6da3c4f0 ms per step (launches) | final ms per step (launches) | diff")
for k in keys[:30]:
    a,b=res['6da3c4f0'][1][k],res['final'][1][k]; print(f"{k} | {a:.3f} ({res['6da3c4f0'][2][k]}) | {b:.3f} ({res['final'][2][k]}) | {b-a:+.3f}")
print("\nlaunch-count differences:")
for k in keys:
    if res['6da3c4f0'][2][k]!=res['final'][2][k]: print(f"  {k}: {res['6da3c4f0'][2][k]} -> {res['final'][2][k]} launches, {res['6da3c4f0'][1][k]:.3f} -> {res['final'][1][k]:.3f} ms")
