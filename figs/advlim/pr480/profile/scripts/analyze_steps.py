"""Step-to-step variation: per-step summed kernel time for steps 3..12 at both heads, split into column-solve/assembly kernels (snap::CudaColumns...) and everything else."""
import sqlite3, re, collections, statistics as st
P='$WS/aam/advlim470/pr480/prof'
def per_step(head):
    db=sqlite3.connect(f'{P}/out/nsys_{head}.sqlite'); c=db.cursor()
    strings={r[0]:r[1] for r in c.execute('select id,value from StringIds')}
    rng=collections.defaultdict(list)
    for s,e,tid,txt,tid2 in c.execute('select start,end,globalTid,text,textId from NVTX_EVENTS'):
        name = txt if txt else strings.get(tid2,''); m=re.match(r"step(\d+)/stage(\d)$", name or "")
        if m and e: rng[int(m.group(1))].append((s,e))
    kern={r[2]:(r[0],r[1],strings.get(r[3],'')) for r in c.execute('select start,end,correlationId,demangledName from CUPTI_ACTIVITY_KIND_KERNEL')}
    launches=sorted((r[0],r[1]) for r in c.execute('select start,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME') if r[1] in kern)
    steps=sorted(rng); out={}
    for sn in steps:
        tot=solve=0.0; n=0
        for (s,e) in rng[sn]:
            for ls,cid in launches:
                if s<=ls<=e:
                    ks,ke,kn=kern[cid]; d=(ke-ks)/1e6; tot+=d; n+=1
                    if 'snap::CudaColumns' in kn: solve+=d
        out[sn]=(tot,solve,tot-solve,n)
    return out
res={h:per_step(h) for h in ('6da3c4f0','final')}
steps=sorted(res['final']); print("step(cycle) | 6da3c4f0 total / solve+assembly / rest (ms) | final total / solve+assembly / rest (ms) | diff total / solve / rest")
for sn in steps:
    a=res['6da3c4f0'][sn]; b=res['final'][sn]; print(f"{sn} | {a[0]:.1f} / {a[1]:.1f} / {a[2]:.1f} | {b[0]:.1f} / {b[1]:.1f} / {b[2]:.1f} | {b[0]-a[0]:+.1f} / {b[1]-a[1]:+.1f} / {b[2]-a[2]:+.1f}")
sel=[sn for sn in steps if sn>=steps[2]]  # steps 3..12
for h in ('6da3c4f0','final'):
    t=[res[h][sn][0] for sn in sel]; s=[res[h][sn][1] for sn in sel]; r=[res[h][sn][2] for sn in sel]
    print(f"{h} steps 3-12: total mean {st.mean(t):.1f} (sd {st.pstdev(t):.1f}, min {min(t):.1f}, max {max(t):.1f}); solve+assembly mean {st.mean(s):.1f} (sd {st.pstdev(s):.1f}); rest mean {st.mean(r):.1f} (sd {st.pstdev(r):.1f})")
