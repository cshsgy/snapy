"""Old rule with the limit on the net flux: smooth profiles and lasting wind against the saved runs without the limit, scored as in criteria_dl.md; and the counts of limit 6 by stage from limit6/.
Needs Python only. Reads records_dl/, limit6/, ../W_ctl.log and ../W_con.log. Prints no sizes for the lasting wind."""
import json,os,csv,collections
H=os.path.dirname(os.path.abspath(__file__)); ld=lambda *p:[json.loads(l) for l in open(os.path.join(H,*p)) if l[:1]=='{']
s=ld('records_dl','smooth.jsonl'); print('## Smooth profiles, design A: %d runs, limit acts in %d, equal to the saved state to the last bit in %d'%(len(s),sum(x['lim_solves']>0 for x in s),sum(x['equal'] for x in s)))
print(dict(collections.Counter('closure '+('off' if x['job'].split(':')[2]=='0' else 'on, gate '+x['job'].split(':')[3]) for x in s)))
K=('status','steps','of','peak','end','peak_all','wind_mean','wind_min','wind_max','in20','act_steps','act_last10','act_min','act_max','stat')
def cmp(new,old,lab):
    print('\n## Lasting wind, %s: %d runs, limit acts in %d solves of %d, counter present in %d; every field equal to the saved run in %d'%(lab,len(new),sum(x['dg'].get('lim_solves',0) for x in new),sum(x['dg']['solves'] for x in new),sum('lim_solves' in x['dg'] for x in new),sum(all(x[k]==old[x['job']][k] for k in K) for x in new)))
c=ld('records_dl','wind_control.jsonl'); cmp(c,{x['job']:x for x in ld('..','W_ctl.log')},'control'); ok=collections.Counter(); al=collections.Counter()
for x in c:
    a=x['job'].split(':'); V=float(a[3]); g=x['status']=='ok' and x['steps']==x['of'] and x['peak_all']<=.01 and max(abs(-x['wind_min']-V),abs(-x['wind_max']-V))<=(.02*V if V else 1e-4); al[a[4]]+=1; ok[a[4]]+=g
print('control passes, by step:',{d:'%d of %d'%(ok[d],al[d]) for d in al})
R={x['job']:x for x in ld('..','W_con.log')}; w=ld('records_dl','wind.jsonl'); cmp(w,R,'contact'); W={x['job']:x for x in w}; C=('0:.01','1:.01','1:0')
def valid(x):
    _,ct,gate,v=x['job'].split(':')[:4]; V=float(v); return abs(-x['wind_mean']-V)<=.1*V and x['in20']>=.9 and x['status']=='ok' and x['steps']==x['of'] and (x['act_max']==0 if v=='0.005' and gate!='0' else x['act_steps']>=.95 and x['act_last10'])
P=lambda S:'undecided' if None in S else 'pass' if all(S) else 'FAIL'; n=collections.Counter()
for v in('0.1','0.02','0.005'):
    for dt in('27.5','44','110'):
        G=lambda s,c,q:(W if s=='A' else R)['%s:%s:%s:%s:%d:.8:.05'%(s,c,v,dt,q)]; o='%s m/s %s s |'%(v,dt)
        for c in C:
            z=[G('A',c,q) for q in(12,13,14)]; k=sum(map(valid,z)); sm=sum(x['peak']<=.1 for x in z); t='valid %d of 3, at most 0.1 K in %d of 3'%(k,sm); n[c,'valid']+=k; n[c,'at most 0.1 K']+=sm
            if c[0]=='1':
                S1=[];S2=[]
                for q,x in zip((12,13,14),z):
                    r=[G('on',b,q) for b in C[:2] if valid(G('on',b,q))]; f=G('A',C[0],q)
                    S1.append(None if not valid(x) or not r else all(x[m]<=min(y[m] for y in r) for m in('peak','end'))); S2.append(None if not valid(x) or not valid(f) else x['peak']<=f['peak']+.05)
                t+=', S1 %s, S2 %s'%(P(S1),P(S2)); n[c,'S1 '+P(S1)]+=1; n[c,'S2 '+P(S2)]+=1
            o+=' %s: %s |'%({'0:.01':'closure off','1:.01':'gate 0.01','1:0':'gate 0'}[c],t)
        print(o)
print('totals (runs for validity and size, groups of three seeds for S1 and S2):',{' '.join(k):v for k,v in n.items()})
print('\n## Limit 6 by stage, records in limit6/'); D=list(csv.DictReader(open(os.path.join(H,'limit6','limit6-signed-all-cases.csv'))))
Q={}
for d in D: Q[d['case'],d['rule'],d['species'],d['when'][:3]]=d
cut=sorted({d['case'] for d in D if d['rule']=='B' and d['counts_for_rule']=='yes'}); fl=lambda x:float(x) if x else 0.
print('counting cases',len(cut),'of',len({d['case'] for d in D}))
for w,t in(('(a)','any time in the step'),('(b)','after RK averages 1-2'),('(c)','end of step')):
    for r in 'BP':
        e={c:max((fl(Q[c,r,g,w][k]),g,k) for g in('H2','He','H2O') for k in('new_max_minus_D_pct','new_min_minus_D_pct')) for c in cut}; b=[c for c in cut if e[c][0]>.1]; m=max(cut,key=lambda c:e[c]); print(w,t,r,'above 0.1 %% in %d of %d, largest %.4g %% (%s, %s)'%(len(b),len(cut),e[m][0],e[m][1],m))
    own={r:max((fl(d[k]),d['species'],d['case']) for d in D if d['rule']==r and d['when'][:3]==w for k in('new_max_pct_jump','new_min_pct_jump')) for r in 'DBP'}; print('   own extreme beyond the starting range, % of the jump:',' | '.join('%s %.4g (%s, %s)'%(r,*own[r]) for r in 'DBP'))
print('saved scale: from limit6/limit6-cut-cases-corrected.md:',{r:sum(l.split('|')[i].strip()=='**FAIL**' for l in open(os.path.join(H,'limit6','limit6-cut-cases-corrected.md')) if l[:2]=='| ' and l.split('|')[1].strip().isdigit()) for r,i in(('B',8),('P',9))})
import statistics
print('\n## Time per solve of A, old rule, us, median of 20 (range); records_dl/timing.txt'); T=collections.defaultdict(list); Y=collections.defaultdict(list)
for l in open(os.path.join(H,'records_dl','timing.txt')):
    a=l.split()
    if a[0]=='load': print(l.strip()); continue
    T[a[0],a[1]].append(float(a[6])); Y[a[0]].append(sum(map(float,a[3:6])))
for i in('rest','move','empty'):
    m={v:statistics.median(T[i,v]) for v in('off','off2','on','on2')}; a=(m['off']+m['off2'])/2; b=(m['on']+m['on2'])/2
    print(i,' '.join('%s %.3f (%.2f-%.2f)'%(v,m[v],min(T[i,v]),max(T[i,v])) for v in m),'| identical copies differ by %.3f and %.3f'%(abs(m['off']-m['off2']),abs(m['on']-m['on2'])),'| today %.2f, limit off %.2f, on %.2f: +%.2f, %.1f %% of A'%(statistics.median(Y[i]),a,b,b-a,100*(b-a)/a))
