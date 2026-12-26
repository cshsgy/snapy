"""Prints the old rule's figures of PART2.md from records/ and records_p/. Needs Python only, no snapy."""
import json,os,collections
H=os.path.dirname(os.path.abspath(__file__)); ld=lambda *p:[json.loads(l) for l in open(os.path.join(H,*p)+'.jsonl')]
C=ld('records_p','contacts'); d=collections.defaultdict(dict)
for r in C: d[r['job']][r['rule']]=r
print('## Limit 3 as written: last and peak error above K\'s by more than 1e-9 K')
c51=[j for j in d if j[:2]!='nz']
for R in 'DPB':
    for m in('end','peak'):
        x=[(d[j][R][m]-d[j]['K'][m],j) for j in c51]; b=[j for a,j in x if a>1e-9]; print(R,m,'%d of %d, largest %.3g K (%s)'%(len(b),len(x),*max(x)),dict(collections.Counter(j.split(':')[0] for j in b)))
print('\n## Moving contacts and strong noise, peak / last, K')
for j in d:
    if j[:3]=='mov': print(j,*['%s %.4f / %.4f'%(R,d[j][R]['peak'],d[j][R]['end']) for R in 'DPBK'])
print('largest last error in %d noise runs:'%sum(j[:2]=='nz' for j in d),*['%s %.4f'%(R,max(d[j][R]['end'] for j in d if j[:2]=='nz')) for R in 'DPBK'])
print('\n## The limit with the old rule: off against on')
off={r['job']:r for r in ld('records','cases')+ld('records_p','old_rule_no_limit') if r['rule']=='D' and r['lim']==0}; n=e=0
for r in ld('records_p','limit'):
    if r['rule']=='D' and r.get('job') in off:
        a=off[r['job']]; q=lambda z:(z.get('peak',z.get('pk')),z['end'],z.get('min_y',z.get('ms'))); print(r['job'],'off: peak %.4f, last %.4f, lowest %.2g'%q(a),'| on: %.4f, %.4f, %.2g'%q(r))
for r in C:
    if r['rule']=='D' and r['job'] in off: a=off[r['job']]; n+=1; e+=all(a[k]==r[k] for k in('peak','end','min_y','y_over','peak_all','y_L1_layers'))
print('contacts and noise over 0.05 or 0.80 gas: %d of %d equal to the last bit'%(e,n))
print('\n## Growth with the old rule, limit off against on, closure on, filter on')
k=lambda r:(r['yl'],r['dt'],r['i']); o={k(r):r for r in ld('records','growth_closure_on_filter_on') if r['rule']=='D'}; g=ld('records_p','growth_old_rule_limit')
print('%d starts, %d equal in growth and transient; limit acts in %d solves'%(len(g),sum(r['G']==o[k(r)]['G'] and r['tr']==o[k(r)]['tr'] for r in g),sum(r['dg'].get('lim_solves',0) for r in g)),'| growth at most %.7f, transient %.4f'%(max(r['G'] for r in g),max(r['tr'] for r in g)))
