"""Prints the rule K figures of PART2.md from records/. Needs Python only, no snapy."""
import json,os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'records'); ld=lambda n:[json.loads(l) for l in open(os.path.join(D,n+'.jsonl'))]
def growth(name,rows,rules='DBK'):
    print('\n##',name)
    for r in rules:
        for l in (0,1):
            v=[j for j in rows if j['rule']==r and j['lim']==l]
            if not v: continue
            c={}
            for j in v: c.setdefault((j['yl'],j['g'],j['dt']),[]).append(j)
            tr=[max(j.get('tr',0) for j in x) for x in c.values()]; s=lambda k:sum(j['dg'].get(k,0) for j in v)
            print('%s limit %d: %d cases, %d starts, growth %.4f, transient %.4g, cases above 10: %d, largest face heat change on a reversed face %.3g K, limited cells %d'%(r,l,len(c),len(v),max(j.get('G',0) for j in v),max(tr),sum(t>10 for t in tr),max(j['dg'].get('rev_dH_K',0) for j in v),s('lim_cells')))
growth('Section 3: closure on, filter on',ld('growth_closure_on_filter_on')); growth('closure on, filter off',ld('growth_closure_on_filter_off'))
growth('closure off, filter on',ld('growth_closure_off_filter_on')); growth('closure off, filter off',ld('growth_closure_off_filter_off'))
growth('limit, 0.80 over dry gas',ld('growth_limit_dry')); growth('limit, closure on, 0.05 gas',ld('growth_limit_closure_on')); growth('limit, closure off',ld('growth_limit_closure_off'))
C={(j['job'],j['rule'],j['lim']):j for j in ld('cases')}
print('\n## Section 6: last (peak) contact temperature error, K')
for a in sorted({k[0] for k in C if k[0][:3] in('mov','dr:') or k[0].startswith('nz:.8:.05')}):
    e={r:C.get((a,r,0)) for r in 'DBK'}; x=C.get((a,'K',1)); q=lambda j:'%.4g (%.4g)'%(j['end'],j['peak']) if j else '-'
    print('%-22s'%a,' | '.join(r+' '+q(e[r]) for r in 'DBK'),'| K+limit',q(x),'| K/B %.3f, K-B %.3g K'%(e['K']['end']/e['B']['end'],e['K']['end']-e['B']['end']))
print('\n## Section 6: lowest mass fraction, cell-stages and cell-steps short, conservation')
for lab,p in (('0.80 over dry gas','nz:.8:0:'),('nearly empty layer, over-pressure','ep:'),('nearly empty layer, wind (not a test)','em:')):
    for r in 'DBK':
        for l in (0,1):
            v=[j for k,j in C.items() if k[0].startswith(p) and k[1:]==(r,l)]
            if v: print(lab,r,'limit',l,'runs',len(v),'lowest %.3g'%min(j['min_y'] for j in v),'short',sum(j['short_stage'] for j in v),sum(j['short_step'] for j in v),'conservation %.1e'%max(max(j['cons_mass']+[j['cons_energy']]) for j in v))
f=ld('filter_dry')
for l in (0,1): v=[j for j in f if j['lim']==l]; print('8 columns, filter, dry gas K limit',l,'runs',len(v),'lowest %.3g'%min(j['ms'] for j in v),'short',sum(j['sh'] for j in v),sum(j['ss'] for j in v),*(['most negative content before the transfer, relative to the density %.2g'%-max(j['dg'].get('lim_negQ',0) for j in v)] if l else []))
R=ld('rest'); d={j['job']:j for j in R if j['rule']=='D'}
print('\n## Section 6: contacts at rest')
for r,l in (('D',0),('S',0),('B',0),('K',0),('K',1)):
    v=[j for j in R if (j['rule'],j['lim'])==(r,l)]; s=lambda k:sum(j['dg'].get(k,0) for j in v)
    print(r,'limit',l,'runs',len(v),'jump face near-zero %d and reversed %d of %d'%(s('j_zero'),s('j_rev'),s('j_faces')),'last error %.3e to %.3e K'%(min(j['end'] for j in v),max(j['end'] for j in v)),'peak %.3e K'%max(j['peak'] for j in v),'largest difference from D %.2g K'%max(abs(j['end']-d[j['job']]['end']) for j in v),'limited cells',s('lim_cells'))
print('\n## Section 3: growth starts with the jump face counted')
for n in ('rest_growth_closure_on','rest_growth_closure_off'):
    N={(j['rule'],j['lim'],j['yl'],j['dt'],j['i']):j for j in ld(n)}; D0={k[2:]:j for k,j in N.items() if k[0]=='D'}
    print(n,'largest change of a transient from D: %.4f'%max(abs(j['tr']-D0[k[2:]]['tr']) for k,j in N.items()))
    for k,j in sorted(N.items(),key=str):
        if k[:2]==('K',0) and j['dg']['rev']==0: print('  K has no reversed face:',k[2:],j['start'],'transient','%.4g'%j['tr'],'D','%.4g'%D0[k[2:]]['tr'],'B','%.4g'%N[('B',0)+k[2:]]['tr'],'S','%.4g'%N[('S',0)+k[2:]]['tr'],'D reversed',D0[k[2:]]['dg']['rev'])
