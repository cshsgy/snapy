"""Prints the figures of rules P, K, B and D for PART2.md from records_p/, and the verdict on the limits of criteria_p.md. Needs Python only, no snapy."""
import json,os,sys
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'records_p') if len(sys.argv)<2 else sys.argv[1]
ld=lambda n:[json.loads(l) for l in open(os.path.join(R,n+'.jsonl'))]; key=lambda d:d['job'] if 'job' in d else (d['yl'],d['g'],d['dt'],d['filt'],d['i'])
L={(d['rule'],key(d)):d for d in ld('limit')}; C={(d['rule'],key(d)):d for d in ld('contacts')}; GR={(d['rule'],key(d)):d for n in('growth_on','growth_off') for d in ld(n)}
pk=lambda d:d.get('peak',d.get('pk')); jobs=lambda T:list(dict.fromkeys(k[1] for k in T)); LAY=('em:20:110','em:20:27.5','ep:0.05:110','ep:0.05:27.5')
print('## Whole runs, limit on: peak / last contact temperature error, K')
for a in jobs(L):
    if isinstance(a,str): print('%-18s'%a,' | '.join('%s %.4g / %.4g'%(r,pk(L[r,a]),L[r,a]['end']) for r in 'PBKD'))
print('\n## Limit 1'); ok1=True
for a in LAY:
    e={r:L[r,a]['peak'] for r in 'PBKD'}; x=e['P']-max(e['B'],e['D']); ok1&=x<=.1; print('%-14s P - worse of B and D = %+.4f K'%(a,x),'met' if x<=.1 else 'MISSED','| all layers %+.4f'%(L['P',a]['peak_all']-max(L['B',a]['peak_all'],L['D',a]['peak_all'])))
print('limit 1:','met' if ok1 else 'MISSED')
print('\n## Limit 2: bound for shares of one sign, largest over the limit cases')
for r in 'PBKD': print(r,'one solve %.4g K (%s), run %.4g K (%s)'%(max((d['b_solve_K'],str(a)) for (q,a),d in L.items() if q==r)+max((d['b_run_K'],str(a)) for (q,a),d in L.items() if q==r)),'runs',sum(q==r for q,a in L),'over 0.1 K:',[str(a) for (q,a),d in L.items() if q==r and max(d['b_solve_K'],d['b_run_K'])>=.1])
print('\n## Limit 3: contacts, P - K'); ok=True
for lab,p in (('rest','rest'),('moving','mov'),('drift','dr:'),('strong noise (not part of the limit)','nz')):
    J=[a for a in jobs(C) if a.startswith(p)]; f=lambda k,q:max((C['P',a][k]-C[q,a][k],a) for a in J); x=max(f('end','K'),f('peak','K'))
    if p!='nz': ok&=x[0]<=1e-9
    print(lab,len(J),'cases: largest P - K %.3g K (%s), largest |P - K| %.3g K;'%(x+(max(abs(C['P',a][k]-C['K',a][k]) for a in J for k in('end','peak')),)),'peak up to',' '.join('%s %.4g'%(r,max(C[r,a]['peak'] for a in J)) for r in 'PBKD'))
    for a in J:
        if p=='mov' or max(abs(C['P',a]['peak']-C[r,a]['peak']) for r in 'BKD')>.1: print('  ',a,' '.join('%s %.4g/%.4g'%(r,C[r,a]['peak'],C[r,a]['end']) for r in 'PBKD'))
print('limit 3:','met' if ok else 'MISSED')
print('\n## Limit 4: growth'); ok=True; dry=[d for (r,a),d in L.items() if not isinstance(a,str)]
for lab,v in (('filter on, 0.05 gas',[d for k,d in GR.items() if d['filt']]),('filter off, 0.05 gas',[d for k,d in GR.items() if not d['filt']]),('filter on, dry gas',dry)):
    g={}
    for d in v: c=g.setdefault((d['rule'],d['yl'],d['dt']),[0,0,0]); c[0]=max(c[0],d['G']); c[1]=max(c[1],d['tr']); c[2]+=1
    bad=[(k[1:],g[k],g[('K',)+k[1:]]) for k in g if k[0]=='P' and (g[k][0]>max(1.001,g[('K',)+k[1:]][0]) or g[k][1]>1.01*g[('K',)+k[1:]][1])]; ok&=not bad
    for r in 'PKBD':
        w=[c for k,c in g.items() if k[0]==r]
        if w: print(lab,r,len(w),'cases',sum(c[2] for c in w),'starts: growth %.6f, transient %.5g'%(max(c[0] for c in w),max(c[1] for c in w)))
    print('  cases where P misses:',bad); q=[(abs(d['G']-e['G']),abs(d['tr']-e['tr'])) for d in v if d['rule']=='P' for e in v if e['rule']=='K' and key(e)==key(d)]; print('  largest |P - K| of one start: growth %.2g, transient %.2g'%(max(x[0] for x in q),max(x[1] for x in q)))
print('limit 4:','met' if ok else 'MISSED')
print('\n## Limit 5: conservation and lowest mass fraction'); ok=True
for r in 'PKBD':
    v=[d for T in(L,C) for (q,a),d in T.items() if q==r and isinstance(a,str)]; cons=lambda d:max(d['cons']) if 'cons' in d else max(d['cons_mass']+[d['cons_energy']]); low=lambda d:d.get('min_y',d.get('ms')); sh=lambda d:d.get('short_stage',d.get('sh',0))+d.get('short_step',d.get('ss',0))
    a=max(map(cons,v)); b=min(map(low,v)); n=sum(map(sh,v)); print(r,len(v),'runs: largest relative change %.2g, lowest mass fraction %.3g, cells short %d'%(a,b,n),'not finished:',[key(d) for d in v if d.get('status','ok')!='ok' or d.get('err')])
    if r=='P': ok=a<=1e-13 and n==0
print('limit 5:','met' if ok else 'MISSED')
print('\n## A share of the opposite sign: faces (of all of that kind), most negative share, largest effect of that gas in a cell, K')
for lab,T in (('limit cases',L),('contacts and noise',C),('growth, 0.05 gas',GR)):
    for r in 'PBKD':
        v=[d for (q,a),d in T.items() if q==r]
        if v: print(lab,r,'; '.join('%s %d of %d, %.3g, %.2g K'%((n,)+(lambda z:(sum(x[0] for x in z),sum(x[1] for x in z),min(x[2] for x in z),max(x[3] for x in z)))([d['neg_'+n] for d in v])) for n in('rev','zero','exp')))
print('\n## Faces with the largest bound')
for a in ('em:20:110','ep:0.05:110'):
    w=L['K',a]['worst']; print(a,'K: face %d/%d, water used %.4g, in the explicit flux %.3g; E %.6g J/m2, from the mismatch %.6g; shares of E, the flux\'s own species at the face state: '%(*w['face'],w['y_used'][2],w['y_explicit'][2],w['E'],w['E_mismatch']),' '.join('%.4f'%x for x in w['share']))
v=[(d['mis_cell_K'],str(a)) for (r,a),d in L.items() if r=='K']; print('largest effect of the mismatch in one cell and solve, K: %.4g K (%s)'%max(v),'; P %g'%max(d['mis_cell_K'] for (r,a),d in L.items() if r=='P'))
