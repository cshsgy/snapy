"""Prints the figures of PART2.md for rules P and B with the closure off, in a lasting wind, and where the limit acts; and the flags of criteria_pb.md.
Needs Python only. Reads records/, records_p/, records_pb/ (or the directory given as argv[1] instead of records_pb/) and ../W_con.log."""
import json,os,sys
H=os.path.dirname(os.path.abspath(__file__)); N=sys.argv[1] if len(sys.argv)>1 else os.path.join(H,'records_pb')
ld=lambda p:[json.loads(l) for l in open(p) if l[:1]=='{']; old=lambda n:ld(os.path.join(H,'records',n+'.jsonl')); new=lambda n:ld(os.path.join(N,n+'.jsonl')); R='PBKD'
def cases(L):
    c={}
    for d in L: c.setdefault((d['g'],d['dt'],d['yl']),{})[d['rule'],d['i']]=d
    return c
f=lambda d:(d.get('G',0.),d.get('tr',0.),d.get('peak',0.))
def growth(lab,L,show):
    C=cases(L); n=0; bad=[]; top={r:[0.,0.,0.] for r in R}; dif=[]
    print('\n## Growth,',lab,'(largest over all starts: growth per step / transient'+(' / 40-step peak, K)' if 'filter off' in lab else ')'))
    for k in sorted(C):
        c=C[k]; I=sorted({i for r,i in c}); have=[r for r in R if all((r,i) in c for i in I)]; m={r:[max(f(c[r,i])[j] for i in I) for j in range(3)] for r in have}
        for r in have: top[r]=[max(a,b) for a,b in zip(top[r],m[r])]
        x=any(abs(a[0]-b[0])>1e-5 or abs(a[1]-b[1])>1e-3*b[1] or abs(a[2]-b[2])>1e-2*b[2] for i in I for a,b in[(f(c['K',i]),f(c['D',i]))]); n+=x; dif+=[k] if x else []
        for r in 'PB':
            if r in have:
                br=any(c[r,i].get('broken') and not(c['K',i].get('broken') or c['D',i].get('broken')) for i in I)
                if m[r][0]>max(m['K'][0],m['D'][0])+1e-3 or br: bad.append((r,k))
        if show and x: print('g=%g %g s %.2f:'%k,' | '.join('%s %.6f / %.4g'%(r,m[r][0],m[r][1])+(' / %.2e'%m[r][2] if m[r][2] else '') for r in have))
    print('all',len(C),'cases, K and D differ in',n,'| missing:',[r for r in R if any((r,0) not in c for c in C.values())]); print('   largest:',' | '.join('%s %.6f / %.4g'%(r,*top[r][:2])+(' / %.2e'%top[r][2] if top[r][2] else '') for r in R if top[r][0]))
    for a,b in(('B','K'),('P','K'),('P','B')):
        q=[(abs(c[a,i].get('G',0)-c[b,i].get('G',0)),abs(c[a,i].get('tr',0)/c[b,i].get('tr',1)-1)) for c in C.values() for r,i in c if r==a and(b,i) in c and 'tr' in c[a,i]];
        if q: print('   %s and %s, one start: growth differs by at most %.1e, transient by %.1e relative'%(a,b,max(x[0] for x in q),max(x[1] for x in q)))
    print('   cases with transient above 10:',' '.join('%s %d'%(r,sum(max([f(c[r,i])[1] for q,i in c if q==r]+[0])>10 for c in C.values())) for r in R),'| flags:',bad or 'none'); return C
P_=os.path.join(H,'records_p','growth_'); po=ld(P_+'on.jsonl'); pf=ld(P_+'off.jsonl')
D_=lambda L:[d for d in L if d['rule']=='D']; no0=lambda L:[d for d in L if d['i']<12]
growth('closure on, filter on',po+D_(old('growth_closure_on_filter_on')),True); growth('closure on, filter off (12 starts, no 40-step runs for P)',pf+D_(no0(old('growth_closure_on_filter_off'))),True)
gon=new('growth_off_on'); gof=new('growth_off_off'); lim=sum(d['dg'].get('lim_solves',0) for d in gon+gof); print('\nclosure off, P, B and K with the limit on: runs',len(gon)+len(gof),'solves in which the limit acts',lim)
growth('closure off, filter on',gon+D_(old('growth_closure_off_filter_on')),True); growth('closure off, filter off',gof+D_(old('growth_closure_off_filter_off')),True)
for n,L in(('growth_closure_off_filter_on',gon),('growth_closure_off_filter_off',gof)):
    a={(d['g'],d['dt'],d['yl'],d['i'],d['rule']):f(d) for d in old(n)}; q=[(d['rule'],f(d)==a[k]) for d in L for k in[(d['g'],d['dt'],d['yl'],d['i'],d['rule'])] if k in a]; print(n+': K and B with the limit on equal the records with it off:',' '.join('%s %d of %d'%(r,sum(e for s,e in q if s==r),sum(s==r for s,e in q)) for r in 'KB'))
print('\n## Lasting wind, design A, 81 runs per rule'); W={(d['rule'],d['job']):d for d in new('wind')}; J=list(dict.fromkeys(j for r,j in W)); rec={d['job']:d for d in ld(os.path.join(H,'..','W_con.log'))}
def valid(j):
    _,ct,gate,w=j['job'].split(':')[:4]; V=float(w); return abs(-j['wind_mean']-V)<=.1*V and j['in20']>=.9 and j['status']=='ok' and j['steps']==j['of'] and (j['act_max']==0 if w=='0.005' and gate!='0' else j['act_steps']>=.95 and j['act_last10'])
print('old rule against the earlier records: peak and last identical in',sum(W['D',j]['peak']==rec[j]['peak'] and W['D',j]['end']==rec[j]['end'] for j in J),'of',len(J)); flags=[]; nd=0
for lab,p in(('closure on, gate 0','A:1:0:'),('closure on, gate 0.01','A:1:.01:'),('closure off','A:0:.01:')):
    print('#',lab)
    for w in('0.1','0.02','0.005'):
        for dt in('27.5','44','110'):
            Q=[j for j in J if j.startswith(p+w+':'+dt+':')]; g=lambda r,m:[W[r,j][m] for j in Q]; x=sum(any(abs(W['K',j][m]-W['D',j][m])>1e-6 for m in('peak','end')) for j in Q); nd+=x
            e={r:max(W[r,j][m]-max(W['K',j][m],W['D',j][m]) for j in Q for m in('peak','end')) for r in 'PB'}; h={r:max(W[r,j][m]-W['D',j][m] for j in Q for m in('peak','end')) for r in 'PBK'}
            for r in 'PB':
                flags+=[(r,j) for j in Q if max(W[r,j][m]-max(W['K',j][m],W['D',j][m]) for m in('peak','end'))>.1 or (W[r,j]['status']!='ok' and W['K',j]['status']==W['D',j]['status']=='ok')]
            print('%s m/s %s s: K, D differ in %d of %d | above worse of K and D: P %+.2g B %+.2g K | above D: P %+.2g B %+.2g K %+.2g K | at most 0.1 K:'%(w,dt,x,len(Q),e['P'],e['B'],h['P'],h['B'],h['K']),' '.join('%s %s'%(r,'yes' if max(g(r,'peak'))<=.1 else 'no') for r in R),'| valid:',' '.join('%s %d'%(r,sum(valid(W[r,j]) for j in Q)) for r in R))
print('K and D differ in',nd,'of',len(J),'runs | reversed faces in the jump: '+' '.join('%s %d'%(r,sum(W[r,j]['dg'].get('rev_contact',0) for j in J if j[2]=='1')) for r in R)+' (closure on) | limit acts in solves:',' '.join('%s %d'%(r,sum(W[r,j]['dg'].get('lim_solves',0) for j in J)) for r in 'PBK'),'| not finished:',[k for k,d in W.items() if d['status']!='ok'],'| flags:',len(flags))
for r,j in flags: print('  flag',r,j,'above the worse of K and D by %+.3g (peak) %+.3g (last) K; valid:'%tuple(W[r,j][m]-max(W['K',j][m],W['D',j][m]) for m in('peak','end')),' '.join('%s %s'%(q,'yes' if valid(W[q,j]) else 'no') for q in R))
print('\n## Where the limit acts, 39 limit cases'); L=new('limit_counts'); fam=lambda d:'growth, filter, dry gas (24 starts)' if d['set']=='growth' else '8 columns, filter, dry gas (4)' if d['set']=='filter' else {'em':'windy thin layer (2)','ep':'over-pressured layer (2)'}.get(d['job'][:2],'noise, vapour in the upper gas (1)' if ':.05:' in d['job'][:10] else 'noise over dry gas (6)')
K=('solves','solves_acted','solves_big','faces','faces_acted','faces_big'); print('runs acted / above round-off; solves acted / above round-off of all; faces acted / above round-off of all')
for s in ['all']+list(dict.fromkeys(map(fam,L))):
    for r in 'PBKD':
        v=[d for d in L if d['rule']==r and s in('all',fam(d))]; t={k:sum(d[k] for d in v) for k in K}; print('%-36s %s runs %d / %d of %d; solves %d / %d of %d; faces %d / %d of %d; most withheld %.2g of the density'%(s,r,sum(d['solves_acted']>0 for d in v),sum(d['solves_big']>0 for d in v),len(v),t['solves_acted'],t['solves_big'],t['solves'],t['faces_acted'],t['faces_big'],t['faces'],max(d['withheld'] for d in v)))
for d in L:
    if d['set']=='case' and d['job'][:2] in('em','ep') : print('  ',d['job'],d['rule'],'solves %d / %d, faces %d / %d, most withheld %.2g'%(d['solves_acted'],d['solves_big'],d['faces_acted'],d['faces_big'],d['withheld']))
M=ld(os.path.join(H,'records_p','limit.jsonl')); nm=lambda d:d.get('job',(d.get('yl'),d.get('dt'),d.get('i')))
print('\n## Bound on the heat left by the limit, shares of one sign');
for r in R: print(r,'one solve %.3g K (%s), one run %.3g K (%s)'%(max((d['b_solve_K'],str(nm(d))) for d in M if d['rule']==r)+max((d['b_run_K'],str(nm(d))) for d in M if d['rule']==r)))
print('\n## Layer runs against the old rule alone, peak and last, K'); G={(d['rule'],d.get('job')):d for d in M}
for j in('em:20:110','em:20:27.5','ep:0.05:110','ep:0.05:27.5'): print('%-13s'%j,' '.join('%s %+.3f / %+.3f'%(r,G[r,j]['peak']-G['D',j]['peak'],G[r,j]['end']-G['D',j]['end']) for r in 'PBK'))
