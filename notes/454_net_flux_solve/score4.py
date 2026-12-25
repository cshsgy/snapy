"""Scores RULE4.md from the logs. argv: section (explicit|gate0|control|wind)"""
import json,sys,itertools as it
def rd(f): return {j['job']:j for j in (json.loads(l) for l in open(f) if l[:1]=='{')}
sec=sys.argv[1]; P=lambda b:'PASS' if b else 'FAIL'; f3=lambda x:'%.3g'%x
if sec=='explicit':
    r=rd('G_exp.log')
    for y,w in it.product(('.8','.9'),('0','0.02','0.1')):
        for q in(21,22,23):
            a,b,c=(r.get(f'dr:expl:{k}:{y}:{w}:.3125:{q}') for k in('0:.01','1:.01','1:0'))
            if not(a and b and c): continue
            i=(all(z['status']=='ok' for z in(b,c)),c['peak']<=b['peak']+1e-3,c['end']<=b['end']+1e-3,c['wmax_end']<=1.1*b['wmax_end'])
            print(f'0{y}/0.05 {w} m/s seed {q}: peak/end off',f3(a['peak'])+'/'+f3(a['end']),'| gate .01',f3(b['peak'])+'/'+f3(b['end']),'| gate 0',f3(c['peak'])+'/'+f3(c['end']),'| max|w| end',f3(a['wmax_end']),f3(b['wmax_end']),f3(c['wmax_end']),'|',P(all(i)),'' if all(i) else i)
if sec=='gate0':
    r=rd('G_imp.log')
    for y,w,d in it.product(('.8','.9'),('0.02','0.1'),('27.5','110')):
        g=lambda k,q:r.get(f'dr:{k}:{y}:{w}:{d}:{q}'); Q=(21,22,23)
        if not all(g(k,q) for k in('on:0:.01','on:1:.01','A:1:0','B1c:1:0') for q in Q): continue
        ok=lambda z:z['status']=='ok'; V=lambda k,m:[g(k,q)[m] if ok(g(k,q)) else float('inf') for q in Q]
        print(f'0{y}/0.05 {w} m/s {d} s: current off',*(f3(max(V('on:0:.01',m))) for m in('peak','end')),'on',*(f3(max(V('on:1:.01',m))) for m in('peak','end')),[g('on:%d:.01'%c,q)['status'] for c in(0,1) for q in Q if not ok(g('on:%d:.01'%c,q))])
        for s in('A','B1c'):
            I=all(max(V(s+':1:0',m))<=min(max(V('on:0:.01',m)),max(V('on:1:.01',m)))+1e-3 for m in('peak','end')); J=[all(V(s+':1:0',m)[i]<=min(V('on:0:.01',m)[i],V('on:1:.01',m)[i])+1e-3 for m in('peak','end')) for i in range(3)]
            print('   ',s,'peak',f3(max(V(s+':1:0','peak'))),'end',f3(max(V(s+':1:0','end'))),'(i)',P(I),'(ii)',P(all(J)),J,'SMALL' if max(V(s+':1:0','peak'))<=.1 else 'not small')
def valid(j,w,ct,gate):
    V=float(w); v=[abs(-j['wind_mean']-V)<=.1*V,j['in20']>=.9,j['status']=='ok' and j['steps']==j['of']]
    v.append(j['act_max']==0 if w=='0.005' and gate!='0' else j['act_steps']>=.95 and j['act_last10']); return v
if sec=='control':
    r=rd('W_ctl.log'); bad=0; mx={}
    for a,j in r.items():
        s,ct,u,w,d=a.split(':')[:5]; V=float(w); ok=j['status']=='ok' and j['steps']==j['of'] and j['peak_all']<=.01 and max(abs(-j['wind_min']-V),abs(-j['wind_max']-V))<=(.02*V if V else 1e-4)
        k=(s,d); m=mx.setdefault(k,[0,0,0,0.]); m[0]+=1; m[1]+=ok; m[2]=max(m[2],j['peak_all']); m[3]=max(m[3],max(abs(-j['wind_min']-V),abs(-j['wind_max']-V))/(V or 1)) if V else m[3]
        if not ok: print('FAIL',a,j)
    for k,m in mx.items(): print(k,'pass %d of %d, largest |T-348| %.2e K, largest wind departure %.2f %%'%(m[1],m[0],m[2],100*m[3]))
if sec=='wind':
    r=rd('W_con.log'); C=(('0','.01'),('1','.01'),('1','0')); Q=(12,13,14)
    for w,d in it.product(('0.1','0.02','0.005'),('27.5','44','110')):
        G=lambda s,c,q:r.get(f'{s}:{c[0]}:{c[1]}:{w}:{d}:{q}:.8:.05')
        if not all(G(s,c,q) for s in('on','A','B1c') for c in C for q in Q): continue
        print(f'{w} m/s {d} s')
        for s in('on','A','B1c'):
            for c in C:
                z=[G(s,c,q) for q in Q]; v=[valid(j,w,*c) for j in z]; bad=['V'+''.join(str((1,2,3,'5' if w=='0.005' and c[1]!='0' else 4)[i]) for i in range(4) if not x[i]) for x in v if not all(x)]
                t=''
                if s!='on' and c[0]=='1':
                    S1=[];S2=[]
                    for i,q in enumerate(Q):
                        ref=[G('on',k,q) for k in C[:2] if all(valid(G('on',k,q),w,*k))]; o=G(s,C[0],q)
                        S1.append(None if not all(v[i]) or not ref else all(z[i][m]<=min(x[m] for x in ref) for m in('peak','end')))
                        S2.append(None if not all(v[i]) or not all(valid(o,w,*C[0])) else z[i]['peak']<=o['peak']+.05)
                    e=lambda S:'undecided' if None in S else P(all(S)); t=f'S1 {e(S1)} S2 {e(S2)}'+(' SMALL' if max(j['peak'] for j in z)<=.1 else ' not small')
                print('   %-4s %-9s peak %s end %s, wind mean %s in20 %.2f, acting %d-%d, %s %s'%(s,'off' if c[0]=='0' else 'on '+c[1],'/'.join(f3(j['peak']) for j in z),'/'.join(f3(j['end']) for j in z),'/'.join('%.4f'%-j['wind_mean'] for j in z),min(j['in20'] for j in z),min(j['act_min'] for j in z),max(j['act_max'] for j in z),'valid' if not bad else 'INVALID '+','.join(bad)+' '+str({j['status'] for j in z}),t))
