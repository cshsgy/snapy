import re,glob
d={}
for f in('D1.log','D2.log','D3.log','D4.log','D5.log','D6.log'):
    for l in open(f):
        m=re.match(r'RES (\w+):(\d):(\S+):(\S+):(\d) umin (\S+): peak (\S+) end (\S+) K',l)
        if m: d[(m[1],int(m[2]) if float(m[6]) or m[2]=='0' else 2,m[3],m[4],int(m[5]))]=(float(m[7]),float(m[8]))
def mx(s,c,w,t):
    v=[d[k] for k in d if k[:4]==(s,c,w,t)]; return len(v),max(x[0] for x in v),max(x[1] for x in v),v
print('| wind, step | | current off | current on | A off | A on | B1c off | B1c on | A on, gate 0 | B1c on, gate 0 |'); 
for w in('0.02','0.1'):
    for t in('27.5','110'):
        c=[mx(*q,w,t) for q in(('on',0),('on',1),('A',0),('A',1),('B1c',0),('B1c',1),('A',2),('B1c',2))]
        for i,n in((1,'peak'),(2,'end')): print(f'| {w} m/s, {t} s | {n} |',' | '.join('%.3g'%x[i] for x in c),'|',[x[0] for x in c])
        for n,x in(('A',c[3]),('B1c',c[5]),('A gate0',c[6]),('B1c gate0',c[7])): print('   ',n,'PASS' if all(x[i]<=min(c[0][i],c[1][i])+1e-3 for i in(1,2)) else 'FAIL',['p' if x[i]<=min(c[0][i],c[1][i])+1e-3 else 'f' for i in(1,2)])
