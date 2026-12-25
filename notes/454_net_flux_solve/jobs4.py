"""Writes the job lists of RULE4.md: g_imp.txt, g_exp.txt (gate0.py), ctl.txt, con.txt (wind.py)."""
from itertools import product as P
cl=('0:.01','1:.01','1:0'); w=lambda n,l:open(n,'w').write('\n'.join(l))
w('g_imp.txt',[f'dr:{s}:{y}:{v}:{d}:{q}' for y,v,d,q,s in P(('.8','.9'),('0.02','0.1'),('110','27.5'),(21,22,23),('on:0:.01','on:1:.01','A:1:0','B1c:1:0'))])
w('g_exp.txt',[f'mv:expl:{c}:{g}' for g,c in P(('0','-0.001','-10'),cl)]+['un:0:0','un:0:-10','un:.01:-10']+[f'dr:expl:{c}:{y}:{v}:.3125:{q}' for y,v,q,c in P(('.8','.9'),('0','0.02','0.1'),(21,22,23),cl)])
w('ctl.txt',[f'{s}:{k}:{v}:{d}:12:{y}' for s,y,v,d,k in P(('A','B1c'),('.8:.8','.05:.05'),('0.1','0.02','0.005','0'),('27.5','44','110'),cl)])
w('con.txt',[f'{s}:{k}:{v}:{d}:{q}:.8:.05' for s,v,d,k,q in P(('on','A','B1c'),('0.1','0.02','0.005'),('110','44','27.5'),cl,(12,13,14))])
