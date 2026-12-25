import glob
R={}
for f in sorted(glob.glob('M[0-9].log')):
    for t in open(f):
        if t.startswith('RES,'):
            q=t.strip().split(','); R[float(q[1]),float(q[2]),float(q[3]),q[4]]=q[5:]
S=('off','on','E','P','B0p','BVf','BVp','Bf','Bp','Bo')
if __name__=='__main__':
    print('| contact | gravity | step |'+'|'.join(S)+'|')
    for y in (.65,.8,.9):
        for g in (0.,-10.):
            for t in (110.,150.,200.,250.):
                print(f'| {y} | {g:g} | {t:g} |'+'|'.join((R[y,g,t,k][0]+{'STABLE':' S','MARGINAL':' M','UNSTABLE':' U'}[R[y,g,t,k][-1]]) if (y,g,t,k) in R else '-' for k in S)+'|')
    for k in S: 
        v=[(R[q]) for q in R if q[3]==k]; print(k,'n',len(v),'max transient %.3g'%max(float(x[3]) for x in v),'max sv %.3g'%max(float(x[4]) for x in v),'peak nl %.2g'%max(float(x[5]) for x in v),'broke',sum(int(x[6]) for x in v),'drift %.1e'%max(float(x[7]) for x in v),'nbad',sum(int(x[8]) for x in v),'eig start max',max(float(x[9]) for x in v),'rho range',min(float(x[2]) for x in v),max(float(x[2]) for x in v))
    for q in sorted(R):
        if q[3] in ('on','P','Bp','Bf','BVp') and (R[q][10]=='eig' or R[q][-1]=='MARGINAL'): print(q,R[q])
