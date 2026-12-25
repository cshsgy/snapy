import sympy as sp
vl,vr,rl,rr,pl,pr,zl,zr=sp.symbols('v_L v_R rho_L rho_R p_L p_R Z_L Z_R',positive=True)
S=(zl*vl+zr*vr+pl-pr)/(zl+zr); P=(zr*pl+zl*pr+zl*zr*(vl-vr))/(zl+zr)
# rate of acoustic energy lost at one face: cell work -(P-p_L)(v_L) etc. summed: P(v_R-v_L)+S(p_R-p_L)+p_L v_L-p_R v_R
D=sp.simplify(-(P*(vr-vl)+S*(pr-pl)+pl*vl-pr*vr)-((pl-pr)**2+zl*zr*(vl-vr)**2)/(zl+zr)); print('identity residual',D)
q=rr*vr**2-(rl+rr)*vl*vr+rl*vl**2; H=sp.Matrix([[q.diff(a,b)/2 for a in (vl,vr)] for b in (vl,vr)]); print('det momentum form',sp.factor(H.det()))
g,cp1,cp2,R1,R2,c1,c2,T=sp.symbols('g cp_i cp_j R_i R_j cv_i cv_j T',positive=True)
k=R1/c1; print('pressure per unit volume carried in, cell i, donor j:',sp.simplify((k*(c2+R2)+R2-k*c2)*T-(1+k)*R2*T))
