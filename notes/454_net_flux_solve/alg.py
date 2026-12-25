import sympy as sp
z=sp.symbols('z'); y=sp.symbols('y',real=True)
r1=1/(1+z); r2=sp.Rational(3,4)*(1-r1)+r1/(1+z/4); r3=sp.factor(sp.together((1-r2)/3+r2/(1+2*z/3)))
n,d=sp.fraction(r3); print('R =',r3); print('R(inf)',sp.limit(r3,z,sp.oo),'series',sp.series(r3-sp.exp(-z),z,0,5))
N=sp.expand(sp.expand(n.subs(z,sp.I*y))*sp.expand(sp.conjugate(n.subs(z,sp.I*y)))); D=sp.expand(sp.expand(d.subs(z,sp.I*y))*sp.expand(sp.conjugate(d.subs(z,sp.I*y))))
q=sp.factor(sp.expand(D-N)); print('|den|^2-|num|^2 on z=iy:',q); print('real roots',sp.real_roots(sp.Poly(sp.expand(D-N),y)))
