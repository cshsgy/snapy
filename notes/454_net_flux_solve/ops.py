"""Scalar operation count per cell of the block-tridiagonal elimination shared by all variants: 3x3 blocks, 3 right-hand sides (y and the two wall vectors)."""
n=3
lu=sum((n-k-1)*(1+2*(n-k-1)) for k in range(n))                 # factor
tri=lambda m:m*(2*n*n-n)                                          # solve m right-hand sides
f=2*n**3+lu+tri(n)+3*(2*n*n)+tri(3)                              # a-=b*a', LU, a'=A^-1 c, 3 rhs updates and solves
b=3*2*n*n; w=2*2*n
print('per cell: forward',f,'back',b,'wall correction',w,'total',f+b+w)
