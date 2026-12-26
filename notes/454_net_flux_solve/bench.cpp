// CPU time of one column solve: snapy's own kernels (assemble, solve with the wall correction, redistribute) against the net-flux assembly,
// which uses the same block solver. One column, 3 gases, FP64, one thread. Input column and check values from bench.py.
// argv: input file, rule D (default) or K, limit 1 or 0 (default: off with D, on with K), repeats (default 20000). D: the old rule (provisional), donor cell on
// reversed and near-zero faces. K (withdrawn): species from the reconstruction on the net flux's upwind side, heat with them on those faces.
// The check values of D are without the limit.
// The time of K includes the enthalpy of the reconstructed faces, not the reconstruction itself, which the explicit flux needs anyway.
#include <chrono>
#include <cstdio>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include "src/implicit/vic_kernels.h"
using namespace snap; using M=Eigen::Matrix<double,3,3>; using V=Eigen::Matrix<double,3,1>; using D=std::vector<double>;
int main(int c,char**v){ const bool K_=c>2&&v[2][0]=='K', lim=c>3?v[3][0]=='1':K_; FILE*f=fopen(v[1],"rb"); int n; if(fread(&n,4,1,f)!=1) return 1; double hd[3]; if(fread(hd,8,3,f)!=3) return 1; double h=hd[0],g=hd[1],dz=hd[2];
 const int nv=7; D w(nv*n),L(nv*n),F(nv*(n+1)),ref(nv*n),refA(nv*n),gam(n+2),W0(3); auto rd=[&](D&x){ return fread(x.data(),8,x.size(),f)==x.size(); };
 if(!rd(w)||!rd(L)||!rd(F)||!rd(ref)||!rd(refA)) return 1;
 D fs(10*(n-1)),refK(nv*n),refN(nv*n); // face states (side 0 below, 1 above; rho,v,p,y1,y2), check values of K with and without the limit
 bool tail=rd(fs)&&rd(refK)&&rd(refN); if(K_&&!tail){ std::puts("rule K needs an input file written by the present bench.py"); return 1; }
 const D& chk=!K_?refA:lim?refK:refN; int nlim=0; const double Ru=8.314462618,mw[3]={.002016,.004002602,.018015},cr[3]={2.5,1.5,3.}; double R[3],C[3],H[3]; for(int s=0;s<3;++s){R[s]=Ru/mw[s];C[s]=R[s]*cr[s];H[s]=R[s]+C[s];}
 // padded arrays for the snapy kernels (cells -1..n)
 int P=n+2; D wp(nv*P),du(nv*P),mass(nv*P),area(P,1.),vol(P,dz),wl(P),wh(P),st(P),gp(P),piv(1),k0(P),k1(P); std::vector<M> a(P),b(P),cc(P); std::vector<V> de(P),z0(P),z1(P);
 for(int i=0;i<P;++i){int j=std::min(std::max(i-1,0),n-1); for(int k=0;k<nv;++k) wp[k*P+i]=w[k*n+j]; if(i==0||i==P-1) wp[1*P+i]*=-1; double y1=w[5*n+j],y2=w[6*n+j],r=(1-y1-y2)*R[0]+y1*R[1]+y2*R[2],q=(1-y1-y2)*C[0]+y1*C[1]+y2*C[2]; gp[i]=1+r/q; wl[i]=wh[i]=.5;}
 double kw=dz/12*g; // corrected potential-energy slope
 VicLayout Ly{n,2,P,1,false,false}; double kt0=-kw*(-.5),kt1=-kw*(-.5); (void)kt0;(void)kt1;
 char*op[18]={(char*)(du.data()+1),(char*)(mass.data()+1),(char*)(wp.data()+1),(char*)(gp.data()+1),(char*)(area.data()+1),(char*)(vol.data()+1),(char*)(a.data()+1),(char*)(b.data()+1),(char*)(cc.data()+1),(char*)(de.data()+1),(char*)(wl.data()+1),(char*)(wh.data()+1),(char*)st.data(),(char*)piv.data(),(char*)(z0.data()+1),(char*)(z1.data()+1),(char*)k0.data(),(char*)k1.data()};
 auto setdu=[&]{ for(int k=0;k<nv;++k) for(int i=0;i<n;++i) du[k*P+i+1]=L[k*n+i]; };
 int reps=c>4?std::atoi(v[4]):20000; auto now=[]{return std::chrono::steady_clock::now();}; auto us=[&](auto t0){return std::chrono::duration<double,std::micro>(now()-t0).count();};
 double ta=1e9,ts=1e9,tr=1e9,tn=1e9,tm=1e9,tf=1e9; int passes=0; double err=0; D out(nv*n);
 for(int trial=0;trial<9;++trial){ double sa=0,ss=0,sr=0,sn=0,sm=0,sf=0; int R_=reps/9;
  setdu(); auto t=now(); for(int r=0;r<R_;++r) for(int i=0;i<n;++i) vic_assemble_cell<double,3>(op,Ly,i,h,g,0); sa=us(t)/R_;
  std::vector<M> A0=a,B0=b,C0=cc; std::vector<V> d0=de; t=now(); for(int r=0;r<R_;++r){ std::memcpy(a.data(),A0.data(),P*sizeof(M)); std::memcpy(b.data(),B0.data(),P*sizeof(M)); std::memcpy(cc.data(),C0.data(),P*sizeof(M)); std::memcpy(de.data(),d0.data(),P*sizeof(V)); st[0]=0; vic_solve_column<double,3,2>(op,Ly,h,0,false);} ss=us(t)/R_;
  t=now(); for(int r=0;r<R_;++r) vic_constituent_column<double,3>(du.data()+1,wp.data()+1,mass.data()+1,de.data()+1,vol.data()+1,n,0,2,P,1); sr=us(t)/R_;
  // net-flux solve
  double *du_=du.data(); std::fill(du.begin(),du.end(),0.); 
  D rho(n),u(n),p(n),T(n),k(n),Z(n),hh(n),y(3*n),co(3*n),yf(3*(n-1)),Hf(n-1),A(n-1),A1(n-1),Fx(n-1),Cf(2*(n-1)),Fn(3*(n-1)),Gn(n-1),W1(n-1),th(3*n); std::vector<int> dn(n-1); double g2=g;
  for(int r=0;r<R_;++r){ auto t1=now();
   for(int i=0;i<n;++i){ rho[i]=w[i];u[i]=w[n+i];p[i]=w[4*n+i];y[n+i]=w[5*n+i];y[2*n+i]=w[6*n+i];y[i]=1-y[n+i]-y[2*n+i]; double rr=0,cv=0;for(int s=0;s<3;++s){rr+=y[s*n+i]*R[s];cv+=y[s*n+i]*C[s];} T[i]=p[i]/(rho[i]*rr);k[i]=rr/cv;Z[i]=std::sqrt((1+k[i])*p[i]*rho[i]);hh[i]=(rr+cv)*T[i]+.5*u[i]*u[i];for(int s=0;s<3;++s)co[s*n+i]=T[i]*(R[s]-k[i]*C[s]); }
   for(int q=0;q<n-1;++q){A[q]=F[q+1]+F[5*(n+1)+q+1]+F[6*(n+1)+q+1];dn[q]=A[q]<=0;} int it=0; double as=0,so=0;
   for(it=1;it<9;++it){ auto t2=now(); std::fill(a.begin(),a.end(),M::Identity()); for(auto&x:b)x.setZero(); for(auto&x:cc)x.setZero(); 
    // rhs without the faces
    for(int i=0;i<n;++i){ double lr=L[i]+L[5*n+i]+L[6*n+i]; double wr=0; int j=i; if(i==0) wr=kw*(-1.5*(L[0]+L[5*n]+L[6*n])+2*(L[1]+L[5*n+1]+L[6*n+1])-.5*(L[2]+L[5*n+2]+L[6*n+2])); else if(i==n-1) wr=kw*(1.5*lr-2*(L[i-1]+L[5*n+i-1]+L[6*n+i-1])+.5*(L[i-2]+L[5*n+i-2]+L[6*n+i-2])); else wr=kw*.5*((L[j+1]+L[5*n+j+1]+L[6*n+j+1])-(L[j-1]+L[5*n+j-1]+L[6*n+j-1]));
     V bb(lr,L[n+i],k[i]*(L[4*n+i]-wr)+co[i]*L[i]+co[n+i]*L[5*n+i]+co[2*n+i]*L[6*n+i]); de[i+1]=-bb;
     a[i+1](1,0)-=h*g; a[i+1](2,1)+=k[i]*u[i]; a[i+1](2,0)-=.5*k[i]*u[i]*u[i];
     double q=k[i]*kw; if(i==0){a[1](2,0)+=1.5*q;cc[1](2,0)-=2*q;} else if(i==n-1){a[n](2,0)-=1.5*q;b[n](2,0)+=2*q;} else {cc[i+1](2,0)-=.5*q;b[i+1](2,0)+=.5*q;} }
    k0[0]=-.5*k[0]*kw; k1[0]=.5*k[n-1]*kw;      // third point: K(2,0) = -k W, W(0,2)=-1/2 kw, W(n-1,n-3)=+1/2 kw
    for(int q=0;q<n-1;++q){ int d=dn[q]?q+1:q, d0_=A[q]<=0?q+1:q; double S0=A[q]/(h*rho[d0_]); A1[q]=A[q]*rho[d]/rho[d0_]; bool same=d==d0_&&std::fabs(A[q])>1e-10*h*(Z[q]+Z[q+1]);
     if(!K_){ for(int s=0;s<3;++s){int row=s?4+s:0; yf[s*(n-1)+q]=same?F[row*(n+1)+q+1]/A[q]:y[s*n+d];} Hf[q]=same?F[4*(n+1)+q+1]/A[q]:hh[d]; }
     else { const double*z=fs.data()+5*(n-1)*(dn[q]?1:0)+q; double y1=z[3*(n-1)],y2=z[4*(n-1)],y0=1-y1-y2; yf[q]=y0; yf[n-1+q]=y1; yf[2*(n-1)+q]=y2;
      Hf[q]=same?F[4*(n+1)+q+1]/A[q]:(H[0]*y0+H[1]*y1+H[2]*y2)*z[2*(n-1)]/(z[0]*(R[0]*y0+R[1]*y1+R[2]*y2))+.5*z[n-1]*z[n-1]; }
     double zs=1/(Z[q]+Z[q+1]),ZL=Z[q],ZR=Z[q+1],rd=rho[d],vd=u[d]; double sv[2]={ZL*zs,ZR*zs},sp[2]={zs,-zs},pv[2]={ZL*ZR*zs,-ZL*ZR*zs},pp[2]={ZR*zs,ZL*zs};
     double BB[2][3],MM[2][3]; for(int e=0;e<2;++e){int i=q+e; double isd=(i==d); double bv=h*rd*sv[e],bp=h*rd*sp[e],br=h*S0*isd; double mv=h*pv[e]+vd*bv+A1[q]*isd,mp=h*pp[e]+vd*bp,mr=vd*br; double ir=1/rho[i],vr=u[i]*ir;
      BB[e][0]=br-bv*vr;BB[e][1]=bv*ir;BB[e][2]=bp;MM[e][0]=mr-mv*vr;MM[e][1]=mv*ir;MM[e][2]=mp;}
     double GA=F[4*(n+1)+q+1];
     for(int e=0;e<2;++e){ int i=q+e; double sg=e?-1/dz:1/dz; double cf=0; for(int s=0;s<3;++s)cf+=co[s*n+i]*yf[s*(n-1)+q]; double gf=k[i]*(-sg*Hf[q]+.5*g)-sg*cf; double ca=0; for(int s=0;s<3;++s){int row=s?4+s:0; ca+=co[s*n+i]*F[row*(n+1)+q+1];}
      de[i+1](0)-=sg*(A[q]-A1[q]); de[i+1](2)-=k[i]*(sg*GA-.5*g*A[q])+sg*ca+gf*A1[q];
      for(int e2=0;e2<2;++e2){ M& B=e2==e?a[i+1]:(e2?cc[i+1]:b[i+1]); for(int s=0;s<3;++s){B(0,s)+=sg*BB[e2][s];B(1,s)+=sg*MM[e2][s];B(2,s)-=gf*BB[e2][s];} } }
     Fx[q]=0; }
    // walls: P = p -/+ Z v
    a[1](1,0)-=h*Z[0]/dz*u[0]/rho[0]; a[1](1,1)+=h*Z[0]/dz/rho[0]; a[1](1,2)-=h/dz; a[n](1,0)-=h*Z[n-1]/dz*u[n-1]/rho[n-1]; a[n](1,1)+=h*Z[n-1]/dz/rho[n-1]; a[n](1,2)+=h/dz;
    as+=us(t2); t2=now(); st[0]=0; vic_solve_column<double,3,2>(op,Ly,1.,0,false); so+=us(t2);
    bool ch=false; for(int q=0;q<n-1;++q){ int d=dn[q]?q+1:q,d0_=A[q]<=0?q+1:q; double zs=1/(Z[q]+Z[q+1]); double dvl=(de[q+1](1)-u[q]*de[q+1](0))/rho[q],dvr=(de[q+2](1)-u[q+1]*de[q+2](0))/rho[q+1]; double S0=A[q]/(h*rho[d0_]);
      Fx[q]=A1[q]+h*rho[d]*(Z[q]*dvl+Z[q+1]*dvr+de[q+1](2)-de[q+2](2))*zs+h*S0*de[d+1](0); int nw=Fx[q]<=0; if(nw!=dn[q])ch=true; Cf[q]=nw;} if(!ch)break; for(int q=0;q<n-1;++q)dn[q]=Cf[q]; }
   passes=it; sn+=as; sm+=so; auto t3=now();
   for(int q=0;q<n-1;++q){ for(int s=0;s<3;++s) Fn[s*(n-1)+q]=yf[s*(n-1)+q]*Fx[q]; Gn[q]=Hf[q]*Fx[q]; W1[q]=0; }
   if(lim){ bool any=false;   // one factor per donor cell and gas; the withheld mass keeps its donor's enthalpy and momentum
    for(int s=0;s<3;++s){int row=s?4+s:0; const double*fn=&Fn[s*(n-1)],*a_=&F[row*(n+1)];
     for(int i=0;i<n;++i){ double up=i<n-1?fn[i]:0,lo=i?fn[i-1]:0,O=(std::max(up,0.)+std::max(-lo,0.))/dz,au=i<n-1?a_[i+1]:0,al=i?a_[i]:0; double Q=std::max(0.,rho[i]*y[s*n+i]+L[row*n+i]+(au-al)/dz); bool nd=O>Q; th[s*n+i]=nd?Q/O:1.; any|=nd; } }
    if(any){ if(!r&&!trial) nlim++; for(int q=0;q<n-1;++q){ double Fs=0; for(int s=0;s<3;++s){ double&fn=Fn[s*(n-1)+q]; int d=fn<=0?q+1:q; double wn=(1-th[s*n+d])*fn; fn-=wn; Fs+=wn; Gn[q]-=wn*(H[s]*T[d]+.5*u[d]*u[d]); W1[q]+=wn*u[d]; } Fx[q]-=Fs; } } }
   double pr[7]={0}; for(int i=0;i<n;++i){ for(int s=0;s<3;++s){int row=s?4+s:0; double fu=i<n-1?Fn[s*(n-1)+i]-F[row*(n+1)+i+1]:0; out[row*n+i]=L[row*n+i]-(fu-pr[s])/dz; pr[s]=fu;}
    double gu=i<n-1?Gn[i]-F[4*(n+1)+i+1]:0,mu=i<n-1?Fx[i]-A[i]:0,wu=i<n-1?W1[i]:0; out[n+i]=de[i+1](1)+(wu-pr[5])/dz; out[4*n+i]=L[4*n+i]-(gu-pr[3])/dz+.5*g*(mu+pr[4]); pr[3]=gu;pr[4]=mu;pr[5]=wu;}
   { auto dd=[&](int i){ return (out[i]-L[i])+(out[5*n+i]-L[5*n+i])+(out[6*n+i]-L[6*n+i]); };   // corrected potential-energy work of the added mass, W@(dr-Lr) as in two.py
     out[4*n]+=kw*(-1.5*dd(0)+2*dd(1)-.5*dd(2)); for(int i=1;i<n-1;++i) out[4*n+i]+=kw*.5*(dd(i+1)-dd(i-1)); out[4*n+n-1]+=kw*(1.5*dd(n-1)-2*dd(n-2)+.5*dd(n-3)); }
   sf+=us(t3); (void)t1;(void)g2;(void)du_; }
  ta=std::min(ta,sa);ts=std::min(ts,ss);tr=std::min(tr,sr);tn=std::min(tn,sn/R_);tm=std::min(tm,sm/R_);tf=std::min(tf,sf/R_); }
 double e=0,s=0; for(int i=0;i<n;++i) for(int r:{0,1,4,5,6}){ double m=1e-300; for(int j=0;j<n;++j) m=std::max(m,std::fabs(chk[r*n+j])); e=std::max(e,std::fabs(out[r*n+i]-chk[r*n+i])/m); } (void)err;(void)s;
 printf("RES bench rule %s%s n %d: snapy assemble %.2f, solve %.2f, species transfer %.2f us per column | net flux: %d passes, assemble %.2f, solve %.2f (all passes), species, energy%s %.3f us, A in all %.3f | limit acted %d | check against the Python solve, rows mass, momentum, energy, He, H2O: %.1e\n",K_?"K":"D",lim?" with limit":"",n,ta,ts,tr,passes,tn,tm,lim?" and limit":"",tf,tn+tm+tf,nlim,e); }
