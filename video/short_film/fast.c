#include <math.h>
#include <stdlib.h>
#include <string.h>
/* Latency Method, star by star: contraction, light delay (causal root), Doppler through a colour table, bilinear splat. */
void render(long n,const float*X,const float*lnA,const float*lnT,double beta,double ct,double b,double soft2,
 const double*f,const double*ri,const double*up,int W,int H,double scale,const float*tab,int nt,double t0,double dt,double add,double*img){
 double g=1/sqrt(1-beta*beta),om=1-beta*beta; int nth=2; size_t sz=(size_t)W*H*3; float*buf=calloc(sz*nth,sizeof(float));
 #pragma omp parallel for num_threads(2) schedule(static)
 for(int th=0;th<nth;th++){ float*o=buf+sz*th;
  for(long i=n*th/nth;i<n*(th+1)/nth;i++){
   double px=X[3*i]/g+beta*ct,py=X[3*i+1],pz=X[3*i+2]+b,vp=beta*px,p2=px*px+py*py+pz*pz,s=sqrt(vp*vp+om*p2);
   double dl=vp>0?p2/(vp+s):(s-vp)/om, x=px-beta*dl, r2=x*x+py*py+pz*pz, r=sqrt(r2);
   double z=(x*f[0]+py*f[1]+pz*f[2])/r,cx=(x*ri[0]+py*ri[1]+pz*ri[2])/r,cy=(x*up[0]+py*up[1]+pz*up[2])/r,q=sqrt(cx*cx+cy*cy);
   double k=scale*(q>1e-12?atan2(q,z)/q:1),sx=W*.5+k*cx,sy=H*.5-k*cy;
   if(!(sx>=0&&sx<W-1&&sy>=0&&sy<H-1))continue;
   float lD=logf(1/(g*(1+beta*x/r))),u=(lnT[i]+lD-t0)/dt; if(u<0)continue; if(u>nt-1.001f)u=nt-1.001f;
   int j=(int)u; float w=u-j,l0=lnA[i]-logf(r2+soft2)+add; const float*A=tab+3*j;
   int ix=(int)sx,iy=(int)sy; float fx=sx-ix,fy=sy-iy; float*d=o+3*((size_t)iy*W+ix);
   for(int c=0;c<3;c++){ float F=expf(l0+A[c]*(1-w)+A[c+3]*w); d[c]+=F*(1-fx)*(1-fy); d[c+3]+=F*fx*(1-fy); d[c+3*W]+=F*(1-fx)*fy; d[c+3*W+3]+=F*fx*fy; }
  }}
 for(size_t i=0;i<sz;i++) img[i]=(double)buf[i]+buf[i+sz]; free(buf);}
