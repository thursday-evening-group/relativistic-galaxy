#include <math.h>
/* same as A.tone_map(stretch 25): asinh on the mean, clip by the largest channel so hue is kept, sRGB */
void tone(long n,const float*in,float s,unsigned char*out){ static unsigned char L[65537]; static int ok=0;
 if(!ok){for(int i=0;i<=65536;i++){double v=i/65536.;v=v<=.0031308?12.92*v:1.055*pow(v,1/2.4)-.055;L[i]=(unsigned char)(v*255+.5);}ok=1;}
 float a=1/asinhf(s);
 #pragma omp parallel for
 for(long i=0;i<n;i++){const float*p=in+3*i;float I=(p[0]+p[1]+p[2])/3;if(I<=0){out[3*i]=out[3*i+1]=out[3*i+2]=0;continue;}
  float f=asinhf(s*I)*a/I,r=p[0]*f,g=p[1]*f,b=p[2]*f,m=fmaxf(r,fmaxf(g,b));if(m>1){r/=m;g/=m;b/=m;}
  out[3*i]=L[(int)(r*65536)];out[3*i+1]=L[(int)(g*65536)];out[3*i+2]=L[(int)(b*65536)];}}
