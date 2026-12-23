"""Majestic-look tests: the same galaxy with ten times the stars, closer passes, distant galaxies, lens glow."""
import sys, os, math
V='/home/claude/gh/relativistic-galaxy/video'; sys.path.insert(0,V); os.chdir(V)
import numpy as np, cv2, gcore
from pathlib import Path
A=gcore.A; KPC=gcore.KPC; DEG=math.pi/180
CACHE=Path('/home/claude/majesty/soft10b.npz')

def build(mult=10):
    src=open(V+'/../latency-method/galaxy_model.py').read()
    k='    cum = np.cumsum([c[3] for c in cl])'; assert src.count(k)==1
    ns={}; exec(src.replace(k,'    global CL; CL = list(cl)\n'+k),ns)
    xyz,lnA,lnT,parts=ns['build_galaxy'](1_000_000); cl=np.array(ns['CL'])
    N=1_000_000; r=np.random.default_rng(7)
    ends=dict(parts); names=[p[0] for p in parts]; st=dict(zip(names,[0]+[p[1] for p in parts][:-1]))
    L0=np.exp(lnA+4*lnT)                                   # luminosity up to a constant
    out=[]
    def add(name,x,y,z,T,L):
        s=slice(st[name],ends[name]); L=L*(L0[s].sum()/L.sum())
        out.append((np.stack([x,y,z],1).astype('f4'),(np.log(L)-4*np.log(T)).astype('f4'),np.log(T).astype('f4')))
    def iso(n):
        z=2*r.random(n)-1; p=2*np.pi*r.random(n); s=np.sqrt(1-z*z); return s*np.cos(p),s*np.sin(p),z
    ln=lambda s,n: np.exp(s*r.normal(size=n))
    cnt=lambda name:(ends[name]-st[name])*mult
    n=cnt('bulge'); s=np.sqrt(r.random(int(n*1.3))); R=.85*s/(1-s); R=R[r.random(len(R))<1/(1+(R/9)**6)][:n]; n=len(R); d=iso(n); g=r.random(n)<.04
    T=np.where(g,3700+400*r.random(n),4380+200*r.normal(size=n)-180*np.exp(-R/.5)); add('bulge',R*d[0],.9*R*d[1],.72*R*d[2],np.clip(T,3400,5400),ln(.35,n)*np.where(g,12,1))
    PITCH=math.tan(9*DEG); n=cnt('old disc'); m=int(n*3.2); q=np.linspace(0,60,60001); pdf=q*np.exp(-np.minimum(q,22)/5-np.maximum(q-22,0)/3.); cdf=np.cumsum(pdf); R=np.interp(r.random(m),cdf/cdf[-1],q); phi=2*np.pi*r.random(len(R))
    arm=1+.28*np.cos(2*(phi-np.log(np.maximum(R,1)/4.5)/PITCH)); inner=np.where(R<2.5,.35+.65*R/2.5,1); ok=r.random(len(R))*1.28<arm*inner; R=R[ok][:n]; phi=phi[ok][:n]; n=len(R)
    z=r.laplace(size=n)*(.22+.025*R)+np.where(R>17,.7*np.minimum(R-17,11)/10*np.sin(phi+.6),0); g=r.random(n)<.03
    T=np.where(g,3600+500*r.random(n),4300+2200*r.random(n)**1.7+350*R/20); add('old disc',R*np.cos(phi),R*np.sin(phi),z,np.clip(T,3300,8000),ln(.4,n)*np.where(g,10,1))
    n=cnt('young population'); c=cl[r.choice(len(cl),n,p=cl[:,3]/cl[:,3].sum())]; s=np.where(r.random(n)<.3,.7,c[:,2]*2.0*r.random(n)**1.3);  u=r.random(n)
    T=np.where(u<.66,9000*(28000/9000)**r.random(n),np.where(u<.92,6500+2500*r.random(n),3450+500*r.random(n))); L=np.minimum((1-r.random(n))**(-1/1.7),400)*np.where(u>=.92,3,1)
    add('young population',c[:,0]+s*r.normal(size=n),c[:,1]+s*r.normal(size=n),.06*r.normal(size=n),T,L)
    n=cnt('stellar halo'); R=2*(1-r.random(3*n))**-2.; R=R[r.random(len(R))<1/(1+(R/35)**4)][:n]; n=len(R); d=iso(n); add('stellar halo',R*d[0],R*d[1],.8*R*d[2],4700+900*r.random(n),ln(.5,n))
    for name in ('nucleus','globular clusters','M32','NGC 205'):   # already dense: kept star for star
        s=slice(st[name],ends[name]); out.append((xyz[s].astype('f4'),np.log(L0[s]).astype('f4')-4*lnT[s].astype('f4'),lnT[s].astype('f4')))
    X=np.concatenate([o[0] for o in out]); a=np.concatenate([o[1] for o in out]); t=np.concatenate([o[2] for o in out])
    np.savez(CACHE,xyz=X,lnA=a,lnT=t); print('stars',len(X))

def stars(silk):
    if silk:
        d=np.load(CACHE); return d['xyz'],d['lnA'],d['lnT']
    g=gcore.galaxy(); return g.xyz_kpc,g.lnA,g.lnT

def project(d,f,ri,up,W,H,scale):
    cz,cx,cy=d@f,d@ri,d@up; q=np.hypot(cx,cy); psi=np.arctan2(q,cz); k=scale*np.where(q>0,psi/np.maximum(q,1e-12),0)
    return W/2+k*cx,H/2-k*cy,psi

def linear(S,eta,axis,th,b_kpc,W,H,fov,doppler=True,aim=None,chunk=1_000_000):
    """The scene's own light, summed star by star, before exposure and tone."""
    xyz,lnA,lnT=S; g=gcore.galaxy(); tab=gcore.table(); ref=g.ln_reference(tab,'Visible'); beta=float(np.tanh(eta)); b=b_kpc*KPC
    t=gcore.t_seen(th,b,beta,True); M=A.disc_basis(*axis)*KPC
    c=A.scene_positions(np.zeros((1,3)),t,b,beta)[0][0]; f,ri,up=A.look_basis(c/np.linalg.norm(c) if aim is None else aim,-A.YHAT)
    scale=W/2/(.5*np.radians(fov)); img=np.zeros((H,W,3))
    for i in range(0,len(xyz),chunk):
        r_e,_=A.scene_positions(xyz[i:i+chunk].astype(float)@M,t,b,beta); d=np.linalg.norm(r_e,axis=1)
        px,py,psi=project(r_e/d[:,None],f,ri,up,W,H,scale); ok=(px>-2)&(px<W+1)&(py>-2)&(py<H+1)
        D=A.doppler(r_e[ok],beta) if doppler else 1.
        lnF=lnA[i:i+chunk][ok][:,None]-np.log(d[ok]**2+A.SOFT_LY**2)[:,None]+tab(lnT[i:i+chunk][ok]+np.log(D))-ref+2*np.log(scale)
        img+=A.splat(px[ok],py[ok],np.exp(lnF),W,H)
    return img,(f,ri,up,scale)

def expose(img,p=99.5):
    m=img.max(2); return .9/np.percentile(m[m>1e-12*m.max()],p)

_sky=None
def background(view,W,H,fwhm=1.2):
    """Distant galaxies, at rest with us: counts fall as size^-3, about 12 000 larger than 1 arcmin over the whole sky."""
    global _sky; f,ri,up,scale=view
    if _sky is None:
        r=np.random.default_rng(11); n=int(12000/.3**3); size=.3*(1-r.random(n))**(-1/3); size=np.minimum(size,14)      # arcmin
        z=2*r.random(n)-1; p=2*np.pi*r.random(n); s=np.sqrt(1-z*z)
        _sky=np.stack([s*np.cos(p),s*np.sin(p),z],1),size,r.uniform(.25,1,n),r.uniform(0,np.pi,n),r.uniform(3800,8500,n)
    d,size,q,pa,T=_sky; px,py,psi=project(d,f,ri,up,W,H,scale); ok=(px>8)&(px<W-9)&(py>8)&(py<H-9)&(psi<1.6)
    img=np.zeros((H,W,3)); tab=gcore.table(); pxr=scale*np.radians(size/60)/2
    col=np.exp(tab(np.log(T[ok]))); col/=col.max(1,keepdims=True)
    flux=pxr[ok]**2*q[ok]*.55; big=pxr[ok]>1.6; X,Y=px[ok],py[ok]
    img+=A.splat(X[~big],Y[~big],(flux[~big,None]*col[~big]),W,H)
    for j in np.where(big)[0]:
        R=pxr[ok][j]; m=int(3*R)+2; x0,y0=int(X[j]),int(Y[j]); xs=np.arange(max(0,x0-m),min(W,x0+m+1)); ys=np.arange(max(0,y0-m),min(H,y0+m+1))
        gx,gy=np.meshgrid(xs-X[j],ys-Y[j]); a=pa[ok][j]; u=gx*np.cos(a)+gy*np.sin(a); v=(-gx*np.sin(a)+gy*np.cos(a))/q[ok][j]
        e=np.exp(-1.68*np.hypot(u,v)/(R/1.6)); img[ys[0]:ys[-1]+1,xs[0]:xs[-1]+1]+=(e/e.sum()*flux[j])[...,None]*col[j]
    return img

def glow(img,s,k=.10):
    """A lens's faint wide skirt: a few per cent of the light spread over three widths; the total is kept."""
    out=(1-k)*img; I=img.astype('f4')
    for w,sig in ((.5,3*s),(.3,12*s),(.2,45*s)):
        z=max(1,int(sig/4)); h,W=I.shape[:2]
        sm=cv2.resize(I,(W//z,h//z),interpolation=cv2.INTER_AREA) if z>1 else I
        out=out+k*w*cv2.resize(cv2.GaussianBlur(sm,(0,0),sig/z),(W,h),interpolation=cv2.INTER_LINEAR)
    return out

def picture(S,eta,axis,th,b,W=1920,H=1080,fov=50,sky=0,halo=0,ss=1,gain=1,p=99.5):
    w,h=W*ss,H*ss; img,view=linear(S,eta,axis,th,b,w,h,fov)
    img=cv2.GaussianBlur(img,(0,0),.7*ss); e=expose(img,p)*gain; img*=e
    if sky: img+=sky*cv2.GaussianBlur(background(view,w,h),(0,0),.7*ss)
    if halo: img=glow(img,ss*W/1920,halo)
    if ss>1: img=cv2.resize(img,(W,H),interpolation=cv2.INTER_AREA)
    return (A.tone_map(img,25.,False)*255).astype('u1'),math.log10(e)
