from maj import *
import glob
from PIL import Image, ImageDraw, ImageFont
fp=lambda b:[p for p in glob.glob('/usr/share/fonts/**/DejaVuSans%s.ttf'%('-Bold' if b else ''),recursive=True)][0]
F=lambda s,b=0: ImageFont.truetype(fp(b),s)
xyz,lnA,lnT=stars(1); eta=3.; beta=np.tanh(eta); gam=np.cosh(eta); b=12*KPC; th=25.
t=gcore.t_seen(th,b,beta,True); M=A.disc_basis(45.,0.); tab=gcore.table(); ref=gcore.galaxy().ln_reference(tab,'Visible')
r_e,p=A.scene_positions(xyz.astype(float)@M*KPC,t,b,beta); d=np.linalg.norm(r_e,axis=1); D=A.doppler(r_e,beta)
obs=np.array([-gam*beta*t,0,-b])/KPC                               # us, in the galaxy's frame (its own axes along ours)
v=xyz.astype(float)@M-obs; dr=np.linalg.norm(v,axis=1)
c=A.scene_positions(np.zeros((1,3)),t,b,beta)[0][0]
print('us in galaxy frame kpc',obs.round(1),'dist to centre %.1f'%np.linalg.norm(obs),'| centre seen at %.1f kpc; truly now at x=%.1f kpc'%(np.linalg.norm(c)/KPC,beta*t/KPC))
W,H=1500,750                                                        # Hammer all-sky maps, the direction the galaxy comes from (-x) at the centre
def ham(u):
    f,l,z=-u[:,0],u[:,2],-u[:,1]                                    # forward, right, up  (matches the camera's left/right below)
    lon=np.arctan2(l,f); lat=np.arcsin(np.clip(z,-1,1)); q=np.sqrt(1+np.cos(lat)*np.cos(lon/2))
    return W/2+W/2*np.cos(lat)*np.sin(lon/2)/q*.998, H/2-H/2*np.sin(lat)/q*.998
def sky(u,dist,T,sm=1.0):
    X,Y=ham(u); w=np.exp(lnA[:,None]-np.log(dist**2+A.SOFT_LY**2)[:,None]+tab(T)-ref); im=cv2.GaussianBlur(A.splat(X,Y,w,W,H),(0,0),sm)
    m=im.max(2); im*=.9/np.percentile(m[m>1e-9*m.max()],98.5); im=glow(im,.8,.1); return A.tone_map(im,25.,False)
u_g,u_o=v/dr[:,None],r_e/d[:,None]
a=sky(u_g,dr*KPC,lnT); o=sky(u_o,d,lnT+np.log(D))
yy,xx=np.mgrid[0:H,0:W]; ins=((xx-W/2)/(W/2))**2+((yy-H/2)/(H/2))**2<=1
# outline of the disc's outer edge, R = 28 kpc, as each sees it
ph=np.linspace(0,2*np.pi,4001); ring=np.c_[28*np.cos(ph),28*np.sin(ph),0*ph]@M; e=ring-obs; eg=e/np.linalg.norm(e,axis=1)[:,None]
re,_=A.scene_positions(ring*KPC,t,b,beta); de=np.linalg.norm(re,axis=1); eo=re/de[:,None]
print('disc edge seen at distances kpc: %.0f to %.0f'%(de.min()/KPC,de.max()/KPC))
bg=(13,15,21); C=Image.new('RGB',(1620,1890),bg); dr_=ImageDraw.Draw(C)
def put(im,u,y,title,sub):
    I=np.where(ins[...,None],im,np.array(bg)/255.); C.paste(Image.fromarray((I*255).astype('u1')),(60,y+90)); dr_.ellipse((60,y+90,60+W,y+90+H),outline=(90,96,110),width=2)
    X,Y=ham(u)
    for i in range(0,4000,1):
        if abs(X[i+1]-X[i])<60 and (i//40)%2==0: dr_.line((60+X[i],y+90+Y[i],60+X[i+1],y+90+Y[i+1]),fill=(255,214,90),width=3)
    dr_.text((60,y+8),title,font=F(34,1),fill=(238,241,247)); dr_.text((60,y+52),sub,font=F(23),fill=(170,178,192))
    return X+60,Y+y+90
put(a,eg,20,'The whole sky for someone at rest in the galaxy','same place, same instant · the disc is behind them; about 80% of their sky is clear of it')
XY=put(o,eo,950,'The whole sky for us, with the galaxy moving at 99.5% of light','the very same light · that 80% now fills about 1% of our sky')
dr_.text((60,1846),'Dashed: the outer edge of the disc. Centre of each map: the direction the galaxy comes from; edges: directly behind.',font=F(22),fill=(255,214,90))
C.save('/mnt/user-data/outputs/dark_patch_explained.png'); C.resize((810,945)).save('/tmp/tp/sky.png')
def ang(u): return np.degrees(np.arccos(np.clip(-u[:,0],-1,1)))
print('edge angle from forward: galaxy frame %.0f-%.0f, ours %.1f-%.1f'%(ang(eg).min(),ang(eg).max(),ang(eo).min(),ang(eo).max()))
print('forward hemisphere shrinks to radius %.1f deg'%np.degrees(2*np.arctan(np.exp(-eta))), 'D straight ahead %.1f'%np.exp(eta))
k=ang(u_o)<4; print('stars in the middle: D %.1f, their T seen %.0f K, rest R %.0f kpc'%(np.median(D[k]),np.median(np.exp(lnT[k])*D[k]),np.median(np.linalg.norm(xyz[k],axis=1))))
