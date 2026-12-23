"""Vertical short: 'Simulated Relativistic Galaxy Tours, Inc.'  1080 x 1920, the close pass with the camera rolled a quarter turn."""
import sys; ARG=sys.argv[1]; sys.path.insert(0,"/home/claude/majesty")
import film_core as K
from film_core import *
from PIL import Image, ImageDraw, ImageFont
I='/usr/share/fonts/opentype/inter/'; fnt=lambda n,s: ImageFont.truetype(I+n+'.otf',s)
W,H,FOV=1080,1920,36.; DUR=31.0
KN=[(0,1.1),(3.2,3.2),(5.6,9),(8,15.5),(13.5,26),(17,39),(19.6,60),(22.6,100),(25,150),(27.6,179.3)]
TH=PchipInterpolator([k[0] for k in KN],s_(np.array([k[1] for k in KN],float))); theta=lambda t: float(np.degrees(2*np.arctan(np.exp(TH(min(t,KN[-1][0]))))))
SH=PchipInterpolator([0,8,16,26,39,60,100,135,180],[0,0,2,7,11,10,5,0,0])
def aim(th): a=np.radians(th-float(SH(th))); return np.array([-np.cos(a),0,np.sin(a)])
def raw(th): return cv2.GaussianBlur(F.linear(th,B,W,H,FOV,aim(th),True).astype('f4'),(0,0),.9)
WHITE,GOLD,SOFT=(245,246,250),(255,206,120),(196,202,214)
def card(lines,y):
    """lines: (text, font, size, colour); one transparent layer, soft dark shadow behind"""
    im=Image.new('L',(W,H)); lay=Image.new('RGBA',(W,H)); d=ImageDraw.Draw(lay); m=ImageDraw.Draw(im)
    for txt,f,s,c in lines:
        if txt: x=fnt(f,s); w=d.textlength(txt,font=x); assert w<960,(txt,w); d.text(((W-w)/2,y),txt,font=x,fill=c); m.text(((W-w)/2,y),txt,font=x,fill=255,stroke_width=10)
        y+=int(s*1.32)
    a=np.asarray(lay).astype('f4'); sh=np.clip(cv2.GaussianBlur(np.asarray(im).astype('f4')/255,(0,0),14)*1.1,0,.75); return a[...,:3],a[...,3]/255,sh
Bd,Md,Rg='InterDisplay-Bold','InterDisplay-Medium','Inter-Regular'; Y=1290
CAP=[(-1,3.3,card([('SIMULATED',Md,40,GOLD),('Relativistic',Bd,104,WHITE),('Galaxy Tours, Inc.',Bd,104,WHITE),('',Rg,14,WHITE),('Now cruising at 99.5% of the speed of light',Rg,40,SOFT)],300)),
 (4.0,6.6,card([('Your galaxy is now approaching.',Md,56,WHITE),('It looks blue. This is normal.',Rg,46,SOFT)],Y)),
 (7.6,10.4,card([('Please remain calm.',Md,60,WHITE),('This is not a black hole.',Bd,68,GOLD)],Y+60)),
 (11.0,15.6,card([('It is most of the sky, squeezed',Md,54,WHITE),('into a small window by our speed.',Md,54,WHITE)],Y+110)),
 (19.4,22.6,card([('Directly overhead: a spiral arm.',Md,56,WHITE),('Thousands of light-years wide.',Rg,46,SOFT)],Y+60)),
 (23.4,26.4,card([('Your galaxy is now departing.',Md,56,WHITE),('Red is also normal.',Rg,46,SOFT)],Y+60)),
 (27.4,99,card([('Thank you for touring with us.',Bd,60,WHITE),('',Rg,24,WHITE),('Simulated star by star, 9 million of them,',Rg,40,SOFT),('using Einstein’s special relativity.',Rg,40,SOFT),('',Rg,24,WHITE),('Peter Cramer',Md,46,GOLD)],1060))]
TAG=card([('SIMULATION  ·  exposure adjusted to keep the galaxy visible',Rg,27,(150,156,168))],150)
def put(o,c,a):
    rgb,al,sh=c; ys=np.where(sh.max(1)>.004)[0]; s=slice(ys[0],ys[-1]+1); x=o[s].astype('f4'); x*=1-(sh[s]*a)[...,None]; k=(al[s]*a)[...,None]; o[s]=(x*(1-k)+rgb[s]*k+.5).astype('u1')
g=np.array([1,2,3,6,9,12,14,16,20,26,31,39,47,60,80,100,135,155,165,174,178,179.3]); LE=PchipInterpolator(s_(g),[np.log10(expose(raw(t).astype(float))) for t in g])
def frame(t):
    th=theta(t); im=glow(raw(th)*np.float32(10**float(LE(s_(th)))),1,.18).astype('f4'); im*=np.float32(min(1,max(0,(29.0-t)/1.0)))
    o=tone(im)
    for a,b,c in CAP:
        q=min(1,max(0,(t-a)/.5))*min(1,max(0,(b-t)/.5))*min(1,(DUR-t)/.5)
        if q>0: put(o,c,q)
    q=min(1,max(0,(t-3.4)/.5))*min(1,max(0,(27-t)/.5))
    if q>0: put(o,TAG,q)
    return o
if ARG=='stills':
    ts=[0,2,5,7,9,12,14.5,17,18.5,21,23,24.5,26,29.5]; c=np.zeros((2*640,7*360,3),'u1')
    for k,t in enumerate(ts): f=frame(t); cv2.imwrite(f'/tmp/tp/tour_{k}.png',f[...,::-1]); c[(k//7)*640:(k//7)*640+640,(k%7)*360:(k%7)*360+360]=cv2.resize(f,(360,640),interpolation=cv2.INTER_AREA)
    cv2.imwrite('/tmp/tp/tour.png',c[...,::-1])
else: write(ARG,frame,W,H,DUR)
