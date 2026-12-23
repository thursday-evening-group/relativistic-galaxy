"""Vertical short with the captain's voice. 1080 x 1920."""
import sys; sys.path.insert(0,'/home/claude/majesty'); ARG=sys.argv[1]
from film_core import *
from tour_time3 import *
from PIL import Image, ImageDraw, ImageFont
I='/usr/share/fonts/opentype/inter/'; fnt=lambda n,s: ImageFont.truetype(I+n+'.otf',s)
W,H,FOV=1080,1920,36.; theta=lambda t: float(np.degrees(2*np.arctan(np.exp(TH(min(t,KN[-1][0]))))))
SH=PchipInterpolator([0,8,16,26,39,60,100,135,180],[0,0,2,7,11,10,5,0,0])
def aim(th): a=np.radians(th-float(SH(th))); return np.array([-np.cos(a),0,np.sin(a)])
def raw(th): return cv2.GaussianBlur(F.linear(th,B,W,H,FOV,aim(th),True).astype('f4'),(0,0),.9)
WHITE,GOLD,SOFT,DIM=(245,246,250),(255,206,120),(196,202,214),(150,156,168)
Bd,Md,Rg='InterDisplay-Bold','InterDisplay-Medium','Inter-Regular'
def finish(lay,sil,k=1.1,cap=.75): a=np.asarray(lay).astype('f4'); return a[...,:3],a[...,3]/255,np.clip(cv2.GaussianBlur(np.asarray(sil).astype('f4')/255,(0,0),14)*k,0,cap)
def card(lines,y):
    im=Image.new('L',(W,H)); lay=Image.new('RGBA',(W,H)); d=ImageDraw.Draw(lay); m=ImageDraw.Draw(im)
    for txt,f,s,c in lines:
        if txt: x=fnt(f,s); w=d.textlength(txt,font=x); assert w<980,(txt,w); d.text(((W-w)/2,y),txt,font=x,fill=c); m.text(((W-w)/2,y),txt,font=x,fill=255,stroke_width=10)
        y+=int(s*1.32)
    return finish(lay,im)
def panel(draw,box):
    """a printed card, drawn at twice the size"""
    x0,y0,x1,y1=box; q=Image.new('RGBA',((x1-x0)*2,(y1-y0)*2)); draw(ImageDraw.Draw(q),q.width,q.height); q=q.resize((x1-x0,y1-y0),Image.LANCZOS)
    lay=Image.new('RGBA',(W,H)); lay.paste(q,(x0,y0)); im=Image.new('L',(W,H)); return finish(lay,im)
PAPER,INK,RED,BLUE=(243,240,230,255),(28,34,48,255),(196,52,40,255),(38,88,170,255)
def tx(d,x,y,s,f,z,c,anchor='la'): d.text((x,y),s,font=fnt(f,z),fill=c,anchor=anchor)
def head(d,w,h,title,col=BLUE):
    d.rounded_rectangle((0,0,w-1,h-1),40,fill=PAPER); d.rounded_rectangle((0,0,w-1,150),40,fill=col); d.rectangle((0,90,w-1,150),fill=col); tx(d,60,75,title,Bd,58,PAPER,'lm')
def boarding(d,w,h):
    head(d,w,h,'BOARDING PASS'); tx(d,w-60,75,'FLIGHT 995',Bd,58,PAPER,'rm')
    for x,a,b in ((60,'FROM','HERE'),(700,'VIA','ANDROMEDA'),(1440,'TO','HERE')): tx(d,x,205,a,Md,42,(110,114,124,255)); tx(d,x,255,b,Bd,96,INK)
    for x,a,b in ((60,'CRUISING SPEED','0.995 c'),(1000,'WHICH IS','99.5% of light speed')): tx(d,x,440,a,Md,42,(110,114,124,255)); tx(d,x,490,b,Bd,84,INK)
    for x in range(20,w-20,40): d.line((x,405,x+20,405),fill=(170,168,160,255),width=5)
def safety(d,w,h):
    head(d,w,h,'FOR YOUR CONVENIENCE',RED); cx=430
    P=[(cx-190,290),(cx+190,290),(cx+215,820),(cx-215,820)]; d.polygon(P,fill=(255,255,255,255)); d.line(P+[P[0]],fill=INK,width=9,joint='curve')
    z=[(cx-190+38*i,290-(22 if i%2 else 0)) for i in range(11)]; d.line(z,fill=INK,width=9); d.line((cx-196,390,cx+196,390),fill=(170,168,160,255),width=6)
    tx(d,cx,480,'RELATIVISTIC',Bd,46,RED,'mm'); tx(d,cx,540,'motion sickness',Md,42,INK,'mm'); tx(d,cx,592,'bag',Md,42,INK,'mm')
    d.ellipse((cx-70,640,cx+70,780),outline=BLUE,width=8); d.ellipse((cx-34,682,cx-18,698),fill=BLUE); d.ellipse((cx+18,682,cx+34,698),fill=BLUE); d.arc((cx-32,722,cx+32,776),200,340,fill=BLUE,width=8)
    tx(d,cx,865,'as you see it',Rg,40,(110,114,124,255),'mm')
    d.line((760,540,960,540),fill=INK,width=12); d.polygon([(960,508),(1020,540),(960,572)],fill=INK)
    c2=1330; w2=21; d.rectangle((c2-w2,290,c2+w2,820),fill=(255,255,255,255),outline=INK,width=8)      # 1/10 as wide: gamma = 10
    tx(d,c2,865,'as measured from Andromeda',Rg,40,(110,114,124,255),'mm')
import math
def lost(d,w,h):
    head(d,w,h,'LOST & FOUND',(52,120,92,255)); G=(110,114,124,255)
    for k,(a,b) in enumerate((('1 umbrella','unused'),('1 wristwatch','running slow'),('1 yardstick','approximately'),('3 sickness bags','please do not open'))):
        y=250+k*175; tx(d,60,y,a,Bd,76,INK,'lm'); tx(d,w-60,y,b,Md,56,G,'rm')
        if k<3: d.line((60,y+88,w-60,y+88),fill=(205,202,192,255),width=4)
def crew(): return card([('YOUR CAPTAIN',Md,36,GOLD),('Max Vee',Bd,92,WHITE)],330)
Y=1330
S=lambda *l: card([(x,Md,54,WHITE) for x in l],Y)
C=[(-1,A(8.4),card([('SIMULATED',Md,40,GOLD),('Relativistic',Bd,104,WHITE),('Galaxy Tours, Inc.',Bd,104,WHITE)],330)),
 (A(8.8),A(15.3),crew()),(A(11.7),A(15.3),card([('FIRST OFFICER',Md,36,GOLD),('Abby Ration',Bd,92,WHITE)],540)),
 (A(15.9),A(24.8),panel(boarding,(60,330,1020,645))),(A(25.4),A(34.7),panel(safety,(60,290,1020,770))),
 # what the captain says, as he says it
 (A(2.2),A(4.4),S('Good evening, everybody.')),(A(4.5),A(8.5),S('Welcome to Simulated','Relativistic Galaxy Tours.')),(A(8.7),A(11.6),S('This is your captain,','Max Vee,')),(A(11.7),A(15.2),S('along with our First Officer,','Abby Ration.')),
 (A(15.7),A(19.9),S('Today we will be taking you','past Andromeda Galaxy')),(A(20.0),A(24.5),S('at a cruising speed of .995 c.')),(A(25.4),A(29.9),S('For your convenience, relativistic','motion sickness bags')),(A(30.0),A(34.4),S('are placed in the seat backs','in front of you.')),
 (A(35.2),A(39.2),S('And now, Andromeda','is coming into view.')),(A(39.6),A(43.4),S('It is blue in color.','That is absolutely normal.')),(A(45.8),A(48.0),S('And now, please remain calm.')),(A(48.1),A(51.2),card([('What you are seeing',Md,54,WHITE),('is not a black hole.',Bd,66,GOLD)],Y)),
 (A(51.4),A(53.9),S('It is most of the sky,')),(A(54.0),A(59.0),S('squeezed into a small window','by our high speed.')),(A(60.5),A(63.4),S('And now you see a spiral arm.')),(A(63.6),A(67.0),S('Please do not reach','for the stars.')),
 (A(68.5),A(70.7),S('And there it goes, folks.')),(A(70.8),A(74.3),S('Our galaxy is receding','into the distance.')),(A(74.4),A(77.3),S('Red is also normal.')),(A(78.1),A(84.1),S('Thank you for choosing Simulated','Relativistic Galaxy Tours.')),(A(84.4),A(87.45),S('Please make sure you have all','your personal items')),(A(87.5),A(89.7),S('as you exit the starship.')),(A(89.8),A(92.0),S('Good evening, everybody.')),(A(84.4),A(89.8),panel(lost,(60,330,1020,775))),
 (A(89.9),99,card([('SIMULATED',Md,36,GOLD),('Relativistic Galaxy Tours, Inc.',Bd,62,WHITE),('',Rg,40,WHITE),('A real computation: 9 million stars,',Rg,42,SOFT),('Einstein’s special relativity.',Rg,42,SOFT),('',Rg,40,WHITE),('Brought to you by the',Rg,38,DIM),('Thursday Evening Group',Bd,60,GOLD)],560))]
TAG=card([('SIMULATION  ·  exposure adjusted to keep the galaxy visible',Rg,27,DIM)],150)
def put(o,c,a):
    rgb,al,sh=c; ys=np.where(np.maximum(sh,al).max(1)>.004)[0]; s=slice(ys[0],ys[-1]+1); x=o[s].astype('f4'); x*=1-(sh[s]*a)[...,None]; k=(al[s]*a)[...,None]; o[s]=(x*(1-k)+rgb[s]*k+.5).astype('u1')
g=np.array([.4,.7,1.2,2,3,6,9,12,14,16,20,26,31,39,47,60,80,100,135,155,165,174,178,179.4]); LE=PchipInterpolator(s_(g),[np.log10(expose(raw(t).astype(float))) for t in g])
rmp=lambda t,a,d=.35: min(1,max(0,(t-a)/d))
def frame(t):
    if t>A(84.4): o=np.zeros((H,W,3),'u1')               # the galaxy has faded out
    else: th=theta(t); im=glow(raw(th)*np.float32(10**float(LE(s_(th)))),1,.18).astype('f4'); im*=np.float32(1-rmp(t,A(83.3),1.0)); o=tone(im)
    for a,b,c in C:
        q=rmp(t,a)*(1-rmp(t,b-.35))*(1-rmp(t,DUR-.6,.6))
        if q>0: put(o,c,q)
    q=rmp(t,A(8.6))*(1-rmp(t,A(84)))
    if q>0: put(o,TAG,q)
    return o
if ARG=='stills':
    ts=[10.5,13,72,76,79,82.5,85,88,92]; c=np.zeros((640,9*360,3),'u1')
    for k,t in enumerate(ts): f=frame(t); cv2.imwrite(f'/tmp/tp/w_{k}.png',f[...,::-1]); c[:,k*360:(k+1)*360]=cv2.resize(f,(360,640),interpolation=cv2.INTER_AREA)
    cv2.imwrite('/tmp/tp/w.png',cv2.resize(c,(2430,480),interpolation=cv2.INTER_AREA)[...,::-1])
else:
    a,b=int(sys.argv[2]),int(sys.argv[3]); write(ARG,lambda t: frame(t+a/FPS),W,H,(b-a)/FPS+1e-6)
