from soft import *
import subprocess, time
from scipy.interpolate import PchipInterpolator
cv2.setNumThreads(2); W,H,FOV,B,FPS=1920,1080,80.,12.,30
TL=ctypes.CDLL('/home/claude/majesty/tone.so')
s_=lambda th: np.log(np.tan(np.radians(th)/2))
KN=[(0,.2),(1.2,.3),(4.5,3),(7.5,9),(10.5,16),(14.5,25),(17.5,37),(20,58),(23,98),(25.5,148),(28.5,179.7)]
TH=PchipInterpolator([k[0] for k in KN],s_(np.array([k[1] for k in KN],float))); DUR=29.0
theta=lambda t: float(np.degrees(2*np.arctan(np.exp(TH(min(t,KN[-1][0]))))))
SH=PchipInterpolator([0,8,16,25,38,60,90,130,180],[0,0,3,8,12,11,7,0,0])      # degrees the camera leans toward the opening
def aim(th): a=np.radians(th-float(SH(th))); return np.array([-np.cos(a),0,np.sin(a)])
F=Fast(3.,(45.,0.),stars(1))
def raw(th): return cv2.GaussianBlur(F.linear(th,B,W,H,FOV,aim(th)).astype('f4'),(0,0),.7)
g=np.array([.2,.4,1,2,3,6,9,12,14,16,20,25,31,38,47,60,80,105,135,155,165,174,178,179.3,179.7]); LE=PchipInterpolator(s_(g),[np.log10(expose(raw(t).astype(float))) for t in g])
def frame(t):
    th=theta(t); im=glow(raw(th)*np.float32(10**float(LE(s_(th)))),1,.18).astype('f4'); im*=np.float32(min(1,t/1.0)*min(1,max(0,(DUR-t)/.8)))
    im=np.ascontiguousarray(im); o=np.zeros((H,W,3),'u1'); TL.tone(ctypes.c_long(W*H),im.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),ctypes.c_float(25.),o.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))); return o
if __name__=='__main__':
    if sys.argv[1]=='stills':
        c=np.zeros((4*270,4*480,3),'u1'); t0=time.time()
        for k,t in enumerate([1,4.5,7,9,10.5,12.5,14.5,16,17.5,19,20.5,22,23.5,25,26.5,28]): c[(k//4)*270:(k//4)*270+270,(k%4)*480:(k%4)*480+480]=cv2.resize(frame(t),(480,270),interpolation=cv2.INTER_AREA)
        print('s/frame',(time.time()-t0)/16); cv2.imwrite('/tmp/tp/film.png',c[...,::-1])
    else:
        p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','medium','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',sys.argv[1]],stdin=subprocess.PIPE)
        for i in range(int(DUR*FPS)):
            p.stdin.write(frame(i/FPS).tobytes())
            if i%60==0: print(i,flush=True)
        p.stdin.close(); p.wait(); print('done')
