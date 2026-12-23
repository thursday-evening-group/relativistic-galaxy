from soft import *
import subprocess, time
from scipy.interpolate import PchipInterpolator
cv2.setNumThreads(2); W,H,FOV,B,FPS=1920,1080,80.,12.,30
TL=ctypes.CDLL('/home/claude/majesty/tone.so')
s_=lambda th: np.log(np.tan(np.radians(th)/2))
F=Fast(3.,(45.,0.),stars(1))
def tone(im):
    im=np.ascontiguousarray(im); h,w=im.shape[:2]; o=np.zeros((h,w,3),'u1'); TL.tone(ctypes.c_long(w*h),im.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),ctypes.c_float(25.),o.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))); return o
def write(path,frame,W,H,DUR):
    p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','medium','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',path],stdin=subprocess.PIPE)
    for i in range(int(DUR*FPS)):
        p.stdin.write(frame(i/FPS).tobytes())
        if i%60==0: print(i,flush=True)
    p.stdin.close(); p.wait(); print('done')
