import numpy as np, scipy.io.wavfile as wf
sr,m=wf.read('cabin.wav'); m=m/32768.; n=int(69/30*sr); t=np.arange(n)/sr; r=np.random.default_rng(8); out=[]
for g in (-1,1):
    y=sum(a*np.sin(2*np.pi*f*(1+g*.0013)*t+r.uniform(0,6)) for f,a in ((55,1),(82.5,.7),(110,.8),(165,.5),(220,.35),(330,.2),(440,.1))); y=y/np.abs(y).max()*.30*(t/t[-1])**1.3*np.clip((t[-1]-t)/.05,0,1); out.append(y)
wf.write('cabin_flash.wav',sr,(np.vstack([np.stack(out,1),m])*32767).astype('i2'))
