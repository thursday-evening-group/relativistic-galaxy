import numpy as np,subprocess,glob,scipy.io.wavfile as wf
sr=48000; g=lambda n: np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',glob.glob(f'/mnt/user-data/uploads/**/{n}.aifc',recursive=True)[0],'-ac','1','-ar',str(sr),'-f','f32le','-'],capture_output=True).stdout,np.float32).astype(float)
a,m,e=g('short01'),g('MaxV'),g('Exit')
def lev(x): n=960; q=np.sqrt((x[:len(x)//n*n].reshape(-1,n)**2).mean(1)); return np.sqrt((q[q>.02]**2).mean())
c=lambda x,p,q: x[int(p*sr):int(q*sr)].copy()
def fade(x,f=.04): k=int(f*sr); x[:k]*=np.linspace(0,1,k); x[-k:]*=np.linspace(1,0,k); return x
near=np.concatenate([c(a,2.2,8.3),c(a,15.7,24)]); late=c(a,68,77)
M,E=c(m,.60,6.55),c(e,.58,13.55); gm,ge=lev(near)/lev(M),lev(late)/lev(E); print('gain dB: MaxV %.1f, Exit %.1f'%(20*np.log10(gm),20*np.log10(ge)))
o=np.zeros(int(91.4*sr))
for x,at in ((c(a,0,8.45),0),(M*gm,8.75),(c(a,15.35,77.4),15.35),(E*ge,78.18)): x=fade(x); k=int(at*sr); o[k:k+len(x)]+=x
wf.write('dry3.wav',sr,(np.clip(o,-1,1)*32767).astype('i2'))
