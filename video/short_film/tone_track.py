import numpy as np, scipy.signal as ss, scipy.io.wavfile as wf
from scipy.interpolate import PchipInterpolator
sr=48000; DUR=31.; t=np.arange(int(sr*DUR))/sr
KN=[(0,1.1),(3.2,3.2),(5.6,9),(8,15.5),(13.5,26),(17,39),(19.6,60),(22.6,100),(25,150),(27.6,179.3)]
s=PchipInterpolator([k[0] for k in KN],np.log(np.tan(np.radians([k[1] for k in KN])/2)))(np.minimum(t,27.6)); th=2*np.arctan(np.exp(s))
D=1/(np.cosh(3)*(1-np.tanh(3)*np.cos(th))); print('D',D[0].round(1),D[-1].round(3))
f=120*D**.28; r=np.random.default_rng(3); L=np.zeros_like(t); R=np.zeros_like(t)     # pitch follows D, compressed to about 3.5 octaves
ph=2*np.pi*np.cumsum(f)/sr
for m,a in ((1,1),(1.5,.45),(2,.5),(3,.28),(4,.16),(5,.08)):
    for ch,det in ((L,-1),(R,1)):
        for q in (.0017,.0006): ch+=a*np.sin(ph*m*(1+det*q)+r.uniform(0,6.28))/2
rev=np.exp(-np.arange(int(3.2*sr))/sr*2.2)
out=[]
for ch in (L,R): out.append(.55*ch+ss.fftconvolve(ch,r.normal(size=len(rev))*rev)[:len(t)]*.012)
x=np.stack(out,1); prox=np.exp(-.5*((t-16)/7.)**2); env=(.35+.65*prox)*np.clip(t/1.5,0,1)*np.clip((DUR-t)/3.,0,1); x*=env[:,None]; x*=.32/np.abs(x).max()
print('pitch Hz',f[0].round(),f[int(13*sr)].round(),f[-1].round()); wf.write('tone.wav',sr,(x*32767).astype('i2'))
