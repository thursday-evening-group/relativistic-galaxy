"""The captain's take: trimmed, lightly cleaned, put through a cabin loudspeaker; chimes, cabin hum and the Doppler tone added."""
import sys,subprocess, numpy as np, scipy.signal as ss, scipy.io.wavfile as wf
sys.path.insert(0,'/home/claude/majesty'); from tour_time3 import *
sr=48000; RAW=sys.argv[1]; N=int(sr*DUR); t=np.arange(N)/sr; r=np.random.default_rng(4)
def ff(af,x=None):
    a=['ffmpeg','-v','error']+(['-i',RAW] if x is None else ['-f','f32le','-ar',str(sr),'-ac','1','-i','-'])+['-af',af,'-f','f32le','-ac','1','-ar',str(sr),'-']
    return np.frombuffer(subprocess.run(a,input=None if x is None else x.astype('f4').tobytes(),capture_output=True,check=True).stdout,np.float32).astype(float)
v=ff('highpass=f=75,highpass=f=75,equalizer=f=60:t=q:w=8:g=-18,deesser=i=0.4:m=0.5:f=0.5:s=o'); v=v[int(IN*sr):int(OUT*sr)]
v[:int(.05*sr)]*=np.linspace(0,1,int(.05*sr)); v[-int(.1*sr):]*=np.linspace(1,0,int(.1*sr))
pa=ss.sosfilt(ss.butter(3,[330,3900],'bandpass',fs=sr,output='sos'),v); pa/=np.abs(pa).max(); pa=np.tanh(2.4*pa)/np.tanh(2.4)
pa=ff('acompressor=threshold=-20dB:ratio=3:attack=8:release=180:knee=6,equalizer=f=1500:t=q:w=1:g=3',pa)
dry=v/np.abs(v).max(); m=.8*pa/np.std(pa)+.3*dry/np.std(dry)
ir=r.normal(size=int(.35*sr))*np.exp(-np.arange(int(.35*sr))/sr*16); ir/=np.sqrt((ir**2).sum()); m=m+.16*ss.fftconvolve(m,ir)[:len(m)]; m*=.10/np.std(m[np.abs(m)>.3*np.std(m)])
voice=np.zeros(N); a=int((IN+OFF)*sr); voice[a:a+len(m)]=m[:N-a]
def ding(f,at,g=.13):
    y=np.zeros(N); k=int(at*sr); n=min(N-k,int(2.2*sr)); q=np.arange(n)/sr; e=np.exp(-q*2.6)*np.minimum(q/.006,1); y[k:k+n]=g*e*(np.sin(2*np.pi*f*q)+.25*np.sin(4*np.pi*f*q)*np.exp(-q*4)); return y
bell=sum(ding(f,x) for f,x in DINGS)
hum=np.cumsum(r.normal(size=N)); hum=ss.sosfilt(ss.butter(2,[70,420],'bandpass',fs=sr,output='sos'),hum); hum*=.0045/np.std(hum)
s=TH(np.minimum(t,KN[-1][0])); th=2*np.arctan(np.exp(s)); D=1/(np.cosh(3)*(1-np.tanh(3)*np.cos(th))); ph=2*np.pi*np.cumsum(120*D**.28)/sr
prox=np.clip((t-CAL+4)/4,0,1)*np.clip((T_END-t)/6,0,1); lvl=np.abs(voice); duck=ss.sosfiltfilt(ss.butter(1,1.2,fs=sr,output='sos'),(lvl>.02).astype(float)); duck=1-.55*np.clip(duck*2,0,1)
out=[]
for sgn in (-1,1):
    ch=sum(a*np.sin(ph*k*(1+sgn*q)+r.uniform(0,6.28)) for k,a in ((1,1),(1.5,.45),(2,.5),(3,.28),(4,.16)) for q in (.0017,.0006)); ch*=.030/np.std(ch); out.append(voice+bell+hum+ch*prox*duck)
x=np.stack(out,1)*(np.clip(t/.3,0,1)*np.clip((DUR-t)/1.2,0,1))[:,None]
wf.write('cabin_pre.wav',sr,(np.clip(x,-1,1)*32767).astype('i2'))
subprocess.run('ffmpeg -v error -y -i cabin_pre.wav -af loudnorm=I=-15:TP=-1.5:LRA=11 -ar 48000 cabin3.wav',shell=True,check=True); subprocess.run('ffmpeg -hide_banner -i cabin3.wav -af ebur128=framelog=quiet:peak=true -f null - 2>&1 | grep -E "I:|Peak:"',shell=True)
