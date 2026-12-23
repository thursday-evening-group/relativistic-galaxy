"""Mute everything in the captain's take that is not speech (clicks, lip noise, breaths): phrases kept, with soft edges."""
import scipy.io.wavfile as wf,numpy as np,scipy.signal as ss
sr,r=wf.read('dry3.wav'); r=r/32768.; x=ss.sosfiltfilt(ss.butter(2,100,'highpass',fs=sr,output='sos'),r); w=480; q=20*np.log10(np.sqrt((x[:len(x)//w*w].reshape(-1,w)**2).mean(1))+1e-7)
i=np.flatnonzero(q>-50); seg=[[i[0],i[0]]]
for k in i[1:]:
    if k-seg[-1][1]>12: seg.append([k,k])
    else: seg[-1][1]=k
g=np.zeros(len(r)); t=np.arange(len(r))/sr; n=0
for a,b in seg:
    a,b=a/100,(b+1)/100
    if b-a<.3: n+=1; continue
    g=np.maximum(g,np.clip((t-(a-.07))/.04,0,1)*np.clip((b+.17-t)/.12,0,1))
wf.write('dry4.wav',sr,(r*g*32767).astype('i2')); print('phrases',len(seg)-n,'stray sounds muted',n,'| muted share %.0f%%'%(100*(g==0).mean()))
