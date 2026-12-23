"""The same galaxy with edges that fade: disc past 22 kpc falls off with a 3 kpc scale (no cut at 28), halo thins out past 35 kpc (no cut at 60)."""
from majs import *
import ctypes
class Fast:
    def __init__(s,eta,axis,S):
        xyz,lnA,lnT=S; s.eta=eta; s.beta=float(np.tanh(eta)); s.X=np.ascontiguousarray((xyz@(A.disc_basis(*axis)*KPC).astype('f4')).astype('f4')); s.a=lnA.astype('f4'); s.T=lnT.astype('f4')
        tab=gcore.table(); s.t0,s.dt=5.0,.005; gr=s.t0+s.dt*np.arange(1800); s.tab=np.maximum(np.nan_to_num(tab(gr),neginf=-200),-200).astype('f4').copy(order='C')
        s.ref=float(np.ravel(gcore.galaxy().ln_reference(tab,'Visible'))[0]); s.lib=ctypes.CDLL('/home/claude/majesty/fast.so')
    def linear(s,th,b_kpc,W,H,fov,aim=None,roll=False):
        b=b_kpc*KPC; t=gcore.t_seen(th,b,s.beta,True); c=A.scene_positions(np.zeros((1,3)),t,b,s.beta)[0][0]; v=[np.array(q,float) for q in A.look_basis(c/np.linalg.norm(c) if aim is None else aim,-A.YHAT)]
        if roll: v=[v[0],v[2],-v[1]]                       # a quarter turn: what was on the left is now on top
        sc=W/2/(.5*np.radians(fov)); img=np.zeros((H,W,3)); P=lambda q,ty: q.ctypes.data_as(ctypes.POINTER(ty)); D=ctypes.c_double; f,d=ctypes.c_float,ctypes.c_double
        s.lib.render(ctypes.c_long(len(s.X)),P(s.X,f),P(s.a,f),P(s.T,f),D(s.beta),D(t),D(b),D(A.SOFT_LY**2),*[P(q,d) for q in v],W,H,D(sc),P(s.tab,f),len(s.tab),D(s.t0),D(s.dt),D(2*np.log(sc)-s.ref),P(img,d))
        return img
