import numpy as np
from scipy.interpolate import PchipInterpolator
IN,OUT,OFF=2.12,91.3,-.65                    # piece of the take used; film time = take time + OFF
DUR=96.0; A=lambda x:x+OFF
CAL=A(45.9); T_END=A(84.0)
s_=lambda th: np.log(np.tan(np.radians(th)/2))
KN=[(0,.45),(A(25),1.1),(A(34.5),2.2),(A(39.5),4.6),(A(43),8.6),(A(46),13.5),(A(50),17.5),(A(54),23),(A(58.5),34),(A(61),52),(A(63.8),76),(A(68),108),(A(71.5),142),(A(75),164),(A(79.5),173.5),(A(84.5),179.4)]
TH=PchipInterpolator([k[0] for k in KN],s_(np.array([k[1] for k in KN],float)))
DINGS=[(784,.15),(622,.62),(784,A(91.6)),(622,A(92.07))]
