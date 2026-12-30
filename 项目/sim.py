from gate import init_gate
from course import reset_scene
import mujoco as m,numpy as np,re
from pathlib import Path
from xml.sax.saxutils import quoteattr
PANDA=Path(__file__).resolve().parent / "panda"
s=(PANDA/"panda.xml").read_text(encoding="utf-8").replace('meshdir="assets"', "meshdir="+quoteattr(str(PANDA/"assets")))
s=re.sub('<keyframe>.*?</keyframe>','',s,flags=re.S)
a='<light pos="1 -.4 2" dir="0 0 -1" diffuse=".7 .7 .7"/>'
def vec(x):return ' '.join(map(str,x))
def box(p,d,c):
 global a
 a+=f'<geom type="box" pos="{vec(p)}" size="{vec(np.array(d)/2)}" rgba="{c} 1"/>'
box([.35,0,-.035],[1.1,1,.07],'.68 .61 .49')
for x in [-.12,.82]:
 for y in [-.42,.42]:box([x,y,-.415],[.07,.07,.69],'.21 .25 .3')
box([0,0,-.79],[4,4,.06],'.26 .31 .37')
for x,y,c in [(.39,-.17,'.03 .22 .95'),(.54,-.09,'.96 .02 .02'),(.59,.08,'.02 .7 .15'),(.65,-.22,'1 .66 .01'),(.37,.04,'.58 .05 .85')]:
 a+=f'<body pos="{x} {y} .02"><freejoint/>'
 box([0,0,0],[.04]*3,c)
 a+='</body>'
a+='<body name="bin"><freejoint/><inertial pos="0 0 .045" mass=".32" diaginertia=".002 .002 .003"/>'
for x,y,z,w,d,h in [(0,0,.005,.2,.2,.01),(.095,0,.06,.01,.2,.12),(-.095,0,.06,.01,.2,.12),(0,.095,.06,.18,.01,.12),(0,-.095,.06,.18,.01,.12)]:
 box([x,y,z],[w,d,h],'.04 .47 .53')
a+="</body>"
for name,p,t,f in [('overview',[1.62,-1.65,1.28],[.35,0,.06],46),('desk',[1.02,0,1.55],[.35,0,0],47)]:
 z=np.subtract(p,t);z/=np.linalg.norm(z);r=np.cross([0,0,1],z);r/=np.linalg.norm(r)
 a+=f'<camera name="{name}" pos="{vec(p)}" xyaxes="{vec(r)} {vec(np.cross(z,r))}" fovy="{f}"/>'
s=s.replace('</worldbody>',a+'</worldbody>').replace('<worldbody>','<visual><global offwidth="1280" offheight="1024"/></visual><worldbody>')
s=s.replace('<inertial mass="0.73"', '<camera name="wrist" pos=".095 0 .018" xyaxes="0 -1 0 -.92 0 -.392" fovy="85"/><inertial mass="0.73"')
s=s.replace('<option ','<option cone="elliptic" impratio="10" ').replace('<camera name="wrist"','<site name="tcp" pos="0 0 .103" size=".001" rgba="0 0 0 0"/><camera name="wrist"')
s=s.replace('<body name="','<body gravcomp="1" name="')
s=s.replace('gravcomp="1" name="bin"','name="bin"')
def rotation(a):
 c,t=np.cos(a),np.sin(a)
 return np.array([[c,-t],[t,c]])
def valid(p):
 return .095<=p[0] and abs(p[1])<.464 and .237<np.linalg.norm(p)<.68
from finger_sensors import add_touch
s=add_touch(s)
M=m.MjModel.from_xml_string(s)
M.actuator_gainprm[7,0]*=6;M.actuator_biasprm[7,1]*=6
hand=M.body('hand').id
fids=[M.body(i+'_finger').id for i in ('left','right')]
M.body_gravcomp[1:fids[-1]+1]=1
redid=M.jnt_bodyid[10]
class Env:
 def __init__(self,seed,level=12,evaluation=False,height_fraction=1.):
  self.height_fraction=height_fraction
  self.level=level; self.evaluation=evaluation
  self.rng=np.random.default_rng(seed)
  self.d=m.MjData(M);self.k=m.MjData(M);self.reset()
 def reset(self):
  d=self.d;m.mj_resetData(M,d)
  reset_scene(self)
  self.closed=False
  d.ctrl[:7]=d.qpos[:7];d.ctrl[7]=255
  m.mj_step(M,d,nstep=50);m.mj_forward(M,d)
  self.goal=self.tcp.copy()
  self.initial=self.bin.copy()
  self.startred=self.red.copy()
  self.gap=max(abs(self.relative[:2]))
  self.steps=0
  init_gate(self)
  if self.level<10:self.near=False
 @property
 def bin(self):return self.d.qpos[44:46]
 @property
 def relative(self):return self.d.xmat[-1].reshape(3,3).T@(self.red-self.d.qpos[44:47])
 @property
 def tcp(self):return self.d.site_xpos[0]
 @property
 def red(self):return self.d.qpos[16:19]
 def step(self,target,opening):
  d=self.d;k=self.k;k.qpos[:7]=d.ctrl[:7]
  J=np.empty((6,M.nv))
  for _ in range(6):
   m.mj_kinematics(M,k);m.mj_comPos(M,k)
   R=k.xmat[hand].reshape(3,3)
   pos=k.xpos[hand]+.103*R[:,2]
   goalR=np.diag([1.,-1.,-1.]);goalR[:2,:2]=rotation(self.yaw)@goalR[:2,:2];rot=R@goalR.T
   err=np.r_[target-pos,.5*(rot[1,2]-rot[2,1]),.5*(rot[2,0]-rot[0,2]),.5*(rot[0,1]-rot[1,0])]
   if np.linalg.norm(err)<1e-5:break
   m.mj_jac(M,k,J[:3],J[3:],pos,hand)
   j=J[:,:7]
   dq=j.T@np.linalg.solve(j@j.T+.001*np.eye(6),err)
   k.qpos[:7]=np.clip(k.qpos[:7]+dq.clip(-.09,.09),*M.jnt_range[:7].T)
  start=d.ctrl[:7].copy();d.ctrl[7]=(.18+.82*opening)*255
  self.steps+=1
  self.touched=max(0,self.touched-1)
  for t in range(1,6):
   d.ctrl[:7]=start+(k.qpos[:7]-start)*(t*.2);m.mj_step(M,d,nstep=5)
   for c in d.contact:
    a,b=sorted(M.geom_bodyid[c.geom])
    if b==M.nbody-1 and 1<a<=fids[-1]:self.touched=4
    if a==0 and 1<b<=fids[-1] and c.dist<-.002:self.hit=True
  m.mj_forward(M,d)
 def forces(self):
  f=np.zeros(2);v=np.zeros(6)
  for i,c in enumerate(self.d.contact):
   ids=M.geom_bodyid[c.geom]
   if redid in ids:
    for j,b in enumerate(fids):
     if b in ids:
      m.mj_contactForce(M,self.d,i,v);f[j]+=v[0]
  return f


def eyes(renderer, env):
    """Fixed tabletop camera first, wrist camera second."""
    frames = []
    for name in ("desk", "wrist"):
        renderer.update_scene(env.d, camera=name)
        frames.append(renderer.render().copy())
    return np.stack(frames)
