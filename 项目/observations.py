"""Inputs are split *before* they reach the two disjoint networks."""
import numpy as np
from finger_sensors import read_force,read_pressure

ACTOR_DIM=29
VALUE_DIM=117

def actor_input(e,last):
    d=e.d
    # 9 joint angles, 9 velocities, TCP xyz, last 5 commands, open latch, 2 pressure estimates.
    pressure=np.log1p(np.clip(read_pressure(d),0,500000)/1000)/4.
    return np.r_[d.qpos[:9], d.qvel[:9], e.tcp,last,e.open,pressure].astype(np.float32)

def privileged(e,p,r,j):
    d=e.d
    return np.r_[p,d.qpos[9:],np.clip(d.qvel[9:],-5.,5.),e.red-e.tcp,e.relative,
                 r.stage[j].item()/6,r.hold[j].item()/300,e.steps/300,(min(e.level,3) if e.level<=9 else e.level-6)/6].astype(np.float32)

def apply_action(e,a):
    xyz=a[:3].copy()
    if e.level==1: xyz[0]=0
    else:e.yaw=np.clip(e.yaw+.052*a[4],-1.57,1.57)
    e.goal=np.clip(e.goal+.009*xyz,[.075,-.48,.019],[.72,.48,.51])
    length=np.linalg.norm(e.goal[:2])
    if length>.71:e.goal[:2]*=.71/length
    e.goal=e.tcp+np.clip(e.goal-e.tcp,-.04,.04)
    # Three discrete choices: -1 close, 0 keep the latched command, +1 open.
    if e.lock==0:
        if e.open and a[3]==-1:e.open=0.;e.lock=7;e.closed=True
        elif not e.open and a[3]==1:e.open=1.;e.lock=7
    else:e.lock-=1
    e.step(e.goal,e.open)
