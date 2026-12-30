import numpy as np
def wall_gap(e):
 # Signed separating distance of two oriented squares on the table.
 R=e.d.xmat[-1].reshape(3,3)[:2,:2]
 C=e.d.xmat[e.d.model.jnt_bodyid[10]].reshape(3,3)[:2,:2]
 delta=e.red[:2]-e.bin
 a=np.abs(R.T@delta)-.1-.02*np.abs(R.T@C).sum(1)
 b=np.abs(C.T@delta)-.02-.1*np.abs(C.T@R).sum(1)
 return max(a.max(),b.max())
def init_gate(e):
 e.near=wall_gap(e)<=.015 and np.linalg.norm(np.maximum(abs(e.relative[:2])-.1,0))<.043
 e.prevbin=e.bin.copy()
 e.unwanted=False
 e.authorized=False
 e.cost=0.
def clearance(e):
 delta=np.linalg.norm(e.bin-e.prevbin)
 e.prevbin=e.bin.copy()
 e.cost=0.
 if not e.touched:return 0.
 gap=wall_gap(e)
 grounded=e.red[2]<.035 and np.linalg.norm(e.red-e.startred)<.025
 if not e.authorized and e.near and grounded and gap<=.022 and not e.cleared:e.authorized=True
 if e.cleared or not e.authorized or not grounded:
  e.cost=25*max(0.,delta-.0001)
  if np.linalg.norm(e.bin-e.initial)>.01 and not e.cleared:e.unwanted=True
  return 0.
 if e.d.xmat[-1,8]<.98 or np.linalg.norm(e.bin)>.69 or abs(e.bin[1])>.36:
  e.cost=25*delta
  return 0.
 if gap>=.065 and np.linalg.norm(e.bin-e.initial)>.04:
  e.cleared=True
  return 1.
 return 0.
