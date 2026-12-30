from sim import M, hand, redid, np
from reward import PickReward,torch
def reason(e):
 poses=e.d.qpos[9:].reshape(6,7)
 if not np.isfinite(poses).all():return 'invalid'
 outside=(poses[:,0]<-.2)|(poses[:,0]>.9)|(abs(poses[:,1])>.5)|(poses[:,2]<-.012)
 outside &= e.active
 if outside[5]:return 'bin_out'
 if outside[:5].any():return 'cube_out'
 if e.level>=10 and e.d.xmat[-1,8]<.866:return 'tip'
 if e.hit:return 'impact'
 if max(poses[[0,2,3,4],2])>.075:return 'wrong'
 if e.steps>=(140 if e.level==1 else 300):return 'timeout'
 return ''
from gate import clearance
def metrics(e):
 d=e.d
 H=d.xmat[hand].reshape(3,3)
 C=d.xmat[redid].reshape(3,3)
 local=H.T@(e.red-e.tcp)
 theta=np.arctan2(H[1,0],H[0,0])-np.arctan2(C[1,0],C[0,0])
 alignment=(1+np.cos(4*theta))/2
 return [e.tcp,e.red,e.relative,d.qpos[7:9].sum(),e.forces(),np.linalg.norm(d.qvel[15:18]),np.linalg.norm(d.qvel[39:45]),d.xmat[-1,8],clearance(e) if e.level>=10 else 0.,local,alignment,e.level]
def score(r,envs,actions):
 args=[torch.as_tensor(np.asarray(xs),dtype=torch.float32) for xs in zip(*(metrics(e) for e in envs))]
 rew,ok,fail=r.step(*args,torch.as_tensor(actions,dtype=torch.float32))
 for i,e in enumerate(envs):
  rew[i]-=e.cost
  e.reason=reason(e)
  if e.reason:
   fail[i]=True;ok[i]=False
   rew[i]={'timeout':-6,'cube_out':-20,'bin_out':-20,'tip':-15}.get(e.reason,-10)
  elif e.level<=9 and r.stage[i]>=3:
   e.reason="success";ok[i]=True;fail[i]=False;rew[i]+=10.
  elif fail[i]:e.reason='drop'
  elif ok[i]:
   e.reason='success'
   if not e.near and not e.unwanted:rew[i]+=5.
 return rew,ok,fail
