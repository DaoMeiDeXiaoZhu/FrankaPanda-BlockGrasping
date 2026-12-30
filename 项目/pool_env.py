"""Synchronous slots. Allocate training by steps, not by episode length."""
import multiprocessing as mp
from collections import Counter
from verify import score, PickReward, torch
from sim import m, M, Env, np, eyes
from observations import actor_input,privileged,apply_action,read_force

def task_for(i,level,frac):
    if level==1 or i%10<7:return 'main',level,frac
    if i%10<9:
        if level==8 and frac>.25:return 'prev',8,frac-.25
        return 'prev',level-1,1.
    return 'base',1,1.

def worker(pipe,raw,start,n,first_level):
 images=np.frombuffer(raw,np.uint8).reshape(-1,2,256,256,3)[start:start+n]
 def fresh(level,frac,seed,testing):
    envs=[]
    for j in range(n):
        group,k,f=('eval',level,frac) if testing else task_for(start+j,level,frac)
        e=Env(seed+start+j,k,testing,f);e.group=group
        envs.append(e)
    return envs,PickReward(n,'cpu'),np.zeros((n,5),np.float32),np.zeros(n,bool)
 envs,r,last,finished=fresh(first_level,1.,27000000,False)
 saved=None
 restored=False
 with m.Renderer(M,256,256) as renderer:
  result=None
  while True:
   p=[];priv=[]
   for j,e in enumerate(envs):
    if not restored and not finished[j]:images[j]=eyes(renderer,e)
    p.append(actor_input(e,last[j]))
    priv.append(privileged(e,p[-1],r,j))
   restored=False
   pipe.send((np.array(p),np.array(priv),result))
   actions=pipe.recv()
   if actions is None:break
   if isinstance(actions,tuple):
    mode,level,frac,initseed=actions
    if mode=='eval':
     # Re-rendering an unchanged pose can differ by one intensity unit on EGL.
     if saved is None:saved=envs,r,last,finished,images.copy()
     envs,r,last,finished=fresh(level,frac,initseed,True)
    elif mode=='restore':
     envs,r,last,finished,frames=saved;saved=None
     images[:]=frames
     del frames
     restored=True
    elif mode=='next':
     saved=None
     envs,r,last,finished=fresh(level,frac,initseed,False)
    else:raise ValueError(mode)
    result=None;continue
   for j,(e,a) in enumerate(zip(envs,actions)):
    if not finished[j]:apply_action(e,a)
   rew,ok,fail=score(r,envs,actions)
   forces=np.stack([read_force(e.d) for e in envs])
   for e,f in zip(envs,forces):e.both|=bool(min(f)>.3)
   done=(ok|fail)&~torch.from_numpy(finished)
   last[:]=actions
   stats=Counter()
   for j in done.nonzero().flatten().tolist():
    e=envs[j]
    if e.evaluation:
     finished[j]=True
     continue
    for k,key in enumerate(('overhead','aligned','oriented','between','contact','dual')):
        stats[key]+=int(r.seen[j,k])
    for k,key in enumerate(('approach','grip','lift','above','release'),1):
        stats[key]+=int(r.stage[j]>=k)
    stats[e.group+'_n']+=1
    stats[e.group+'_w']+=int(ok[j])
    stats[e.reason]+=1
    stats['both']+=int(e.both);stats['closed']+=int(e.closed)
    stats['cleared']+=int(e.cleared);stats['near']+=int(e.near)
    stats['far_push']+=int(not e.near and e.unwanted)
    stats['direct_win']+=int(e.level>=10 and not e.near and not e.unwanted and ok[j])
    stats['push_win']+=int(e.cleared and ok[j])
    e.reset();last[j]=0;r.reset(j)
   result=(rew.numpy(),done.numpy(),stats,r.stage.tolist(),(ok&done).numpy(),forces)
class Pool:
 def __init__(self,N,W,device,first_level):
  self.device=device
  ctx=mp.get_context('fork' if 'fork' in mp.get_all_start_methods() else 'spawn')
  self.raw=ctx.RawArray('B',N*2*256*256*3)
  self.img=np.frombuffer(self.raw,np.uint8).reshape(N,2,256,256,3)
  self.ps=[];self.pipes=[]
  assert N%W==0
  for j in range(W):
   c,d=ctx.Pipe()
   p=ctx.Process(target=worker,args=(d,self.raw,j*(N//W),N//W,first_level),daemon=True)
   p.start();d.close();self.ps.append(p);self.pipes.append(c)
 def recv(self):
  data=[]
  for c in self.pipes:
   if not c.poll(120):raise TimeoutError("render worker")
   data.append(c.recv())
  props,priv,results=zip(*data)
  # CPU rollouts also need a private copy before workers overwrite shared memory.
  images=torch.from_numpy(self.img).to(self.device,copy=True)
  return (images,torch.from_numpy(np.concatenate(props)).to(self.device),torch.from_numpy(np.concatenate(priv)).to(self.device)),results
 def switch(self,mode,level,seed,frac=1.):
  for c in self.pipes:c.send((mode,level,frac,seed))
  return self.recv()[0]
 def step(self,a):
  for c,x in zip(self.pipes,np.split(a,len(self.pipes))):c.send(x)
  obs,res=self.recv()
  rew,done,stats,stage,ok,forces=zip(*res)
  return obs,torch.from_numpy(np.concatenate(rew)).to(self.device),torch.from_numpy(np.concatenate(done)).to(self.device),sum(stats,Counter()),sum(stage,[]),np.concatenate(ok),np.concatenate(forces)
 def close(self):
  for c in self.pipes:
   try:c.send(None)
   except (BrokenPipeError, EOFError, ConnectionResetError):pass
  for p in self.ps:
   p.join(5)
   if p.is_alive():
    p.terminate()
    p.join()
  for c in self.pipes:c.close()
