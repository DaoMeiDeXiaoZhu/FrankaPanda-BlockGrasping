import torch,numpy as np

@torch.no_grad()
def evaluate(policy,pool,level,seed,n,frac=1.):
    imgs,p,_=pool.switch('eval',level,seed,frac)
    seen=np.zeros(n,bool);hits=0;closed=np.zeros(n,bool)
    for i in range(300):
        dist=policy.distribution(imgs,p)
        a=dist.command(*dist.mode()).cpu().numpy()
        closed|=(a[:,3]==-1)&~seen
        (imgs,p,_),_,done,_,_,ok,_=pool.step(a)
        hits+=int((ok&~seen).sum());seen|=done.cpu().numpy()
        if seen.all():break
    assert seen.all()
    return hits,int(closed.sum())
