"""Train the hybrid visual/tactile PPO policy, optionally starting with a stage 2 model."""
import argparse
from collections import Counter
from pathlib import Path
import os
import math
import time

from runtime import configure, positive

threshold={1:.90,2:.85,3:.85,4:.85,5:.8,6:.8,7:.8,8:.8,9:.8,10:.8,11:.8,12:.75}

def stage_name(level,frac):
    return str(level) + (f'_{round(frac*100)}' if level==8 else '')

def next_course(level,frac):
    if level==8 and frac<1:return level,frac+.25
    return level+1,.25 if level==7 else 1.

def run(pool,args):
    from model import Policy,load_checkpoint
    from pool_env import task_for
    from evaluate import evaluate
    import numpy as np
    import torch
    from torch import nn

    steps, N, T = args.updates, args.envs, args.rollout
    device = args.device
    level, frac = (3 if args.pass_level2 else 1), 1.
    source = str(args.pass_level2) if args.pass_level2 else None
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261230)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    policy=Policy()
    resumed=load_checkpoint(policy,source,level2=True) if source else {}
    policy.to(device=device,memory_format=torch.channels_last)
    # Smaller fine-tuning rates for transferred weights.
    opt=torch.optim.Adam([
        {'params':policy.encoder.parameters(),'lr':4e-6 if source else 2e-5},
        {'params':[p for n,p in policy.named_parameters() if not n.startswith(('encoder.','value.'))],'lr':5e-5 if source else 2e-4},
        {'params':policy.value.parameters(),'lr':2e-4}],eps=1e-5)
    actor_params=[p for name,p in policy.named_parameters() if not name.startswith('value.')]
    print('device',(torch.cuda.get_device_name() if device=='cuda' else 'cpu'),'warm_start',source,resumed,'hybrid action 4+3')
    print('slots',Counter(task_for(i,level,frac)[0] for i in range(N)))
    stats=Counter()
    episodes=wins=0
    obs,_=pool.recv()
    print('observation',*[a.shape for a in obs])
    eval_n=review_n=eval_w=review_w=0
    best=-1
    poor=0
    it=0
    def save(name):
        path = str(out / name)
        torch.save(dict(policy=policy.state_dict(),optimizer=opt.state_dict(),
                  iteration=it,episodes=episodes,wins=wins,level=level,frac=frac,
                  stats=dict(stats),eval_n=eval_n,eval_w=eval_w,review_n=review_n,
                  review_w=review_w,source=source),path+'.tmp')
        os.replace(path+'.tmp',path)
    save('retained.pt')
    for it in range(1,steps+1):
        t=time.monotonic()
        loads=np.zeros(2)
        buf=[]
        with torch.no_grad():
            for _ in range(T):
                dist,v=policy(*obs)
                u,g=dist.sample()
                lp=dist.log_prob(u,g)
                newobs,rew,done,info,stage,_,forces=pool.step(dist.command(u,g).cpu().numpy())
                stats.update(info)
                episodes+=int(done.sum());wins+=info['success']
                loads+=forces.mean(0)
                buf.append((*obs,u,g,lp,v,rew,done))
                obs=newobs
            x,p,priv,u,g,lp,v,rews,dones=[torch.stack(z) for z in zip(*buf)]
            nv=policy.value(obs[2]).flatten()
            adv=torch.zeros_like(v);gae=0
            for j in reversed(range(T)):
                keep=(~dones[j]).float()
                gae=rews[j]+.99*keep*(nv+.95*gae)-v[j]
                adv[j]=gae;nv=v[j]
            ret=v+adv
            adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
            x,p,priv,u,g,lp,adv,ret=[a.flatten(0,1) for a in (x,p,priv,u,g,lp,adv,ret)]
        stop_epochs=False
        for epoch in range(4):
            for idx in torch.randperm(N*T,device=device).split(args.batch_size):
                dist,val=policy(x[idx],p[idx],priv[idx])
                logratio=dist.log_prob(u[idx],g[idx])-lp[idx]
                ratio=logratio.exp()
                kl=((ratio-1)-logratio).mean().detach()
                if epoch and kl.item()>.03:
                    stop_epochs=True
                    break
                pg=-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()
                loss=pg+.5*(val-ret[idx]).square().mean()-.003*dist.entropy().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(actor_params,.5,error_if_nonfinite=True)
                nn.utils.clip_grad_norm_(policy.value.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            if stop_epochs:break
        if it<=2 or it%20==0 or it==steps:save('ppo.pt')
        report=dict(stats,curriculum=level,height_pct=round(100*frac),left_mn=round(1000*loads[0]/T),
                    right_mn=round(1000*loads[1]/T),eval_n=eval_n,eval_w=eval_w,review_n=review_n,review_w=review_w)
        assert sum(stats[k+'_n'] for k in ('main','prev','base'))==episodes
        print('iter',it,'steps',it*N*T,'fps',round(N*T/(time.monotonic()-t),2),
              'loss',round(loss.item(),5),'reward',round(rews.mean().item(),5),
              'episodes',episodes,'wins',wins,'stage',stage,report,flush=True)
        if it not in (2,20) and it%args.eval_every:
            continue
        # Matched seeds for both checks, never the training slots. Never train on evaluation.
        seed=40000000+it*N
        eval_w,c1=evaluate(policy,pool,level,seed,N,frac)
        # The retention test applies only after stage 2 has been learned.
        eval_n=N
        if level>=3:
            review_w,c2=evaluate(policy,pool,2,seed,N)
            review_n=N
        else:
            review_n=review_w=c2=0
        print('evaluation',it,level,eval_w,N,review_w,review_n,flush=True)
        print('closed_at_least_once',it,c1,c2,'height_pct',round(100*frac),flush=True)
        name=stage_name(level,frac)
        retained=level<3 or review_w>=math.ceil(.85*N)
        if retained and eval_w>best:
            best=eval_w
            save(f'best_{name}.pt')
            save('retained.pt')
        poor=poor+1 if level>=3 and review_w<.70*N else 0
        if retained and eval_w>=math.ceil(threshold[level]*N) and level<12 and it<steps:
            save(f'pass_{name}.pt')
            if level==2:save('pass_level2.pt')
            level,frac=next_course(level,frac)
            print('promote',level,frac,flush=True)
            best=-1;eval_n=eval_w=review_n=review_w=0
            obs=pool.switch('next',level,28000000+it*N,frac)
        elif poor>=2 and it<steps:
            # Guard against losing the old skill twice in a row. Keep the verified snapshot.
            state=torch.load(out/'retained.pt',weights_only=True,map_location=device)
            policy.load_state_dict(state['policy'])
            opt.load_state_dict(state['optimizer'])
            for group in opt.param_groups[:2]:group['lr']*=.5
            print('restore_retained',state['iteration'],flush=True)
            del state
            poor=0
            obs=pool.switch('next',level,29000000+it*N,frac)
        else:
            obs=pool.switch('restore',level,0)
        save('ppo.pt')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    parser.add_argument("--updates", type=positive, default=8000)
    parser.add_argument("--envs", type=positive, help="default 40 on CUDA, 2 on CPU")
    parser.add_argument("--workers", type=positive, help="must divide --envs")
    parser.add_argument("--rollout", type=positive, default=32)
    parser.add_argument("--batch-size", type=positive)
    parser.add_argument("--eval-every", type=positive, default=50)
    parser.add_argument("--output", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--pass-level2", type=Path, help="optional stage 2 tactile checkpoint")
    args = parser.parse_args()
    if args.pass_level2 and not args.pass_level2.is_file():
        parser.error("--pass-level2 must point to a checkpoint file")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    args.device = configure(args.device)
    cpu = args.device == "cpu"
    args.envs = args.envs or (2 if cpu else 40)
    args.workers = args.workers or (1 if cpu else max(1,args.envs//2) if args.envs%2==0 else 1)
    args.batch_size = args.batch_size or (8 if cpu else 128)
    if args.envs % args.workers or args.envs*args.rollout < 2:
        parser.error("--workers must divide --envs and --envs * --rollout must be at least 2")
    # Import torchvision before OSMesa to avoid a Triton/LLVM loader conflict.
    import model
    from pool_env import Pool
    print("output", args.output.resolve(), "envs", args.envs, "workers", args.workers, flush=True)
    pool = Pool(args.envs, args.workers, args.device, 3 if args.pass_level2 else 1)
    try:
        run(pool,args)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
