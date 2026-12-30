"""Vectorized reward, 20 Hz. Positions in table frame, meters. Call reset after episode end."""
import torch

class PickReward:
    def __init__(self,n=2048,device='cuda'):
        self.stage=torch.zeros(n,dtype=torch.long,device=device)
        self.hold=self.stage.clone()
        self.settle=self.stage.clone()
        self.prev=torch.zeros(n,5,device=device)
        self.phi=torch.zeros(n,device=device)
        self.first=self.stage==0
        self.seen=torch.zeros(n,6,dtype=torch.bool,device=device)
        self.cleared=self.first.clone().fill_(False)

    def reset(self,ids):
        self.stage[ids]=self.hold[ids]=self.settle[ids]=0
        self.prev[ids]=0
        self.first[ids]=True
        self.seen[ids]=False
        self.cleared[ids]=False

    def step(self,tcp,red,relative,width,forces,speed,bin_speed,up,clear,local,alignment,level,action):
        # forces: [N,2] magnitudes of finger contacts filtered to red cube only.
        # width: total jaw gap. action: normalized xyz increments and gripper.
        dist=(tcp-red).norm(dim=-1)
        xy=relative[:,:2]
        height=relative[:,2]
        z=red[:,2]
        grip=(forces>0.3).all(-1)&(width>.029)&(width<.061)&(dist<.045)
        self.hold=(self.hold+1)*grip
        stable=self.hold>=4
        lift_goal=torch.where(level==1,.08,torch.where(level<=8,.12,.15))
        above=(xy.abs().amax(-1)<.047)&(height>.16)&(height<.24)
        inside=(xy.abs().amax(-1)<.061)&((height-.03).abs()<.007)
        s=self.stage
        released=(width>.06)&(forces<.1).all(-1)
        self.settle=(self.settle+1)*(inside&released&(speed<.04)&(up>.99)&(bin_speed<.08)&(s==5))
        # Require release near opening, allow some fall during jaw opening.
        drop=released&(xy.abs().amax(-1)<.05)&(height>.015)&(height<.25)
        advance=((s==0)&(dist<.045))|((s==1)&stable)|((s==2)&stable&(z>lift_goal))|((s==3)&stable&above)|((s==4)&drop)|((s==5)&(self.settle>=8))
        bonus=advance*(1.*(s==0)+4.*(s==1)+6.*(s==2)+8.*(s==3)+2.*(s==4)+35.*(s==5))
        # Approach and preshape the fingers, then descend and close.
        horizontal=(tcp[:,:2]-red[:,:2]).norm(dim=-1)
        dz=tcp[:,2]-z
        center=torch.exp(-horizontal/.065)
        raised=(horizontal<.045)&(dz>.055)&(dz<.16)
        aligned=(horizontal<.023)&(dz>=-.01)&(dz<.11)
        between=(local[:,0].abs()<.014)&(local[:,1].abs()+.02<width/2)&(local[:,2].abs()<.016)
        contact=(forces>.3)&(dist[:,None]<.045)
        events=torch.stack([raised,aligned,aligned&(alignment>.90),between,contact.any(1),contact.all(1)],1)
        events &= (s<2)[:,None]
        bonus+=((events&~self.seen)*action.new_tensor([1.,1.,.5,2.,.3,2.])).sum(1)
        self.seen|=events
        pre=5*torch.exp(-dist/.30)+center*(1+.6*alignment+.5*(width/.08).clamp(0,1)*torch.sigmoid(80*(dz-.03)))
        target=(xy.square().sum(-1)+(height-.19).square()).sqrt()
        carry=6*((z-.02)/(lift_goal-.02)).clamp(0,1)+(level>=10)*4*torch.exp(-target/.15)
        # Freeze the potential on entering the release region, including during jaw opening.
        phi=torch.where(s>=4,self.phi,pre+grip*carry)
        # Reward best progress only once per episode.
        shaping=torch.where(self.first|(s>=4),0.,(phi-self.phi).clamp_min(0.))
        self.phi=torch.maximum(torch.where(self.first,phi,self.phi),phi)
        smooth=(action[:,:3]-self.prev[:,:3]).square().sum(-1)
        fail=(s>=3)&(s<=4)&(z<.06)&~inside
        bonus+=((s==5)&advance)*5*self.cleared
        self.cleared|=clear.bool()
        s.add_(advance.long())
        success=(s==6)&~fail
        reward=1.5*clear+bonus+shaping-.01-.001*smooth-.004*(action[:,4]-self.prev[:,4]).square()-.003*action[:,:3].square().sum(-1)-.01*(action[:,3]-self.prev[:,3]).abs()
        self.prev.copy_(action)

        self.first.fill_(False)
        return torch.where(fail,-10.,reward),success,fail
