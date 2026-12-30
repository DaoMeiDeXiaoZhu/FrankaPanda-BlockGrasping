import math
import torch
from torch import nn
from observations import ACTOR_DIM, VALUE_DIM
from torchvision.models import resnet18

class Policy(nn.Module):
 def __init__(self):
  super().__init__()
  # GroupNorm avoids rollout/update discrepancies from running batch statistics.
  base=resnet18(weights=None,norm_layer=lambda c:nn.GroupNorm(16,c))
  self.encoder=nn.Sequential(*list(base.children())[:-2],nn.Conv2d(512,32,1),nn.SiLU(),
      nn.Flatten(),nn.Linear(32*8*8,256),nn.LayerNorm(256),nn.Tanh())
  self.body=nn.Sequential(nn.Linear(ACTOR_DIM,128),nn.LayerNorm(128),nn.Tanh())
  self.core=nn.Sequential(nn.Linear(640,256),nn.LayerNorm(256),nn.Tanh())
  self.actor=nn.Linear(256,4);self.jaw=nn.Linear(256,3);self.value=nn.Sequential(nn.Linear(VALUE_DIM,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,1))
  self.std=nn.Parameter(torch.full((4,),-.4))
  nn.init.orthogonal_(self.actor.weight,.01);nn.init.zeros_(self.actor.bias)
 def distribution(self,x,p):
  with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=x.is_cuda and torch.cuda.is_bf16_supported()):
   rgb=x.reshape(-1,256,256,3).permute(0,3,1,2).float()/127.5-1
   feat=self.encoder(rgb).reshape(-1,512)
  h=self.core(torch.cat([feat.float(),self.body(p)],1))
  return Hybrid(self.actor(h),self.std.clamp(-2,.3).exp(),self.jaw(h))
 def forward(self,x,p,priv):
  return self.distribution(x,p),self.value(priv).flatten()

class Hybrid:
    """Joint PPO action. Gaussian is scored in latent space before the tanh."""
    def __init__(self, mean, sd, logits):
        self.motor = torch.distributions.Normal(mean,sd)
        self.grip = torch.distributions.Categorical(logits=logits)

    def sample(self):
        return self.motor.sample(), self.grip.sample()

    def mode(self):
        return self.motor.mean, self.grip.logits.argmax(-1)

    @staticmethod
    def command(u,g):
        v=u.tanh()
        return torch.cat([v[:,:3],g[:,None].float()-1,v[:,3:]],dim=1)

    def log_prob(self,u,g):
        return self.motor.log_prob(u).sum(-1)+self.grip.log_prob(g)

    def entropy(self):
        return self.motor.entropy().sum(-1)+self.grip.entropy()

def load_checkpoint(policy, path, level2=False):
    """Load a bridge state dict, or adapt the earlier 5-channel continuous actor."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if level2 and ck.get("level", 2) != 2:
        raise ValueError("--pass-level2 expects a stage 2 checkpoint")
    state = dict(ck.get("policy", ck))
    if "jaw.weight" not in state and state["actor.weight"].shape[0] == 5:
        w, b = state["actor.weight"], state["actor.bias"]
        temp = .32
        state["jaw.weight"] = torch.stack([-w[3], torch.zeros_like(w[3]), w[3]]) / temp
        state["jaw.bias"] = torch.stack([-b[3] - math.atanh(.55),
                                         torch.zeros_like(b[3]),
                                         b[3] - math.atanh(.65)]) / temp
        for key in ("actor.weight", "actor.bias", "std"):
            state[key] = state[key][[0, 1, 2, 4]]
    policy.load_state_dict(state, strict=True)
    return {k: ck[k] for k in ("level", "frac", "iteration") if k in ck}
