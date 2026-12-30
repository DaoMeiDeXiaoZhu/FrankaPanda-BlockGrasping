"""Deterministic, headless Panda policy inference. Does not start an optimizer."""
import argparse
from pathlib import Path
from runtime import configure, positive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--self-check", action="store_true", help="single random-weight forward and physics step")
    parser.add_argument("--stage", type=int, choices=range(1, 13), help="default: checkpoint stage")
    parser.add_argument("--episodes", type=positive, default=1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--height", type=int, choices=(25,50,75,100), help="stage 8 arm height, percent")
    parser.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    args = parser.parse_args()
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error("--checkpoint must point to a checkpoint file")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    device = configure(args.device)
    import numpy as np
    import torch
    from model import Policy
    from observations import actor_input, apply_action
    from sim import Env, M, m, eyes
    from verify import PickReward, score
    from finger_sensors import read_force

    torch.manual_seed(args.seed)
    policy = Policy()
    meta = load_model(policy,args.checkpoint)
    policy.to(device=device,memory_format=torch.channels_last).eval()
    stage = args.stage or int(meta.get("level", 1))
    if not 1 <= stage <= 12:
        parser.error("invalid checkpoint stage, use --stage 1 to 12")
    if args.height and stage != 8:
        parser.error("--height applies to stage 8 only")
    frac = (args.height/100 if args.height else float(meta.get("frac",1.))) if stage == 8 else 1.
    print(f"device={device} stage={stage} checkpoint_iteration={meta.get('iteration','-')}", flush=True)

    wins=0
    with torch.inference_mode(), m.Renderer(M,256,256) as renderer:
        for i in range(args.episodes):
            env = Env(args.seed+i, level=stage, evaluation=True, height_fraction=frac)
            rewards = PickReward(1,"cpu")
            last = np.zeros(5, np.float32)
            for _ in range(300):
                rgb = eyes(renderer,env)
                features = actor_input(env,last)
                x = torch.from_numpy(rgb[None]).to(device)
                p = torch.from_numpy(features[None]).to(device)
                dist = policy.distribution(x,p)
                a = dist.command(*dist.mode()).cpu().numpy()
                if not np.isfinite(a).all():
                    raise RuntimeError("Non-finite policy action")
                apply_action(env,a[0])
                last = a[0]
                _, ok, fail = score(rewards,[env],a)
                if args.self_check:
                    if rgb.shape != (2,256,256,3) or any(np.ptp(frame)==0 for frame in rgb):
                        raise RuntimeError("Invalid camera output")
                    if not np.isfinite(env.d.qpos).all() or not np.isfinite(features).all():
                        raise RuntimeError("Non-finite physics or sensor data")
                    print("Self-check OK (random weights)", "rgb", rgb.shape, "actor", features.shape,
                          "action", a[0].round(4), "touch_N", read_force(env.d))
                    return
                if ok.item() or fail.item():
                    wins += int(ok.item())
                    print(f"episode={i+1} steps={env.steps} outcome={env.reason}",flush=True)
                    break
    print(f"success={wins}/{args.episodes} ({wins/args.episodes:.1%})")


def load_model(policy, path):
    if not path:
        return {}
    from model import load_checkpoint
    return load_checkpoint(policy,path)


if __name__ == "__main__":
    main()
