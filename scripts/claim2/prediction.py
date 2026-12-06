"""Run from the experiment root with the same native libraries as the formal run."""
import argparse
import csv
import hashlib
import json
import sys
from collections import deque
from pathlib import Path
from statistics import mean

import torch
torch.use_deterministic_algorithms(True)  # Load before importing the renderer.
sys.path.insert(0,str(Path.cwd()))
from planet.memory_eval import Agent, Config, Env, configure_torch, evaluate, preprocess, rng_seed
import numpy as np


@torch.inference_mode()
def compare(agent, record):
    cfg, model = agent.cfg, agent.model
    e, t = record["env_seed"], record["onset"]
    env = Env(cfg.domain,cfg.task,cfg.action_repeat,cfg.episode_steps,e)
    env.seed(e)
    frame = env.reset()
    state = torch.zeros(1,cfg.state_size,device=agent.device)
    belief = torch.zeros(1,cfg.belief_size,device=agent.device)
    prev = torch.zeros(1,env.action_dim,device=agent.device)
    hist = deque(maxlen=5)
    actions, rewards = [], []
    prefix = hashlib.sha256()
    origin = t-1
    for step in range(origin+10):
        torch.manual_seed(rng_seed(e,step,0))
        image = torch.from_numpy(frame).to(agent.device)[None]
        with agent._cnn_autocast():
            emb = model.encoder(preprocess(image,cfg.bit_depth)).float()
        torch.manual_seed(rng_seed(e,step,1))
        state,belief = model.rssm.filter_step(state,prev,belief,emb)
        if step <= origin:
            hist.append((step,prev,emb))
        if step == origin:
            full = state,belief
        torch.manual_seed(rng_seed(e,step,2))
        prev = model.planner(state,belief)[None]
        action = prev[0].cpu().numpy()
        if step < t:
            prefix.update(frame.tobytes())
            prefix.update(action.tobytes())
        frame,reward = env.step(action)
        if step < t:
            prefix.update(np.float64(reward).tobytes())
        if step >= origin:
            actions.append(prev)
            rewards.append(float(reward))
    if prefix.hexdigest()!=record["prefix"] or rewards!=record["rewards"][origin:origin+10]:
        raise ValueError(f"Reference A trajectory differs for {record['seed']}, {e}")
    state,belief = (torch.zeros_like(x) for x in full)
    for step,incoming,emb in hist:
        torch.manual_seed(rng_seed(e,step,1))
        state,belief = model.rssm.filter_step(state,incoming,belief,emb)
    action_seq = torch.stack(actions,dim=1).expand(10,-1,-1).contiguous()
    forecasts = []
    for st,bt in (full,(state,belief)):
        torch.manual_seed(10000000+e)
        features = model.rssm.imagine(st.expand(10,-1).contiguous(),bt.expand(10,-1).contiguous(),action_seq)
        forecasts.append(model.reward(features).squeeze(-1).mean(0).cpu().tolist())
    rows = []
    for h in (1,5,10):
        actual = rewards[h-1]
        f,b = [x[h-1] for x in forecasts]
        rows.append(dict(seed=record["seed"], env_seed=e, horizon=h, actual=actual,
                         full_prediction=f, short_prediction=b, full_error=abs(f-actual),
                         short_error=abs(b-actual), error_reduction=abs(b-actual)-abs(f-actual)))
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    source=Path("runs/memory-pilot-warmup" if args.pilot else "runs/memory-main")
    rows=[]
    for seed in ([0] if args.pilot else range(3)):
        folder=Path(f"models/cartpole_swingup_seed{seed}")
        config=(folder/"config.json").read_bytes()
        weight=folder/"checkpoint.pt"
        digest=hashlib.sha256(config+weight.read_bytes()).hexdigest()
        cfg=Config(**json.loads(config))
        cfg.device="cuda"
        device=configure_torch(cfg)
        torch.backends.cudnn.benchmark=False
        torch.use_deterministic_algorithms(True)
        def environment(e):
            return Env(cfg.domain,cfg.task,cfg.action_repeat,cfg.episode_steps,e)
        agent=Agent(cfg,environment(0).action_dim,device)
        checkpoint=torch.load(weight,map_location="cpu",weights_only=True)
        if checkpoint["episode"]!=1000: raise ValueError("Expected episode 1000")
        agent.model.load_state_dict(checkpoint["model"])
        agent.model.eval()
        evaluate(agent,environment(9099),9099,"A",31)
        for e in ([9099] if args.pilot else range(9100,9110)):
            record=json.loads((source/f"{seed}-{e}-A.json").read_text())
            if (record["seed"],record["env_seed"],record["condition"],record["model_digest"])!=(seed,e,"A",digest):
                raise ValueError("Record/checkpoint mismatch")
            rows.extend(compare(agent,record))
            print(f"Matched checkpoint {seed}, start {e}",flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"predictions.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for h in (1,5,10):
        for s in sorted({r["seed"] for r in rows})+["all"]:
            group=[r for r in rows if r["horizon"]==h and (s=="all" or r["seed"]==s)]
            print(h,s,*[round(mean(r[k] for r in group),4) for k in ("full_error","short_error","error_reduction")])

if __name__=="__main__":
    main()
