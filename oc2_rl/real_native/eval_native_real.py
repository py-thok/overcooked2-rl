"""Deterministic Real-Unity 2P Co-op Evaluator for Native v4 Pointer-Skill Checkpoints."""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from oc2_rl.real_native.native_env import MVP_4_SCENES, OC2NativeRealEnv
from oc2_rl.real_native.native_model import NativeRealMAPPOAgent


def evaluate(
    ckpt_path: str,
    game_dir: str,
    scenes: List[str],
    port: int = 8990,
    device_str: str = "cpu",
    windowed: bool = False,
    skill_timescale: float = 2.0,
    max_steps: int = 400,
) -> None:
    device = torch.device(device_str)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    ck_cfg = ck.get("cfg") or {}
    obs_version = str((ck_cfg.get("env") or {}).get("obs_version", "v413"))
    sk_equivariant = bool((ck_cfg.get("model") or {}).get("sk_equivariant", obs_version == "v414"))
    agent = NativeRealMAPPOAgent(sk_equivariant=sk_equivariant).to(device)
    agent.load_state_dict(ck["model"])
    agent.eval()

    env = OC2NativeRealEnv(
        game_dir=game_dir,
        port=port,
        scenes=scenes,
        max_skill_dt=1.0,
        max_steps=max_steps,
        d4_augment=False,
        max_idle_sec=120.0,
        skill_timescale=skill_timescale,
        windowed=windowed,
        obs_version=obs_version,
        sk_augment=False,
    )
    scores = []
    try:
        for sc in scenes:
            t0 = time.time()
            obs_pair = env.reset(scene=sc, sym_id=0)
            h = agent.init_hidden(2, device)
            done = False
            info = {}
            while not done:
                ego = torch.as_tensor(np.stack([o.ego_grid for o in obs_pair]), device=device)
                ent = torch.as_tensor(np.stack([o.entities for o in obs_pair]), device=device)
                em = torch.as_tensor(np.stack([o.entity_mask for o in obs_pair]), device=device)
                g = torch.as_tensor(np.stack([o.globals_vec for o in obs_pair]), device=device)
                am = torch.as_tensor(np.stack([o.action_mask for o in obs_pair]), device=device)
                with torch.no_grad():
                    acts, _, _, _, h = agent.act(ego, ent, em, g, am, h, deterministic=True)
                obs_pair, _, term, trunc, info = env.step((int(acts[0]), int(acts[1])))
                done = term or trunc
            sc_score = float(info.get("score", 0.0))
            scores.append(sc_score)
            print(
                f"  [EVAL v4-2P] {sc:20s} | score={sc_score:5.0f} | deliv={info.get('deliveries', 0):2d} "
                f"| msteps={info.get('step', 0):3d} | game={info.get('ep_game_dt', 0.0):5.1f}s "
                f"| users={info.get('user_count', 0)} | wall={time.time()-t0:4.1f}s",
                flush=True,
            )
    finally:
        env.close()
    print(f"  [SUMMARY] {len(scores)} scenes | mean={np.mean(scores):.1f} | nonzero={sum(s > 0 for s in scores)}/{len(scores)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--game-dir", default=os.path.expanduser("~/oc2_linux"))
    ap.add_argument("--scenes", nargs="+", default=MVP_4_SCENES)
    ap.add_argument("--port", type=int, default=8990)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--windowed", action="store_true", help="Show a visible game window (for screen recording).")
    ap.add_argument("--skill-timescale", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=400)
    args = ap.parse_args()
    evaluate(
        args.ckpt, args.game_dir, args.scenes,
        port=args.port, device_str=args.device,
        windowed=args.windowed, skill_timescale=args.skill_timescale, max_steps=args.max_steps,
    )
