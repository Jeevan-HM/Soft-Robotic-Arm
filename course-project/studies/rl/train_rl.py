"""Train a neural-network RL controller for the soft arm, starting from the CEM controller.

Stages
  0. Score the CEM controller (teacher) on the fixed validation set.
  1. DAgger behaviour cloning: copy the CEM controller into the PPO actor network.
  2. Critic warm-up: PPO updates with the actor frozen, so the value function is sensible
     before the policy is allowed to move.
  3. PPO fine-tuning (Stable-Baselines3) under randomized delay, noise, plant changes and
     pushes. The best validation checkpoint is kept, so the result is never worse than the
     cloned policy on the validation set.

Run from course-project/ with the project venv (needs the `train` extra: torch, stable-baselines3):
  .venv/bin/python studies/rl/train_rl.py --smoke            # ~minutes, checks the pipeline
  .venv/bin/python studies/rl/train_rl.py --out studies/rl/runs/final
Outputs in --out: bc_policy.npz, rl_policy.npz (best validation), ppo_final.zip, ppo_best.zip,
progress.jsonl, summary.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np                                                     # noqa: E402
import torch                                                           # noqa: E402
from torch import nn                                                   # noqa: E402
from stable_baselines3 import PPO                                      # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback            # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv             # noqa: E402

from rl_env import (NO_DELAY, RESIDUAL_WEIGHT, SoftArmTrackEnv, collect_episode,       # noqa: E402
                    run_episode, validation_conditions)
from rl_features import NumpyPolicy                                    # noqa: E402


class EnvFactory:
    def __init__(self, duration_s, residual=False, delay=None, residual_weight=RESIDUAL_WEIGHT):
        self.duration_s, self.residual, self.delay = duration_s, residual, delay
        self.residual_weight = residual_weight

    def __call__(self):
        return SoftArmTrackEnv(self.duration_s, randomize=True, residual=self.residual,
                               delay=self.delay, residual_weight=self.residual_weight)


def export_layers(policy):
    linears = [m for m in policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)]
    linears.append(policy.action_net)
    return {"layers": [(m.weight.detach().cpu().numpy().copy(), m.bias.detach().cpu().numpy().copy())
                       for m in linears], "activation": "tanh"}


def save_npz(layers, path):
    NumpyPolicy(layers["layers"], layers["activation"]).save(path)


def actor_parameters(policy):
    return [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters()]


def set_actor_trainable(policy, flag):
    for p in actor_parameters(policy):
        p.requires_grad_(flag)
    policy.log_std.requires_grad_(flag)


def fit_bc(policy, obs, act, epochs, lr, batch, seed, log):
    """Regress the actor mean onto teacher actions (MSE). 5 % of samples held out."""
    torch.manual_seed(seed)
    x, y = torch.as_tensor(obs, dtype=torch.float32), torch.as_tensor(act, dtype=torch.float32)
    perm = torch.randperm(len(x))
    hold = max(1, len(x)//20)
    xv, yv, xt, yt = x[perm[:hold]], y[perm[:hold]], x[perm[hold:]], y[perm[hold:]]
    optimizer = torch.optim.Adam(actor_parameters(policy), lr=lr)
    steps = max(1, epochs*int(np.ceil(len(xt)/batch)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=lr*0.03)
    mean = lambda z: policy.action_net(policy.mlp_extractor.forward_actor(z))
    policy.train()
    for epoch in range(epochs):
        order = torch.randperm(len(xt))
        total = 0.0
        for start in range(0, len(xt), batch):
            idx = order[start:start+batch]
            loss = torch.mean((mean(xt[idx])-yt[idx])**2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()*len(idx)
        if epoch == epochs-1 or epoch % max(1, epochs//5) == 0:
            with torch.no_grad():
                held = float(torch.mean((mean(xv)-yv)**2))
            log({"stage": "bc", "epoch": epoch+1, "train_mse": total/len(xt), "holdout_mse": held})
    with torch.no_grad():
        return float(torch.mean((mean(xv)-yv)**2))


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["label"].rsplit("_", 1)[0], []).append(row)
    mean = lambda rs, k: float(np.mean([r[k] for r in rs if r[k] is not None])) \
        if any(r[k] is not None for r in rs) else None
    return {"score": float(np.mean([r["cost"] for r in rows])),
            "failures": int(sum(r["failed"] for r in rows)),
            "groups": {g: {k: mean(rs, k) for k in ("cost", "rmse_mm", "after2s_mm",
                                                    "slew_psi_s", "limits_pct")}
                       for g, rs in groups.items()}}


class ValidationCallback(BaseCallback):
    def __init__(self, validate, every, out, log, admissible=None):
        super().__init__()
        self.validate, self.every, self.out, self.log = validate, every, out, log
        self.admissible = admissible or (lambda result: True)
        self.last, self.best = 0, None

    def check(self, force=False):
        if not force and self.num_timesteps-self.last < self.every:
            return
        self.last = self.num_timesteps
        layers = export_layers(self.model.policy)
        result = self.validate(layers)
        (self.out/"checkpoints").mkdir(exist_ok=True)
        save_npz(layers, self.out/"checkpoints"/f"policy_{self.num_timesteps:09d}.npz")
        allowed = self.admissible(result)
        improved = allowed and (self.best is None or result["score"] < self.best["score"])
        if improved:
            self.best = {**result, "timesteps": self.num_timesteps}
            save_npz(layers, self.out/"rl_policy.npz")
            self.model.save(self.out/"ppo_best.zip")
        self.log({"stage": "ppo_validation", "timesteps": self.num_timesteps,
                  "score": result["score"], "failures": result["failures"],
                  "groups": result["groups"], "admissible": allowed, "best": improved})

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.check()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", default=str(HERE/"runs"/"final"))
    p.add_argument("--smoke", action="store_true", help="tiny sizes to check the pipeline")
    p.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4)-2))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--duration", type=float, default=8.0)
    p.add_argument("--dagger-iters", type=int, default=4)
    p.add_argument("--episodes", type=int, default=96, help="episodes per DAgger iteration")
    p.add_argument("--bc-epochs", type=int, default=40)
    p.add_argument("--bc-lr", type=float, default=1e-3)
    p.add_argument("--warmup-steps", type=int, default=200_000)
    p.add_argument("--ppo-steps", type=int, default=3_000_000)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--eval-every", type=int, default=100_000)
    p.add_argument("--skip-ppo", action="store_true", help="stop after behaviour cloning")
    p.add_argument("--from-scratch", action="store_true",
                   help="baseline: no CEM cloning and no critic warm-up; PPO from random weights")
    p.add_argument("--log-std-init", type=float, default=-2.0)
    p.add_argument("--residual", action="store_true",
                   help="stage 2: learn a correction added to the CEM action (no cloning)")
    p.add_argument("--nominal-tolerance", type=float, default=1.03,
                   help="stage 2: a checkpoint counts only if its nominal validation cost is at "
                        "most this multiple of CEM's")
    p.add_argument("--no-delay", action="store_true",
                   help="train and select for the course plant: no actuator delay in training "
                        "episodes or in the validation set")
    p.add_argument("--residual-weight", type=float, default=RESIDUAL_WEIGHT,
                   help="stage 2: training penalty per unit squared correction")
    args = p.parse_args()
    if args.smoke:
        args.duration, args.dagger_iters, args.episodes, args.bc_epochs = 2.0, 2, 4, 3
        args.warmup_steps, args.ppo_steps, args.eval_every = 800, 1600, 800
        args.workers = min(args.workers, 2)
        if args.out == str(HERE/"runs"/"final"):
            args.out = str(HERE/"runs"/"smoke")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out/"config.json").write_text(json.dumps(vars(args), indent=1))
    started = time.time()
    progress = open(out/"progress.jsonl", "a")

    def log(entry):
        entry = {"minutes": round((time.time()-started)/60, 2), **entry}
        progress.write(json.dumps(entry)+"\n")
        progress.flush()
        print(json.dumps(entry), flush=True)

    conditions = validation_conditions(include_delay=not args.no_delay)
    delay = NO_DELAY if args.no_delay else None
    if args.smoke:
        conditions = [conditions[0], conditions[1]]
    pool = mp.get_context("spawn").Pool(args.workers)

    def validate(layers):
        tasks = [{"condition": c, "layers": layers, "duration_s": args.duration,
                  "residual": args.residual} for c in conditions]
        return summarize(pool.map(run_episode, tasks))

    # 0. teacher
    teacher = validate("teacher")
    log({"stage": "teacher_validation", **teacher})

    n_envs = args.workers
    n_steps = int(round(args.duration/0.01))
    model = PPO("MlpPolicy", SubprocVecEnv([EnvFactory(args.duration, args.residual, delay,
                                                      args.residual_weight)]*n_envs,
                                           start_method="spawn"),
                learning_rate=args.lr, n_steps=n_steps, batch_size=max(64, n_steps*n_envs//8),
                n_epochs=5, gamma=0.98, gae_lambda=0.95, clip_range=0.1, ent_coef=0.0,
                vf_coef=0.5, max_grad_norm=0.5, target_kl=0.015, seed=args.seed, device="cpu",
                policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]},
                               "activation_fn": nn.Tanh, "log_std_init": args.log_std_init},
                verbose=0)

    summary = {"teacher_validation": teacher}
    if args.residual:
        # Stage 2: the policy outputs a correction to the CEM action. A zero output layer makes
        # the initial policy exactly CEM, so no cloning is needed.
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()
        nominal_cap = args.nominal_tolerance*teacher["groups"]["nominal"]["cost"]
        (out/"stage2.json").write_text(json.dumps({
            "residual": True, "nominal_tolerance": args.nominal_tolerance,
            "no_delay": args.no_delay, "residual_weight": args.residual_weight,
            "nominal_cost_cap": nominal_cap}, indent=1))
        set_actor_trainable(model.policy, False)
        model.learn(args.warmup_steps, reset_num_timesteps=True)
        set_actor_trainable(model.policy, True)
        log({"stage": "critic_warmup_done", "timesteps": model.num_timesteps})
        callback = ValidationCallback(
            validate, args.eval_every, out, log,
            admissible=lambda r: r["failures"] == 0 and r["groups"]["nominal"]["cost"] <= nominal_cap)
        callback.init_callback(model)
        callback.num_timesteps = callback.last = model.num_timesteps
        callback.best = {**teacher, "timesteps": model.num_timesteps}   # CEM is the bar to beat
        save_npz(export_layers(model.policy), out/"rl_policy.npz")      # zero correction = CEM
        model.save(out/"ppo_best.zip")
        model.learn(args.ppo_steps, callback=callback, reset_num_timesteps=False)
        callback.check(force=True)
        model.save(out/"ppo_final.zip")
        save_npz(export_layers(model.policy), out/"ppo_final_policy.npz")
        summary["best_validation"] = callback.best
        summary["minutes"] = (time.time()-started)/60
        (out/"summary.json").write_text(json.dumps(summary, indent=1))
        log({"stage": "done", "minutes": summary["minutes"]})
        model.env.close()
        pool.close()
        pool.join()
        return
    if args.from_scratch:
        # Baseline: PPO from random weights, same environment, reward, budget and selection.
        callback = ValidationCallback(validate, args.eval_every, out, log)
        callback.init_callback(model)
        callback.check(force=True)                 # score of the random initial policy
        model.learn(args.ppo_steps, callback=callback, reset_num_timesteps=True)
        callback.check(force=True)
        model.save(out/"ppo_final.zip")
        save_npz(export_layers(model.policy), out/"ppo_final_policy.npz")
        summary["best_validation"] = callback.best
        summary["minutes"] = (time.time()-started)/60
        (out/"summary.json").write_text(json.dumps(summary, indent=1))
        log({"stage": "done", "minutes": summary["minutes"]})
        model.env.close()
        pool.close()
        pool.join()
        return

    # 1. DAgger behaviour cloning
    data_obs, data_act = [], []
    layers = None
    for iteration in range(args.dagger_iters):
        beta = 1.0 if iteration == 0 else 0.5**iteration
        tasks = [{"seed": args.seed*1_000_003 + iteration*100_000 + j, "layers": layers,
                  "beta": beta, "action_noise": 0.05, "duration_s": args.duration,
                  "randomize": True, "delay": delay} for j in range(args.episodes)]
        episodes = pool.map(collect_episode, tasks)
        data_obs += [e["obs"] for e in episodes]
        data_act += [e["act"] for e in episodes]
        obs, act = np.concatenate(data_obs), np.concatenate(data_act)
        held = fit_bc(model.policy, obs, act, args.bc_epochs, args.bc_lr, 4096,
                      args.seed+iteration, log)
        layers = export_layers(model.policy)
        result = validate(layers)
        log({"stage": "dagger", "iteration": iteration+1, "beta": beta, "samples": len(obs),
             "holdout_mse": held, "student_failures_in_collection":
             int(sum(e["failed"] for e in episodes)), **result})
    save_npz(layers, out/"bc_policy.npz")
    bc = validate(layers)
    with torch.no_grad():
        model.policy.log_std.fill_(-2.0)

    summary["bc_validation"] = bc
    if not args.skip_ppo:
        # 2. critic warm-up with the actor frozen
        set_actor_trainable(model.policy, False)
        model.learn(args.warmup_steps, reset_num_timesteps=True)
        set_actor_trainable(model.policy, True)
        log({"stage": "critic_warmup_done", "timesteps": model.num_timesteps})
        # 3. PPO fine-tuning
        callback = ValidationCallback(validate, args.eval_every, out, log)
        callback.init_callback(model)
        callback.num_timesteps = callback.last = model.num_timesteps
        callback.best = {**bc, "timesteps": model.num_timesteps}   # BC is the bar to beat
        save_npz(layers, out/"rl_policy.npz")
        model.save(out/"ppo_best.zip")
        model.learn(args.ppo_steps, callback=callback, reset_num_timesteps=False)
        callback.check(force=True)
        model.save(out/"ppo_final.zip")
        save_npz(export_layers(model.policy), out/"ppo_final_policy.npz")
        summary["best_validation"] = callback.best
    else:
        save_npz(layers, out/"rl_policy.npz")
    summary["minutes"] = (time.time()-started)/60
    (out/"summary.json").write_text(json.dumps(summary, indent=1))
    log({"stage": "done", "minutes": summary["minutes"]})
    model.env.close()
    pool.close()
    pool.join()


if __name__ == "__main__":
    main()
