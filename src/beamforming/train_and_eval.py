"""Train PPO & DQN beamforming agents, benchmark against baselines, and export 3D replay."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from .baselines import NaiveLoSGreedyPolicy, OracleUpperBoundPolicy, RandomBeamPolicy
from .env import UrbanBeamformingEnv


class EpisodeMetricsCallback(BaseCallback):
    """Track episode rewards and lengths during Stable-Baselines3 training."""

    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: List[float] = []
        self.timesteps: List[int] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_rewards.append(float(info["episode"]["r"]))
                self.timesteps.append(int(self.num_timesteps))
        return True


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 123,
) -> Tuple[float, float, float]:
    """Compute mean and (low, high) 95% bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return mean_val, lo, hi


def evaluate_policy(
    name: str,
    predict_fn: Callable[[np.ndarray, UrbanBeamformingEnv], int],
    eval_seeds: List[int],
    episode_steps: int = 120,
) -> Dict[str, Any]:
    """Run deterministic policy evaluation across fixed held-out urban scenarios."""
    env = UrbanBeamformingEnv(episode_steps=episode_steps, stochastic_fading=False)

    ep_sinr_means: List[float] = []
    ep_tput_means: List[float] = []
    all_sinr: List[float] = []
    all_tput: List[float] = []
    nlos_sinr: List[float] = []
    nlos_tput: List[float] = []
    los_sinr: List[float] = []
    los_tput: List[float] = []
    outage_count = 0
    total_steps = 0
    switch_count = 0
    reflection_hits = 0
    nlos_steps = 0
    inference_times_ms: List[float] = []

    for ep_seed in eval_seeds:
        obs, _ = env.reset(seed=ep_seed)
        done = False
        ep_sinr = []
        ep_tput = []
        while not done:
            t0 = time.perf_counter()
            action = int(predict_fn(obs, env))
            inference_times_ms.append((time.perf_counter() - t0) * 1000.0)

            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            sinr = float(info["sinr_db"])
            tput = float(info["throughput_gbps"])
            blocked = bool(info["los_blocked"])

            ep_sinr.append(sinr)
            ep_tput.append(tput)
            all_sinr.append(sinr)
            all_tput.append(tput)
            total_steps += 1
            if sinr < 0.0:
                outage_count += 1
            if info["beam_switched"]:
                switch_count += 1
            if blocked:
                nlos_steps += 1
                nlos_sinr.append(sinr)
                nlos_tput.append(tput)
                if info["active_mode"] == "NLoS-Reflection":
                    reflection_hits += 1
            else:
                los_sinr.append(sinr)
                los_tput.append(tput)

        ep_sinr_means.append(float(np.mean(ep_sinr)))
        ep_tput_means.append(float(np.mean(ep_tput)))

    sinr_mean, sinr_lo, sinr_hi = bootstrap_ci(np.array(ep_sinr_means))
    tput_mean, tput_lo, tput_hi = bootstrap_ci(np.array(ep_tput_means))
    nlos_tput_mean, nlos_tput_lo, nlos_tput_hi = bootstrap_ci(np.array(nlos_tput))
    nlos_sinr_mean, _, _ = bootstrap_ci(np.array(nlos_sinr))
    los_tput_mean, _, _ = bootstrap_ci(np.array(los_tput))

    return {
        "policy": name,
        "episodes": len(eval_seeds),
        "total_steps": total_steps,
        "sinr_db_mean": round(sinr_mean, 3),
        "sinr_db_ci95": [round(sinr_lo, 3), round(sinr_hi, 3)],
        "throughput_gbps_mean": round(tput_mean, 4),
        "throughput_gbps_ci95": [round(tput_lo, 4), round(tput_hi, 4)],
        "outage_rate_pct": round(100.0 * outage_count / max(total_steps, 1), 2),
        "beam_switch_rate_pct": round(100.0 * switch_count / max(total_steps, 1), 2),
        "los_slice_throughput_gbps": round(los_tput_mean, 4),
        "nlos_slice_steps": nlos_steps,
        "nlos_slice_sinr_db": round(nlos_sinr_mean, 3),
        "nlos_slice_throughput_gbps": round(nlos_tput_mean, 4),
        "nlos_slice_throughput_ci95": [round(nlos_tput_lo, 4), round(nlos_tput_hi, 4)],
        "nlos_reflection_recovery_pct": round(100.0 * reflection_hits / max(nlos_steps, 1), 2),
        "inference_latency_ms": round(float(np.mean(inference_times_ms)), 4),
    }


def record_scenario_replay(
    scenario_name: str,
    scenario_seed: int,
    policies: Dict[str, Callable[[np.ndarray, UrbanBeamformingEnv], int]],
    episode_steps: int = 120,
) -> Dict[str, Any]:
    """Record synchronized 3D step-by-step replay across all policies for one scenario."""
    per_policy_steps: Dict[str, List[Dict[str, Any]]] = {}
    shared_timeline: List[Dict[str, Any]] = []

    for idx, (policy_name, predict_fn) in enumerate(policies.items()):
        env = UrbanBeamformingEnv(episode_steps=episode_steps, stochastic_fading=False)
        obs, _ = env.reset(seed=scenario_seed)
        done = False
        steps_list: List[Dict[str, Any]] = []

        while not done:
            action = int(predict_fn(obs, env))
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if idx == 0:
                shared_timeline.append(
                    {
                        "step": info["step"],
                        "ue_position": [round(x, 3) for x in info["ue_position"]],
                        "ue_velocity": [round(x, 3) for x in info["ue_velocity"]],
                        "vehicles": [
                            {
                                "id": v["id"],
                                "kind": v["kind"],
                                "position": [round(x, 3) for x in v["position"]],
                                "dimensions": [round(x, 3) for x in v["dimensions"]],
                            }
                            for v in info["vehicles"]
                        ],
                        "los_blocked": info["los_blocked"],
                        "los_blockers": info["los_blockers"],
                    }
                )

            steps_list.append(
                {
                    "beam_idx": info["beam_idx"],
                    "beam_az_deg": round(float(info["beam_az_deg"]), 2),
                    "beam_el_deg": round(float(info["beam_el_deg"]), 2),
                    "sinr_db": round(float(info["sinr_db"]), 2),
                    "throughput_gbps": round(float(info["throughput_gbps"]), 3),
                    "rx_power_dbm": round(float(info["rx_power_dbm"]), 2),
                    "active_mode": info["active_mode"],
                    "reflection_point": (
                        [round(x, 3) for x in info["reflection_point"]]
                        if info["reflection_point"] is not None
                        else None
                    ),
                    "reflection_building": info["reflection_building"],
                }
            )
        per_policy_steps[policy_name] = steps_list

    return {
        "name": scenario_name,
        "seed": scenario_seed,
        "dt": 0.25,
        "num_steps": episode_steps,
        "timeline": shared_timeline,
        "policies": per_policy_steps,
    }


def save_plots(
    figures_dir: Path,
    ppo_cb: EpisodeMetricsCallback,
    dqn_cb: EpisodeMetricsCallback,
    results: List[Dict[str, Any]],
) -> None:
    """Generate publication-quality diagnostic & benchmark figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-darkgrid")

    # 1. Training learning curves
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    for label, cb, color in [
        ("PPO (Actor-Critic)", ppo_cb, "#2563eb"),
        ("DQN (Experience Replay)", dqn_cb, "#10b981"),
    ]:
        if cb.episode_rewards:
            xs = np.array(cb.timesteps) / 1000.0
            ys = np.array(cb.episode_rewards)
            win = min(15, max(1, len(ys) // 6))
            kernel = np.ones(win) / win
            smooth = np.convolve(ys, kernel, mode="valid")
            ax.plot(xs, ys, alpha=0.18, color=color)
            ax.plot(xs[win - 1 :], smooth, label=label, color=color, linewidth=2.3)

    ax.set_title("RL Agent Training Convergence (Mumbai 3D Urban Canyon)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Environment Timesteps (Thousands)")
    ax.set_ylabel("Episode Cumulative Reward")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "training_curves.png")
    plt.close(fig)

    # 2. Overall Policy Comparison (Throughput + 95% CI & Outage Rate)
    names = [r["policy"] for r in results]
    tputs = [r["throughput_gbps_mean"] for r in results]
    ci_lo = [r["throughput_gbps_mean"] - r["throughput_gbps_ci95"][0] for r in results]
    ci_hi = [r["throughput_gbps_ci95"][1] - r["throughput_gbps_mean"] for r in results]
    outages = [r["outage_rate_pct"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    colors = ["#94a3b8", "#f59e0b", "#10b981", "#2563eb", "#6366f1"][: len(names)]
    x = np.arange(len(names))

    ax1.bar(x, tputs, yerr=[ci_lo, ci_hi], capsize=5, color=colors, edgecolor="#1e293b", linewidth=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha="right")
    ax1.set_ylabel("Mean Throughput (Gbps)")
    ax1.set_title("Overall 28 GHz Throughput (95% Bootstrap CI)", fontweight="bold")

    ax2.bar(x, outages, color=colors, edgecolor="#1e293b", linewidth=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15, ha="right")
    ax2.set_ylabel("Outage Rate (% steps SINR < 0 dB)")
    ax2.set_title("Signal Outage Rate (Lower is Better)", fontweight="bold")

    fig.tight_layout()
    fig.savefig(figures_dir / "policy_comparison.png")
    plt.close(fig)

    # 3. Slice-Based Error Analysis: Clear LoS vs Obstructed NLoS
    los_vals = [r["los_slice_throughput_gbps"] for r in results]
    nlos_vals = [r["nlos_slice_throughput_gbps"] for r in results]
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    ax.bar(x - w / 2, los_vals, width=w, label="Clear Line-of-Sight (LoS)", color="#38bdf8")
    ax.bar(x + w / 2, nlos_vals, width=w, label="Obstructed / NLoS (Buildings & Buses)", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylabel("Mean Throughput (Gbps)")
    ax.set_title("Slice Analysis: LoS vs. Urban Blockage Recovery", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "nlos_slice_analysis.png")
    plt.close(fig)


def main(
    project_root: Path | None = None,
    ppo_timesteps: int = 40_000,
    dqn_timesteps: int = 40_000,
) -> Dict[str, Any]:
    root = project_root or Path(__file__).resolve().parents[2]
    artifacts_dir = root / "artifacts"
    models_dir = artifacts_dir / "models"
    figures_dir = artifacts_dir / "figures"
    web_data_dir = root / "web" / "data"
    models_dir.mkdir(parents=True, exist_ok=True)
    web_data_dir.mkdir(parents=True, exist_ok=True)

    # Train PPO
    print(f"[1/4] Training PPO agent for {ppo_timesteps:,} timesteps...", flush=True)
    ppo_env = Monitor(UrbanBeamformingEnv(episode_steps=120, seed=101))
    ppo_cb = EpisodeMetricsCallback()
    t0 = time.perf_counter()
    ppo_model = PPO(
        "MlpPolicy",
        ppo_env,
        learning_rate=5e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=6,
        gamma=0.98,
        gae_lambda=0.95,
        ent_coef=0.008,
        policy_kwargs={"net_arch": [96, 96]},
        seed=101,
        verbose=0,
    )
    ppo_model.learn(total_timesteps=ppo_timesteps, callback=ppo_cb)
    ppo_train_s = time.perf_counter() - t0
    ppo_path = models_dir / "ppo_beamformer.zip"
    ppo_model.save(str(ppo_path))
    print(f"      PPO training finished in {ppo_train_s:.1f}s", flush=True)

    # Train DQN
    print(f"[2/4] Training DQN agent for {dqn_timesteps:,} timesteps...", flush=True)
    dqn_env = Monitor(UrbanBeamformingEnv(episode_steps=120, seed=202))
    dqn_cb = EpisodeMetricsCallback()
    t0 = time.perf_counter()
    dqn_model = DQN(
        "MlpPolicy",
        dqn_env,
        learning_rate=3.5e-4,
        buffer_size=30_000,
        learning_starts=1_500,
        batch_size=128,
        gamma=0.98,
        train_freq=16,
        gradient_steps=2,
        target_update_interval=400,
        exploration_fraction=0.45,
        exploration_final_eps=0.03,
        policy_kwargs={"net_arch": [96, 96]},
        seed=202,
        verbose=0,
    )
    dqn_model.learn(total_timesteps=dqn_timesteps, callback=dqn_cb)
    dqn_train_s = time.perf_counter() - t0
    dqn_path = models_dir / "dqn_beamformer.zip"
    dqn_model.save(str(dqn_path))
    print(f"      DQN training finished in {dqn_train_s:.1f}s", flush=True)

    # Held-out evaluation across 16 diverse urban seeds (separate from training seeds)
    print("[3/4] Running held-out benchmark evaluation (16 episodes x 120 steps)...", flush=True)
    eval_seeds = [1000 + i * 17 for i in range(16)]

    random_pol = RandomBeamPolicy(num_beams=36, seed=999)
    naive_pol = NaiveLoSGreedyPolicy()
    oracle_pol = OracleUpperBoundPolicy()

    policy_callables: Dict[str, Callable[[np.ndarray, UrbanBeamformingEnv], int]] = {
        "Random Beam": lambda obs, env: random_pol.predict(obs, env),
        "Naive LoS Greedy": lambda obs, env: naive_pol.predict(obs, env),
        "DQN (PyTorch)": lambda obs, env: int(dqn_model.predict(obs, deterministic=True)[0]),
        "PPO (PyTorch)": lambda obs, env: int(ppo_model.predict(obs, deterministic=True)[0]),
        "Physics Oracle": lambda obs, env: oracle_pol.predict(obs, env),
    }

    eval_results: List[Dict[str, Any]] = []
    for pname, pfn in policy_callables.items():
        res = evaluate_policy(pname, pfn, eval_seeds=eval_seeds, episode_steps=120)
        if pname == "PPO (PyTorch)":
            res["training_time_s"] = round(ppo_train_s, 2)
            res["model_size_kb"] = round(os.path.getsize(ppo_path) / 1024.0, 1)
        elif pname == "DQN (PyTorch)":
            res["training_time_s"] = round(dqn_train_s, 2)
            res["model_size_kb"] = round(os.path.getsize(dqn_path) / 1024.0, 1)
        eval_results.append(res)
        print(
            f"      {pname:18s} | SINR: {res['sinr_db_mean']:6.2f} dB | "
            f"Tput: {res['throughput_gbps_mean']:.3f} Gbps | "
            f"NLoS Tput: {res['nlos_slice_throughput_gbps']:.3f} Gbps | "
            f"Outage: {res['outage_rate_pct']:5.2f}%"
        )

    save_plots(figures_dir, ppo_cb, dqn_cb, eval_results)

    summary = {
        "environment": {
            "carrier_freq_ghz": 28.0,
            "bandwidth_mhz": 400.0,
            "array_config": "8x8 UPA (64 elements)",
            "codebook_size": 36,
            "eval_episodes": len(eval_seeds),
            "steps_per_episode": 120,
        },
        "results": eval_results,
    }
    with open(artifacts_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Export curated 3D WebGL Digital Twin scenarios
    print("[4/4] Exporting 3D Digital Twin WebGL replay scenarios...")
    base_env = UrbanBeamformingEnv(episode_steps=120, stochastic_fading=False)
    replay_policies = {
        "PPO (PyTorch)": policy_callables["PPO (PyTorch)"],
        "DQN (PyTorch)": policy_callables["DQN (PyTorch)"],
        "Naive LoS Greedy": policy_callables["Naive LoS Greedy"],
        "Physics Oracle": policy_callables["Physics Oracle"],
    }

    # Find 3 held-out seeds covering diverse blockage dynamics (high NLoS mix)
    candidate_seeds = [1000 + i * 17 for i in range(12)]
    scenarios = []
    # Pick 3 scenarios with meaningful blockage events
    scored_seeds = []
    for s in candidate_seeds:
        base_env.reset(seed=s)
        blk_steps = 0
        for _ in range(120):
            blk, _, _ = base_env.twin.trace_segment(base_env.twin.gnb_position, base_env.twin.ue_position)
            if blk:
                blk_steps += 1
            base_env.twin.step()
        scored_seeds.append((blk_steps, s))
    scored_seeds.sort(reverse=True)
    chosen_seeds = [scored_seeds[0][1], scored_seeds[len(scored_seeds) // 3][1], scored_seeds[len(scored_seeds) // 2][1]]
    scenario_titles = [
        "BKC Heavy Blockage & Skyscraper Bounce",
        "Arterial Traffic & Metro Pier Shadowing",
        "Cross-Corridor Commuter Transition",
    ]
    for title, s_seed in zip(scenario_titles, chosen_seeds):
        scenarios.append(record_scenario_replay(title, s_seed, replay_policies, episode_steps=120))

    replay_payload = {
        "scene": base_env.twin.to_static_scene_dict(),
        "codebook": {
            "beams_deg": base_env.codebook.beams_deg,
            "azimuth_deg": list(base_env.codebook.azimuth_deg),
            "elevation_deg": list(base_env.codebook.elevation_deg),
        },
        "benchmark_summary": eval_results,
        "scenarios": scenarios,
    }
    with open(web_data_dir / "simulation_replay.json", "w", encoding="utf-8") as f:
        json.dump(replay_payload, f)

    print("Done! Artifacts written to artifacts/ and web/data/simulation_replay.json")
    return summary


if __name__ == "__main__":
    main()
