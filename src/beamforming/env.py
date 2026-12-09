"""Gymnasium environment for 5G/6G AI-driven beamforming in a 3D urban Digital Twin."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .channel_model import BeamCodebook, ChannelResult, MmWaveChannelModel, direction_to_az_el
from .city_twin import MumbaiCityTwin


class UrbanBeamformingEnv(gym.Env):
    """RL environment where a gNB steers a 3D phased-array beam toward a moving UE.

    The agent observes UE kinematics, LoS occlusion status, nearest moving obstacle
    kinematics, and previous beam telemetry, and selects a 3D beam from the UPA codebook.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(
        self,
        episode_steps: int = 120,
        dt: float = 0.25,
        seed: int = 42,
        stochastic_fading: bool = True,
    ) -> None:
        super().__init__()
        self.episode_steps = int(episode_steps)
        self.dt = float(dt)
        self._base_seed = int(seed)
        self.stochastic_fading = stochastic_fading

        self.twin = MumbaiCityTwin(dt=self.dt, seed=self._base_seed)
        self.codebook = BeamCodebook()
        self.channel = MmWaveChannelModel(codebook=self.codebook)

        self.action_space = spaces.Discrete(self.codebook.num_beams)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(19,),
            dtype=np.float32,
        )

        self._rng = np.random.default_rng(self._base_seed)
        self._prev_beam_idx: int = self.codebook.num_beams // 2
        self._prev_sinr_db: float = 10.0
        self._step_idx: int = 0

    def _get_obs(self) -> np.ndarray:
        ue = self.twin.ue_position
        vel = self.twin.ue_velocity
        los_az, los_el = direction_to_az_el(self.twin.gnb_position, ue)
        los_blocked, _, _ = self.twin.trace_segment(self.twin.gnb_position, ue)
        clearance, v_rel, v_vel = self.twin.nearest_vehicle_clearance()
        prev_az_deg, prev_el_deg = self.codebook.get_angles_deg(self._prev_beam_idx)

        # Digital Twin multipath candidate: strongest clear 1-bounce skyscraper reflection angle
        refl_paths = [
            rp for rp in self.channel.find_first_order_reflections(self.twin) if rp.is_clear
        ]
        if refl_paths:
            best_rp = min(refl_paths, key=lambda p: p.total_distance_m)
            refl_az_norm = float(np.clip(np.rad2deg(best_rp.departure_az_rad) / 90.0, -1.0, 1.0))
            refl_el_norm = float(np.clip(np.rad2deg(best_rp.departure_el_rad) / 45.0, -1.0, 1.0))
            has_refl = 1.0
        else:
            refl_az_norm = 0.0
            refl_el_norm = 0.0
            has_refl = -1.0

        obs = np.array(
            [
                np.clip(ue[0] / 75.0, -1.0, 1.0),
                np.clip(ue[1] / 65.0, -1.0, 1.0),
                np.clip(ue[2] / 30.0, -1.0, 1.0),
                np.clip(vel[0] / 12.0, -1.0, 1.0),
                np.clip(vel[1] / 12.0, -1.0, 1.0),
                np.clip(np.rad2deg(los_az) / 90.0, -1.0, 1.0),
                np.clip(np.rad2deg(los_el) / 45.0, -1.0, 1.0),
                1.0 if los_blocked else -1.0,
                float(np.tanh(clearance / 8.0)),
                np.clip(v_rel[0] / 30.0, -1.0, 1.0),
                np.clip(v_rel[1] / 30.0, -1.0, 1.0),
                np.clip(v_vel[0] / 15.0, -1.0, 1.0),
                np.clip(v_vel[1] / 15.0, -1.0, 1.0),
                np.clip(prev_az_deg / 90.0, -1.0, 1.0),
                np.clip(prev_el_deg / 45.0, -1.0, 1.0),
                np.clip(self._prev_sinr_db / 30.0, -1.0, 1.0),
                refl_az_norm,
                refl_el_norm,
                has_refl,
            ],
            dtype=np.float32,
        )
        return obs

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.twin.reset(seed=seed)
        else:
            next_seed = int(self._rng.integers(0, 2**31 - 1))
            self.twin.reset(seed=next_seed)

        self._step_idx = 0
        los_az, los_el = direction_to_az_el(self.twin.gnb_position, self.twin.ue_position)
        self._prev_beam_idx = self.codebook.nearest_beam_idx(los_az, los_el)
        init_res = self.channel.evaluate_beam(self.twin, self._prev_beam_idx, rng=None)
        self._prev_sinr_db = init_res.sinr_db

        return self._get_obs(), {"step": 0}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        beam_idx = int(action)
        fading_rng = self._rng if self.stochastic_fading else None
        result: ChannelResult = self.channel.evaluate_beam(self.twin, beam_idx, rng=fading_rng)

        prev_az, prev_el = self.codebook.get_angles_deg(self._prev_beam_idx)
        cur_az, cur_el = self.codebook.get_angles_deg(beam_idx)
        angular_jump = float(np.hypot(cur_az - prev_az, cur_el - prev_el))

        # Multi-objective reward: maximize Gbps throughput & SINR, penalize outages & jitter
        throughput_term = result.throughput_gbps / 3.0
        sinr_term = float(np.clip(result.sinr_db / 30.0, -0.8, 1.2))
        outage_term = -0.80 if result.sinr_db < 0.0 else 0.15
        jitter_penalty = 0.03 * (angular_jump / 180.0)
        reward = float(throughput_term + 0.55 * sinr_term + outage_term - jitter_penalty)

        # Snapshot current step geometry before advancing digital twin
        info: Dict[str, Any] = {
            "step": self._step_idx,
            "ue_position": self.twin.ue_position.tolist(),
            "ue_velocity": self.twin.ue_velocity.tolist(),
            "vehicles": [
                {
                    "id": v.vehicle_id,
                    "kind": v.kind,
                    "position": v.position.tolist(),
                    "dimensions": v.dimensions.tolist(),
                }
                for v in self.twin.vehicles
            ],
            "beam_idx": result.beam_idx,
            "beam_az_deg": result.beam_az_deg,
            "beam_el_deg": result.beam_el_deg,
            "rx_power_dbm": result.rx_power_dbm,
            "sinr_db": result.sinr_db,
            "throughput_gbps": result.throughput_gbps,
            "array_gain_dbi": result.array_gain_dbi,
            "los_blocked": result.los_blocked,
            "los_blockers": result.los_blockers,
            "active_mode": result.active_mode,
            "beam_switched": beam_idx != self._prev_beam_idx,
            "reflection_point": (
                result.best_reflection_point.tolist()
                if result.best_reflection_point is not None
                else None
            ),
            "reflection_building": result.best_reflection_building,
        }

        self._prev_beam_idx = beam_idx
        self._prev_sinr_db = result.sinr_db
        self._step_idx += 1

        # Advance city traffic & UE for next step
        self.twin.step()
        truncated = self._step_idx >= self.episode_steps
        terminated = False

        return self._get_obs(), reward, terminated, truncated, info
