"""Baseline and Oracle beamforming policies for benchmarking RL agents."""

from __future__ import annotations

import numpy as np

from .channel_model import direction_to_az_el
from .env import UrbanBeamformingEnv


class RandomBeamPolicy:
    """Naive uniform random beam selection baseline."""

    def __init__(self, num_beams: int, seed: int = 0) -> None:
        self.num_beams = num_beams
        self.rng = np.random.default_rng(seed)

    def predict(self, obs: np.ndarray, env: UrbanBeamformingEnv) -> int:
        return int(self.rng.integers(0, self.num_beams))


class NaiveLoSGreedyPolicy:
    """Classical geometric LoS tracker: steers directly toward UE coordinates.

    Performs well under clear Line-of-Sight, but suffers severe signal drops
    when skyscrapers or moving buses occlude the direct path.
    """

    def predict(self, obs: np.ndarray, env: UrbanBeamformingEnv) -> int:
        los_az, los_el = direction_to_az_el(env.twin.gnb_position, env.twin.ue_position)
        return env.codebook.nearest_beam_idx(los_az, los_el)


class OracleUpperBoundPolicy:
    """Physics-aware exhaustive search over all codebook beams (upper bound)."""

    def predict(self, obs: np.ndarray, env: UrbanBeamformingEnv) -> int:
        best_idx = 0
        best_sinr = -1e9
        cached_refl = env.channel.find_first_order_reflections(env.twin)
        for b_idx in range(env.codebook.num_beams):
            res = env.channel.evaluate_beam(
                env.twin, b_idx, rng=None, cached_reflections=cached_refl
            )
            if res.sinr_db > best_sinr:
                best_sinr = res.sinr_db
                best_idx = b_idx
        return best_idx
