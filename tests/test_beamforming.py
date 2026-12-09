"""Unit and integration tests for the 3D urban Digital Twin and RL beamforming env."""

from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env

from src.beamforming.baselines import NaiveLoSGreedyPolicy, OracleUpperBoundPolicy, RandomBeamPolicy
from src.beamforming.channel_model import BeamCodebook, MmWaveChannelModel, direction_to_az_el
from src.beamforming.city_twin import Box3D, MumbaiCityTwin, ray_intersects_box
from src.beamforming.env import UrbanBeamformingEnv


def test_ray_intersects_box_hit_and_miss() -> None:
    box = Box3D("TestTower", -5.0, 5.0, 10.0, 20.0, 0.0, 30.0)
    hit = ray_intersects_box(np.array([0.0, 0.0, 10.0]), np.array([0.0, 30.0, 10.0]), box)
    assert hit is not None
    assert 0.25 < hit < 0.4

    miss = ray_intersects_box(np.array([15.0, 0.0, 10.0]), np.array([15.0, 30.0, 10.0]), box)
    assert miss is None


def test_upa_array_gain_peaks_at_boresight() -> None:
    channel = MmWaveChannelModel()
    target_az, target_el = np.deg2rad(18.0), np.deg2rad(-18.0)
    aligned = channel.array_gain_linear(target_az, target_el, target_az, target_el)
    misaligned = channel.array_gain_linear(target_az, target_el, np.deg2rad(-42.0), np.deg2rad(-6.0))
    assert aligned > 10.0 * misaligned


def test_los_vs_blocked_attenuation() -> None:
    twin = MumbaiCityTwin(seed=7)
    channel = MmWaveChannelModel()
    # Clear LoS in open street center
    twin.vehicles = []
    twin.ue_position = np.array([0.0, 0.0, 1.6])
    az, el = direction_to_az_el(twin.gnb_position, twin.ue_position)
    b_idx = channel.codebook.nearest_beam_idx(az, el)
    res_los = channel.evaluate_beam(twin, b_idx)
    assert not res_los.los_blocked

    # Move UE directly behind One_BKC_North tower (y=60, x=0)
    twin.ue_position = np.array([0.0, 60.0, 1.6])
    res_nlos = channel.evaluate_beam(twin, b_idx)
    assert res_nlos.los_blocked
    assert "One_BKC_North" in res_nlos.los_blockers
    assert res_los.sinr_db > res_nlos.sinr_db + 10.0


def test_gymnasium_env_compliance_and_determinism() -> None:
    env = UrbanBeamformingEnv(episode_steps=20, stochastic_fading=False)
    check_env(env, skip_render_check=True)

    obs1, _ = env.reset(seed=55)
    obs2, _ = env.reset(seed=55)
    assert np.allclose(obs1, obs2)

    o1, r1, _, _, i1 = env.step(10)
    env.reset(seed=55)
    o2, r2, _, _, i2 = env.step(10)
    assert np.allclose(o1, o2)
    assert np.isclose(r1, r2)
    assert i1["sinr_db"] == i2["sinr_db"]


def test_baselines_produce_valid_actions() -> None:
    env = UrbanBeamformingEnv(episode_steps=10, stochastic_fading=False)
    obs, _ = env.reset(seed=12)
    cb = BeamCodebook()
    for pol in [
        RandomBeamPolicy(cb.num_beams, seed=1),
        NaiveLoSGreedyPolicy(),
        OracleUpperBoundPolicy(),
    ]:
        act = pol.predict(obs, env)
        assert 0 <= act < cb.num_beams
