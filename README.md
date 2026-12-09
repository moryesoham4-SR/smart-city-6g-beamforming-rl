# AI-Driven Beamforming & Signal Optimization in Smart Cities

A physics-grounded **5G/6G mmWave (28 GHz) urban beamforming** prototype built with **PyTorch**, **Stable-Baselines3 (PPO & DQN)**, **Gymnasium**, and an interactive **Three.js 3D Urban Digital Twin** inspired by Mumbai's Bandra-Kurla Complex (BKC) street canyon.

## Overview
- **3D Digital Twin (`src/beamforming/city_twin.py`)**: Models concrete/glass skyscrapers, metro piers, and dynamic moving traffic (BEST double-decker buses, freight trucks, taxis) creating realistic Line-of-Sight (LoS) blockages and 3D ray-box occlusions.
- **28 GHz UPA Channel & Multipath Physics (`src/beamforming/channel_model.py`)**: Simulates an 8×8 Uniform Planar Array (64 elements, 36-beam 3D codebook), Free-Space Path Loss, obstacle attenuation, and first-order specular skyscraper facade reflections.
- **Gymnasium Environment (`src/beamforming/env.py`)**: 16-dimensional normalized spatial/RF observation space and multi-objective reward optimizing Gbps throughput, SINR, outage avoidance, and smooth beam steering.
- **Benchmarking (`src/beamforming/train_and_eval.py`)**: Trains PPO and DQN agents and compares them against Random Beam, Naive LoS Greedy, and Physics Oracle baselines across 24 held-out episodes with 95% bootstrap confidence intervals and LoS/NLoS slice analysis.
- **Interactive 3D Visualizer (`web/`)**: Live WebGL Digital Twin with policy switching, volumetric 3D beam lobes, LoS vs. 1-bounce skyscraper reflection rays, SINR timeline comparison, and camera presets.

## Quickstart
```powershell
# 1. Run unit & Gymnasium compliance tests
.\.venv\Scripts\python.exe -m pytest -v

# 2. Train PPO & DQN agents, benchmark, and export 3D replay
.\.venv\Scripts\python.exe -m src.beamforming.train_and_eval

# 3. Serve the 3D Digital Twin Visualizer
.\.venv\Scripts\python.exe -m http.server 8080 --directory web
```
Then open `http://localhost:8080` in your browser.
