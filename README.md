# easyJEPA Studio

Interactive robotics world-model studio for the 6-DOF Hugging Face LeRobot **SO-101** arm, pairing a Next.js + Three.js studio viewport with a local **MuJoCo + PyTorch MPS** `INTACT-JEPA` + `SADL` backend.

![Compare Mode: Vanilla JEPA collapses while INTACT + SADL succeeds](docs/assets/compare-vanilla-vs-sadl.png)

*Side-by-side live MuJoCo + PyTorch MPS comparison on identical randomized spawns: Vanilla JEPA collapses (`Rank H 2.4/128`, `0/1`) while INTACT + SADL preserves representation rank (`Rank H 75.8/128`) and places the cube dead-center (`1/1`).*

## Architecture

```
+-------------------------------------------------------------------+
|  Next.js 15 + Tailwind v4 + shadcn/ui + Three.js (localhost:5173) |
|  - Full-bleed 60fps interpolated 3D SO-101 viewport               |
|  - Holographic ghost arm + tabletop JEPA latent energy heatmap    |
|  - Single Studio & Side-by-Side Compare (Vanilla vs INTACT+SADL)  |
|  - Interactive object drag-and-throw + click-to-move goal pad     |
|  - WebSerial SO-101 hardware bridge + LeRobot JSON export         |
+----------------------------------+--------------------------------+
                                   | HTTP JSON + SSE (127.0.0.1:8765)
+----------------------------------v--------------------------------+
|  Local Python Engine (engine/server.py · MuJoCo + PyTorch MPS)    |
|  - MuJoCo SO-101 6-DOF MJCF rigid-body physics + dual 64x64 cams  |
|  - Dual-cam Spatial Softmax encoder E(o_over, o_wrist, q) -> H128 |
|  - EMA target encoder + 2-stage frozen-BN projector P(H) -> Z128  |
|  - Multi-step forward world model F(z_t, a_t) -> z_{t+1} + energy |
|  - INTACT 4-slot operator -> 8-step action chunks + ensembling    |
|  - Regularizers: SADL (demand-supply) | SIGReg | Vanilla          |
+-------------------------------------------------------------------+
```

## Quickstart

Requires Node.js 20+, `uv`, and Python 3.12 (Apple Silicon MPS, CUDA, or CPU).

```bash
npm install && uv venv --python 3.12 engine/.venv && uv pip install --python engine/.venv/bin/python mujoco torch fastapi uvicorn numpy pillow pydantic
npm run dev
```

Open `http://localhost:5173`. Pre-trained checkpoints in `engine/checkpoints/` load automatically on startup.

## MuJoCo Benchmark (10 Unseen Randomized Episodes)

Evaluated on Apple Silicon MPS (`torch 2.16.0`, `mujoco 4.2.0`, `1,707,561` parameters, `4.63 MB` fp16 checkpoints, wide randomized object spawns; see `engine/checkpoints/benchmark_summary.json`).

| Task | Regularizer | Checkpoint | Eval Success | Rank H (/ 128) | Rank Z (/ 128) | Final Dist | Step Latency |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Pick & Place | `sadl` | `engine/checkpoints/pick_place_sadl.pt` | **10/10 (100%)** | `75.77` | `39.74` | `8.0 mm` | `3.86 ms` |
| Pick & Place | `vanilla` | `engine/checkpoints/pick_place_vanilla.pt` | **0/10 (0%)** | `2.39` | `1.57` | `141.0 mm` | `2.74 ms` |
| Precision Stack | `sadl` | `engine/checkpoints/stack_sadl.pt` | **8/10 (80%)** | `81.83` | `40.64` | `27.3 mm` | `2.67 ms` |
| Contact Push | `sadl` | `engine/checkpoints/push_sadl.pt` | **10/10 (100%)** | `65.42` | `33.54` | `44.8 mm` | `3.07 ms` |

Re-train checkpoints from scratch:

```bash
nice -n 10 engine/.venv/bin/python engine/train_checkpoints.py
```

## Studio Views

### Active Pick & Place (Ghost Imagination Arm + Latent Energy Floor)

![Active Pick & Place with Ghost Arm and Latent Energy Heatmap](docs/assets/pick-active-ghost-heatmap.png)

### JEPA Lab Drawer (128-Dim Effective Rank + Live 64x64 MuJoCo Cameras)

![JEPA Lab Drawer showing Rank H vs Z and MuJoCo Vision Strip](docs/assets/jepa-lab-drawer.png)

### Precision Stack

![MuJoCo Precision Stack Goal Reached](docs/assets/stack-success.png)

## Scripts

- `npm run dev`: Starts the local MuJoCo + PyTorch engine (`127.0.0.1:8765`) and Next.js studio (`localhost:5173`) together.
- `npm run dev:web`: Starts Next.js only (`localhost:5173`).
- `npm run dev:engine`: Starts the Python MuJoCo + PyTorch engine only (`127.0.0.1:8765`).
- `npm run typecheck`: Runs `tsc --noEmit`.
- `npm run build`: Builds the production Next.js bundle.
