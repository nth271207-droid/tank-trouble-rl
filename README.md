# Tank Trouble 1v1 RL

Course project for **Introduction to Artificial Intelligence**.

- **Author:** Nguyễn Thanh Hiếu
- **Student ID:** 202516562
- **University:** HUST
- **Live Demo:** https://nth271207-droid.github.io/tank-trouble-rl/
- **Slides (Google Slides):** https://docs.google.com/presentation/d/1kMVBdaY8yyWyVtkL_XyTwsS3DDYuvny_0Eh4RJlL1SA/edit

A browser-playable 1v1 Tank Trouble implementation comparing classical heuristic bots (`RuleBasedBot`, `LaikaBot`) against a Deep Reinforcement Learning agent trained with Behavioral Cloning and Mixed-League PPO. The web app runs locally in TypeScript/Canvas with classic Tank Trouble graphics, procedural Web Audio sound effects, a live AI X-Ray sensor overlay, and an experimental metrics tab.

## Repository Layout

- `shared/config.json` — physics, maze, sensor, and reward constants shared by Python and TypeScript.
- `shared/parity_fixture.json` — 100-step trace verifying Python–TypeScript numerical parity (`< 1e-5`).
- `rl_training/` — 2D swept-collision physics (`Numba @njit`), deterministic `Mulberry32` maze generator with all-pairs BFS, 104-dim ego-centric Gymnasium environment, classical baselines, `pretrain_bc.py`, `train_ppo.py`, `evaluate.py`, and `export_weights.py`.
- `web_app/` — TypeScript + Vite client (`Arena` + `Metrics` views, classic renderer, Web Audio SFX, pure-TypeScript MLP inference, and Vitest parity/audio tests).
- `report_en.docx` / `report_vi.docx` — English and Vietnamese project reports with generated figures in `report_figures/`.
- `presentation_slides.pdf` / `presentation_slides.pptx` — 15-minute presentation slide deck (exported from Google Slides).
- `presentation_script.docx` — 15-minute slide-by-slide handheld speaking script (Vietnamese) with pacing guide and Q&A notes.

## Evaluation Results

Deterministic evaluation across 200 fixed seeds (`0..199`) via `evaluate.py --num-matches 200` (`SK` = self-kill rate):

| Agent / Checkpoint | vs. RandomBot | vs. RuleBasedBot | vs. LaikaBot |
| :--- | :---: | :---: | :---: |
| `RuleBasedBot` (Laika-lite) | 99.0% (SK 0.0%) | 52.5% (SK 5.0%) | — |
| `LaikaBot` (Laika Pro) | 98.5% (SK 0.5%) | 51.0% (SK 2.5%) | 53.0% (SK 7.0%) |
| `RL Easy` (`bot_easy.json`) | 69.0% (SK 22.5%) | 9.0% (SK 26.5%) | 5.5% (SK 27.5%) |
| `RL Medium` (`bot_medium.json`) | 87.0% (SK 2.5%) | 12.0% (SK 5.5%) | 10.5% (SK 4.5%) |
| **`RL Hard` (`bot_hard.json`)** | **99.5% (SK 0.0%)** | **58.0% (SK 3.5%)** | **64.5% (SK 6.5%)** |

## Setup

Python environment (Windows with CUDA 12.4):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install gymnasium numpy numba pytest
```

Web app dependencies (`Node.js >= 20`):

```powershell
cd web_app
npm install
cd ..
```

## Usage

Run the web app locally:

```powershell
cd web_app
npm run dev
```

Controls: `WASD` / Arrow keys to drive, `Space` to fire, `R` for a new maze, `P` to pause, `X` to toggle AI X-Ray, and `M` to mute/unmute sound.

Run tests and production build:

```powershell
# Python unit tests
.\.venv\Scripts\python.exe -m pytest rl_training/tests/ -v

# TypeScript parity & sound tests + static build
cd web_app
npm test
npm run build
```

Train `RL Hard` (win-filtered BC warm-start + 104-dim Mixed-League PPO):

```powershell
.\.venv\Scripts\python.exe rl_training\pretrain_bc.py --expert laika --keep-only-wins --num-samples 160000 --epochs 40 --batch-size 512 --hidden-dims 384,384,192 --output rl_training/checkpoints/bc_laika_104d.pt --device cuda
.\.venv\Scripts\python.exe rl_training\train_ppo.py --init-weights rl_training/checkpoints/bc_laika_104d.pt --opponent-mode mixed --hidden-dims 384,384,192 --num-envs 8 --rollout-steps 512 --batch-size 512 --total-timesteps 2000000 --lr 1.5e-4 --kl-coef 0.015 --kl-coef-end 0.0 --kl-decay-frac 0.30 --device cuda
```

Export weights, regenerate the parity fixture, and evaluate:

```powershell
.\.venv\Scripts\python.exe rl_training\export_weights.py
.\.venv\Scripts\python.exe rl_training\evaluate.py --num-matches 200
.\.venv\Scripts\python.exe rl_training\generate_parity_fixture.py
```

## Deployment

Pushing to `main` triggers `.github/workflows/deploy.yml`, which runs `npm ci`, `npm test`, and `npm run build` in `web_app/` and deploys `web_app/dist` to GitHub Pages.
