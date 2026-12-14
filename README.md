# Tank Trouble 1v1 RL (Laptop Edition)

Game **Tank Trouble 1v1** chạy trực tiếp trên trình duyệt (**Vite + TypeScript + HTML5 Canvas 60 FPS**), tích hợp **bot Reinforcement Learning (PPO)** huấn luyện trên **Windows (Ryzen 7 + RTX 4050 CUDA)**, đối chứng khoa học với AI cổ điển (**Rule-Based AI / Laika Pro**) và lớp phủ **AI X-Ray** trực quan phục vụ môn **Introduction to AI**.

---

## 1. Kiến trúc & Đồng bộ Python–TypeScript

- **`shared/config.json`**: Nguồn hằng số duy nhất cho vật lý (`dt = 1/30s`, mê cung `5×5`, `5` đạn/xe, tuổi thọ đạn `7.5s`, miễn nhiễm rời nòng `0.15s`), cảm biến và phần thưởng.
- **`rl_training/`**: Engine mê cung (`Mulberry32` + Randomized DFS + bảng BFS/A*), vật lý 2D gia tốc CPU bằng `Numba @njit`, môi trường Gymnasium `104` chiều ego-centric, pipeline `pretrain_bc.py` & `train_ppo.py`.
- **`web_app/`**: Port toàn bộ `maze.ts`, `physics.ts`, `features.ts`, `mlpInference.ts`, `ruleBot.ts`, `laikaBot.ts` sang TypeScript (`base: './'` để chạy ổn định trên GitHub Pages subpath). Kiểm chứng sai số tọa độ vật lý, vector quan sát và MLP logits `< 1e-5` qua Vitest (`shared/parity_fixture.json`).

---

## 2. Kết quả Thực nghiệm (`evaluate.py --num-matches 200`, seed `0..199`)

| Tác nhân / Checkpoint | vs `RandomBot` | vs `RuleBasedBot` | vs `LaikaBot` |
| :--- | :---: | :---: | :---: |
| `RuleBasedBot` (Laika-lite) | `99.0%` (`SK 0.0%`) | `52.5%` (`SK 5.0%`) | — |
| `LaikaBot` (Laika Pro) | `98.5%` (`SK 0.5%`) | `51.0%` (`SK 2.5%`) | `53.0%` (`SK 7.0%`) |
| `RL Easy` (`bot_easy.json`) | `69.0%` (`SK 22.5%`) | `9.0%` (`SK 26.5%`) | `5.5%` (`SK 27.5%`) |
| `RL Medium` (`bot_medium.json`) | `87.0%` (`SK 2.5%`) | `12.0%` (`SK 5.5%`) | `10.5%` (`SK 4.5%`) |
| **`RL Hard` (`bot_hard.json`)** | **`99.5%` (`SK 0.0%`)** | **`58.0%` (`SK 3.5%`)** | **`64.5%` (`SK 6.5%`)** |

*(Xem biểu đồ Learning Curve, bảng so sánh đầy đủ và tóm tắt phương pháp ngay tại tab **"Báo cáo Thực nghiệm (AI Metrics)"** trên Web App.)*

---

## 3. Cài đặt môi trường trên Windows (PyTorch CUDA + Node.js)

Mở PowerShell tại thư mục gốc dự án:

```powershell
# 1. Tạo và kích hoạt môi trường ảo Python
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài PyTorch bản CUDA 12.4 cho RTX 4050 (không dùng bản CPU mặc định)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Cài các thư viện mô phỏng, tăng tốc CPU và kiểm thử
pip install gymnasium numpy numba pytest

# 4. Kiểm tra CUDA GPU
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

Cài thư viện cho Web App (`Node.js >= 20`):

```powershell
cd web_app
npm install
cd ..
```

---

## 4. Lệnh huấn luyện, đánh giá & xuất model cho Web

### Huấn luyện PPO chuẩn Curriculum & Self-Play trên GPU laptop
```powershell
.\.venv\Scripts\python.exe rl_training\train_ppo.py --device cuda --num-envs 8
```

*(Hoặc chạy quy trình nâng cao 2 bước — BC lọc trận thắng + PPO Mixed League 104 chiều `[384,384,192]`):*
```powershell
.\.venv\Scripts\python.exe rl_training\pretrain_bc.py --expert laika --keep-only-wins --num-samples 160000 --epochs 40 --batch-size 512 --hidden-dims 384,384,192 --output rl_training/checkpoints/bc_laika_104d.pt --device cuda
.\.venv\Scripts\python.exe rl_training\train_ppo.py --init-weights rl_training/checkpoints/bc_laika_104d.pt --opponent-mode mixed --hidden-dims 384,384,192 --num-envs 8 --rollout-steps 512 --batch-size 512 --total-timesteps 2000000 --lr 1.5e-4 --kl-coef 0.015 --kl-coef-end 0.0 --kl-decay-frac 0.30 --device cuda
```

*(Chạy Ablation Study không dùng tia ngắm nảy tường: thêm cờ `--no-bounce-rays`.)*

### Xuất trọng số JSON, tạo fixture Parity & đánh giá 200 trận
```powershell
.\.venv\Scripts\python.exe rl_training\export_weights.py
.\.venv\Scripts\python.exe rl_training\evaluate.py --num-matches 200
.\.venv\Scripts\python.exe rl_training\generate_parity_fixture.py
```

### Chạy kiểm thử toàn dự án
```powershell
# Unit tests Python (Engine + Gym + PPO + Export)
.\.venv\Scripts\python.exe -m pytest rl_training/tests/ -v

# Parity Test (< 1e-5) + Build Web App tĩnh
cd web_app
npm test
npm run build
```

Chạy local preview trên trình duyệt:
```powershell
cd web_app
npm run dev
```

---

## 5. Deploy miễn phí lên GitHub Pages

Workflow [deploy.yml](.github/workflows/deploy.yml) đã được cấu hình sẵn với `web_app/vite.config.ts` (`base: './'`):

1. Push toàn bộ dự án lên nhánh `main` của repository trên GitHub.
2. Vào **Repository → Settings → Pages**.
3. Trong mục **Build and deployment → Source**, chọn **GitHub Actions**.
4. Mỗi lần push lên `main`, GitHub Actions sẽ tự động chạy `npm ci`, `npm test`, `npm run build` trong `web_app/` và deploy `web_app/dist` lên GitHub Pages.
