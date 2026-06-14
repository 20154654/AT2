# CIFAR-10 PyTorch Training Pipeline

Reproducible training workflow for CIFAR-10 image classification using PyTorch.
Supports single-process (CPU/single-GPU) and multi-GPU distributed training via `torchrun`.
Experiment tracking via Weights & Biases with automatic hyperparameter comparison across two learning rate trials.

---

## Environment Requirements

| Requirement | Version |
|---|---|
| Python | 3.12 (torchvision incompatible with 3.13+) |
| torch | 2.11.0 |
| torchvision | 0.22.0 |
| numpy | 2.4.4 |
| matplotlib | 3.10.8 |
| scikit-learn | 1.8.0 |
| tqdm | 4.67.3 |
| wandb | latest |

---

## Setup — Kaggle

### 1. Create a Kaggle Notebook with GPU

1. Go to [kaggle.com](https://kaggle.com) → **Create** → **New Notebook**
2. Right panel → **Settings** → **Accelerator** → **GPU T4 x2**
3. Open the **Console**: click the **Console** tab at the bottom of the notebook editor (next to the output panel)

### 2. Connect VSCode via Tunnel (optional)

The Kaggle Console is a **Python console** — shell commands need a `!` prefix.
Run these in a **notebook cell** (not the Console):

```python
!curl -Lk 'https://code.visualstudio.com/sha/download?build=stable&os=cli-alpine-x64' -o vscode_cli.tar.gz
!tar -xf vscode_cli.tar.gz
```

Then run the tunnel in a cell (it will print a GitHub auth URL — open it to authorise):

```python
import subprocess, threading
def _tunnel():
    subprocess.run(['./code', 'tunnel', '--accept-server-license-terms', '--name', 'kaggle-gpu'])
threading.Thread(target=_tunnel, daemon=True).start()
```

In local VSCode: **Remote Explorer** → **Tunnels** → connect to `kaggle-gpu`.
Ctrl+Shift+P
### 3. Upload project files

In the Kaggle terminal:

```bash
# Option A — from a git remote
git clone <your-repo-url>
cd DataProcessingAT2

# Option B — Kaggle UI: Add-ons → Upload dataset, then reference /kaggle/input/
```

### 4. Install dependencies

Run in a **notebook cell**:

```python
!pip install torch torchvision numpy matplotlib scikit-learn tqdm wandb
```

Verify GPU is available (notebook cell):

```python
import torch
print(torch.cuda.is_available())       # True
print(torch.cuda.get_device_name(0))   # Tesla T4
```

Expected output:
```
True
Tesla T4
```

---

## Setup — Local (Python 3.12 venv)

```bash
# Create and activate venv with Python 3.12
python3.12 -m venv .venv
source .venv/Scripts/activate        # Windows (Git Bash)
# source .venv/bin/activate           # Linux / macOS

pip install torch torchvision numpy matplotlib scikit-learn tqdm wandb
```

---

## Running the Script

### Single-process (CPU or single GPU)

```bash
python train.py --epochs 3 --batch-size 64 --lr 0.001 --tracker wandb
```

Expected output:
```
===============================
Configurations Loaded successfully!
Targeting Tracker: WANDB | Learning Rate: 0.001
===============================
Reproducibility using seed: 42
09:30:15 | Log file: runs/2026-06-14_09-30-15/train.log
09:30:15 | Detected 1 GPU(s)
09:30:15 | Running in single-process mode. No distributed training will be used.
09:30:15 | Device: cuda:0
09:30:15 | World Size: 1
...
Epoch 1/3: 100%|████████| 782/782 [01:45<00:00, loss=1.823, acc=34.2%]
09:32:05 | End of Epoch 1 Summary: Train Acc: 34.20% | Val Loss: 1.721 | Val Acc: 38.14%
```

### Multi-GPU with torchrun (Kaggle T4 x2)

```bash
bash run_distributed.sh --epochs 3 --batch-size 128 --tracker wandb
```

Expected output:
```
Detected GPUs: 2
Launching with torchrun on 2 GPU(s)...
09:30:15 | Distributed training mode: True
09:30:15 | Initialized distributed process group: rank 0, local_rank 0
```

### Local venv launcher

```bash
bash run_distributed_vEnv.sh --epochs 3 --batch-size 64 --tracker none
```

### Disable W&B tracking

```bash
python train.py --epochs 3 --tracker none
```

---

## CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--epochs` | `2` | Number of training epochs |
| `--batch-size` | `4` | Mini-batch size |
| `--lr` | `0.001` | Base learning rate (script also tests `lr * 10`) |
| `--data` | `./data` | Dataset directory (auto-downloaded if absent) |
| `--output-dir` | `./outputs` | Directory for saved model checkpoints |
| `--tracker` | `wandb` | Experiment tracker: `wandb`, `mlflow`, or `none` |
| `--wandb-key` | *(hardcoded)* | W&B API key override |

Validation errors print a clean usage message:

```bash
$ python train.py --epochs -1
usage: train.py [-h] ...
train.py: error: Invalid --epochs -1: must be a positive integer.
```

---

## Outputs

```
outputs/
  cifar_net.pt                  # final model state_dict
  best_cifar_net.pt             # best checkpoint (by val loss)
  best_cifar10_lr0.001.pt       # W&B trial 1 best model
  best_cifar10_lr0.01.pt        # W&B trial 2 best model
  confusion_matrix.png          # per-class confusion matrix

runs/
  2026-06-14_09-30-15/
    train.log                   # timestamped log for this run
```

---

## Experiment Tracking (W&B)

The script runs **two trials** automatically — `args.lr` and `args.lr * 10` — each logged as a separate W&B run under the `cifar10-pytorch` project. Both runs appear side-by-side in the W&B dashboard for direct comparison.

Logged metrics per epoch:
- `train/loss`, `train/accuracy`
- `val/loss`, `val/accuracy`

Model artifacts uploaded on each new best validation loss.

To view results: [wandb.ai/your-username/cifar10-pytorch](https://wandb.ai)

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'torchvision'`
```bash
pip install torchvision
# If on Python 3.13+, downgrade to Python 3.12 — torchvision is incompatible
```

### `CUDA out of memory`
Reduce batch size:
```bash
python train.py --batch-size 16
```

### `RuntimeError: main thread is not in main loop` (tkinter warnings)
Not a fatal error — caused by matplotlib's TkAgg backend initialising under wandb threads.
Already fixed in this codebase via `matplotlib.use('Agg')`. If it reappears, ensure that line runs before any `import matplotlib.pyplot`.

### W&B login fails or hangs at `wandb.init()`
```bash
# Re-authenticate
wandb login --relogin

# Or pass key directly
python train.py --wandb-key <your-key>

# Or skip tracking entirely
python train.py --tracker none
```

### `torchrun` not found
```bash
pip install torch  # torchrun is bundled with torch >= 1.10
# Then verify:
torchrun --version
```

### Dataset download fails
Ensure `--data` path is writable and you have internet access.
On Kaggle, the dataset can also be added via **Add Data** → search `CIFAR-10`.

### Distributed training not starting on multi-GPU
Check `WORLD_SIZE` is set correctly by `torchrun`. Do not set `--local-rank` manually — it is injected automatically.
