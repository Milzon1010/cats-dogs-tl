# 🧱 Project — Cats vs Dogs: Baseline vs Transfer Learning

Quick, reproducible comparison between a **from‑scratch CNN** and **Transfer Learning (MobileNetV2)** on Cats vs Dogs.

## 📦 Structure
```
cats-dogs-tl/
├─ README.md
├─ requirements.txt
├─ data/
│  └─ PetImages/                  # Cat/  Dog/  (optional; see fallback)
├─ src/
│  ├─ data.py                     # loader + tf.data pipeline
│  ├─ aug.py                      # light augmentations
│  ├─ model_baseline.py           # CNN from scratch (with DNN head)
│  ├─ model_tl.py                 # Transfer Learning (MobileNetV2) + DNN head
│  ├─ callbacks.py                # EarlyStopping + util callbacks
│  ├─ train_compare.py            # run 2 experiments + plots + summary
│  └─ utils.py                    # save history, plot helper
└─ outputs/
   ├─ baseline/
   │  ├─ best_model.keras
   │  ├─ history.json
   │  └─ plots/{acc.png,loss.png}
   └─ tl_finetune/
      ├─ best_model.keras
      ├─ history.json
      └─ plots/{acc.png,loss.png}
```

## ⬇️ Data options
- **Preferred (local)**: put images at `data/PetImages/Cat/*.jpg` and `data/PetImages/Dog/*.jpg`.
- **Fallback**: if that folder isn’t found, the script will use **CIFAR‑10** cats & dogs (small and fast).

> Tip: For a quick demo, rely on the fallback or limit the dataset via `--limit-batches 100`.

## ▶️ Quick start
```bash
# 1) Create venv (recommended)
python -m venv .venv && source .venv/bin/activate  # (Linux/Mac)
# Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) (Optional) Place data in data/PetImages/Cat and Dog

# 4) Train both models (fast demo settings)
python -m src.train_compare --epochs 3 --image-size 160 --batch-size 32 --limit-batches 120

# For a fuller run (if you have local PetImages and time):
python -m src.train_compare --epochs 8 --image-size 224 --batch-size 32 --train-last-n 40
```

### Common flags
- `--image-size` (default 160) : resized square input
- `--batch-size` (default 32)
- `--epochs` (default 5)
- `--val-split` (default 0.2)
- `--limit-batches` (default None) : cap number of batches per epoch for quick tests
- `--train-last-n` (default 0) : unfreeze last N layers of MobileNetV2 (TL) for fine‑tuning

## 📝 Outputs
Results are written to `outputs/{baseline, tl_finetune}`:
- `best_model.keras` (best on val)
- `history.json`
- `plots/acc.png`, `plots/loss.png`

## 🔗 Ready‑to‑post LinkedIn caption
Open `post_caption.txt` for a plug‑and‑play caption you can copy into LinkedIn.
