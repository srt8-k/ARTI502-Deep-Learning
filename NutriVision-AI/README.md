# NutriVision AI V3

A university deep-learning application that scans a meal photo and estimates total energy (kcal) and portion mass (g). The ARTI502 requirements are implemented by a ConvNeXt CNN trained on Food-101, an image-feature regression model trained on Nutrition5k, and a working React scanner backed by FastAPI.

## How a scan works

1. React uploads a JPEG or PNG to `POST /predict`. In V2 mode, ConvNeXt produces Food-101 predictions and the food-presence head checks its visual features. When the detector rejects an image, the API skips nutrition inference and returns null for both estimates.
2. For food images, a fine-tuned DINOv2 classifier supplies a second Food-101 ranking and a 768-dimensional visual representation. The deployed Nutrition MLP uses standardized features to predict whole-image calories and grams automatically. No scale reading or manual portion entry is required.
3. Optional SigLIP2 supplies regional dish and ingredient suggestions. The UI distinguishes provisional names from user selections. `POST /feedback` records a corrected name and confirmed ingredients in local SQLite. Corrections do not recalculate nutrition or retrain the models.

## Run on Windows

**Use the V3 submission branch**, not the repository's default `main` branch. On a new computer, open PowerShell and run:

```powershell
git clone --branch nutrivision-v3-release --single-branch https://github.com/srt8-k/ARTI502-Deep-Learning.git
cd ARTI502-Deep-Learning\NutriVision-AI
```

If you already cloned the repository, switch to `nutrivision-v3-release` and pull the latest commit before following the instructions below.

Use Python 3.11+ (CI validated with Python 3.11) and Node.js 22 LTS with npm. The Python requirements cover PyTorch, torchvision, timm, Pillow, FastAPI, Uvicorn, multipart uploads and optional SigLIP2 support via Transformers. The frontend lockfile covers React, TypeScript, Vite, Tailwind and Vitest.

**Get the model weights.** Download [NutriVision-models-v3.zip from the official V3 release](https://github.com/srt8-k/ARTI502-Deep-Learning/releases/download/v3.0-submission/NutriVision-models-v3.zip) (approximately 616 MiB). Extract its four `.pth` files **directly into** `NutriVision-AI/models/` (not into another nested folder). The release archive is a separate download; a normal Git clone and GitHub's generated source-code ZIP do not include the model weights.

| Release archive | Value |
|---|---|
| [Release page](https://github.com/srt8-k/ARTI502-Deep-Learning/releases/tag/v3.0-submission) | `v3.0-submission` |
| SHA-256 of ZIP | `3bd6c7012a6898189dec7c68c3d77e0d78cbf2f931552fe312e96c584a19df6f` |

On Windows, if the archive was downloaded into Downloads, you can extract it from the `NutriVision-AI` directory using:

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\NutriVision-models-v3.zip" -DestinationPath .\models -Force
Get-ChildItem .\models\*.pth | Select-Object Name, Length
```

Use the actual ZIP path if you saved it elsewhere. These exact checkpoint names are required:

| File | Role |
|---|---|
| `convnext_stage3_best.pth` | ConvNeXt Food-101 classifier |
| `food_presence_head_v2.pth` | Matching binary detector head |
| `dinov2_last4_best.pth` | Food-101 classifier and nutrition feature extractor |
| `nutrition_mlp_best.pth` | Released six-output nutrition regression head and normalization |

**Terminal 1 — API.** Continue in the `NutriVision-AI` directory opened above:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
$env:NUTRIVISION_MODEL_DIR = (Resolve-Path .\models).Path
$env:NUTRIVISION_FOOD_PRESENCE_MODE = "v2"
$env:NUTRIVISION_OPEN_VOCAB = "0"
.\.venv\Scripts\python.exe -m uvicorn backend.nutrivision_api:app --host 127.0.0.1 --port 8000
```

Set the model directory to any folder containing the four extracted release checkpoints if using another location. The explicit `v2` setting enables the CNN and food gate for the demo. The source defaults to detection off. The commands use CPU or available CUDA and disable optional external model downloads. To enable regional suggestions, set `NUTRIVISION_OPEN_VOCAB=1` in the API shell and restart it; the first run needs access to the Hugging Face model or its local cache.

To enable the optional calorie calibration fitted on the original validation split, set `$env:NUTRIVISION_CALORIE_CALIBRATION = "1"` before starting the API. It changes only kcal; the portion mass and all checkpoints remain unchanged. Set it to `"0"` (the default) and restart to restore the original prediction. On the previously evaluated 507-dish Nutrition5k cohort, calorie MAE was 64.99 kcal before calibration and 62.95 kcal after calibration; for 59 dishes with at least 500 measured kcal, MAE was 214.12 and 189.53 kcal respectively. These are historical comparisons, not a fresh external validation or proof of improved accuracy for individual meals.

**Terminal 2 — scanner.** Open a second PowerShell terminal in the `NutriVision-AI` directory:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open [the scanner](http://127.0.0.1:5173/#scanner). Vite forwards requests to the API on port 8000. Check [API health](http://127.0.0.1:8000/health) for `ready` and `v2`. The [interactive API docs](http://127.0.0.1:8000/docs) accept direct image uploads.

## Verify the demo

Upload a meal, select **Analyze photo**, and check its name, kcal and grams. Open **Correct This Result** and save a food-name correction. Try an empty plate and check that a no-food decision suppresses both numbers. Uploads are limited to 10 MB and 20 million pixels. Uploaded photos are not stored in the feedback database.

Run these checks from `NutriVision-AI` after installing both dependency sets:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
cd frontend
npm.cmd test
npm.cmd run typecheck
npm.cmd run build
```

The repeatability integration test skips when the release checkpoints or the local pilot pizza photo are absent. Passing the other automated tests does not prove that the four checkpoints load and produce correct results on a fresh computer. The scanner itself accepts your own photos.

## Measured results and limits

Historical held-out Food-101 top-1 accuracy was 92.08% for ConvNeXt and 95.03% for DINOv2. A paired evaluation on 507 Nutrition5k dishes measured **64.96 kcal MAE and 38.36 g mass MAE** for the release MLP. An experimental density head reached 60.98 kcal and 40.56 g, improving energy error while worsening mass error. The application retains the release MLP.

A single photo does not establish physical scale or reveal the recipe. The six-photo pilot tested recognition and food rejection; it had no measured nutritional ground truth. Regional dish suggestions can be wrong. See the [historical benchmarks](docs/evaluation_results.md) and [pilot evaluation](docs/real_world_evaluation_v3.md).

## Training source

The original training workflow is documented at **[training/README.md](training/README.md)**. Open the model-specific files if the course examiner wants to review how the saved models were developed:

| Component | Training source |
|---|---|
| ConvNeXt Food-101 CNN | [ConvNeXt_Food101_Training.ipynb](training/ConvNeXt_Food101_Training.ipynb) |
| DINOv2 Food-101 classifier | [DINOv2_Food101_Training.ipynb](training/DINOv2_Food101_Training.ipynb) |
| Nutrition5k regression MLP | [Nutrition_MLP_Training.ipynb](training/Nutrition_MLP_Training.ipynb) |
| Food Presence V2 | [FoodPresence_V2_Training_Source.py](training/FoodPresence_V2_Training_Source.py) |
| Full chronological project experiments | [Original_NutriVision_Research.ipynb](training/Original_NutriVision_Research.ipynb) |

These are **source records**, not a guarantee that all cells run in order in a fresh environment. The V2 script also relies on an earlier V1 food-presence head and additional external datasets. See the training README for exact prerequisites, preserved cell provenance and honest reproducibility limits. **No training is required to run the application:** download the four release checkpoints instead.

## Data and pretrained model references

NutriVision fine-tunes or uses pretrained vision backbones; it does not claim to have invented these architectures. Dataset sources and foundational model references:

- [Food-101 (ETH Zürich)](https://huggingface.co/datasets/ethz/food101) — 101-class food recognition dataset.
- [Nutrition5k (Google Research)](https://github.com/google-research-datasets/Nutrition5k) — measured food nutrition and mass data.
- [ConvNeXt](https://github.com/facebookresearch/ConvNeXt) and [DINOv2](https://github.com/facebookresearch/dinov2) — image feature extractors.
- [timm](https://github.com/huggingface/pytorch-image-models) — vision model implementation used at inference.
- [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-256) — optional zero-shot suggestions.

The [training source directory](training/README.md) includes original Food-101 backbone and Nutrition MLP training cells extracted from the original Colab research notebook, plus the separate Food Presence V2 development script. The outputs and private datasets are excluded. Results in the evaluation notes are reported from prior experiments; GitHub CI checks notebook structure and application tests **without** re-running the full training or independently reproducing historical benchmark numbers.

## Repository guide

| Directory | Contents |
|---|---|
| `backend/`, `frontend/` | FastAPI inference and feedback; React scanner and frontend tests |
| `models/` | Instructions for the downloadable release checkpoints |
| `tests/` | Backend, feedback and regression checks |
| `tools/`, `notebooks/` | Diagnostic and comparison scripts, API client and Colab experiment |
| `training/` | Original model training source, historical research notebook and reproducibility notes |
| `docs/` | Evaluation evidence and handoff notes |
