# NutriVision AI — final research evidence (ARTI 502)

Team 4 | 29 November 2026 | Reproduction and supplementary experiments

This page documents the final recorded experiments and the evidence package prepared for the instructor. The original application and four inference checkpoints remain unchanged.

## Results and verification

| Experiment | Recorded outcome |
|---|---|
| Food-5K evaluation (500 food, 500 non-food) | 99.60% accuracy, precision, recall and F1; ROC-AUC 0.999932; confusion matrix [[498,2],[2,498]] |
| V2 frozen-backbone head reproduction | Feature mean, feature standard deviation, logistic weights and bias exactly equal; 1,000/1,000 predictions and probabilities identical; original checkpoint preserved |
| V2 training / validation | Food-5K 2,977 / 999; Roboflow 867 / 216; 3,844 / 1,215 total |
| Roboflow grouped validation | V1 rejected 1/9 empty-plate variants; reproduced V2 rejected 8/9; both recognized 207/207 food variants. Only three original empty-plate validation scenes |
| ECUSTFD external regression (160 portion IDs) | Original kcal MAE 51.74; calibrated 48.51; original mass MAE 62.69 g |
| ECUSTFD training-median baseline | 93.44 kcal and 87.49 g MAE; no fitting on external data |
| Paired grouped CV (2,755 training dishes, 79 groups, 10 folds) | 100 Ridge fits + 100 MLP fits; 27,550 dish-width rows with paired predictions. Best joint score at 768 features for both |
| Full-feature paired CV | Ridge kcal MAE 96.7378, mass MAE 59.0871, joint score 0.3255; MLP 71.2340, 44.3637, 0.2418 respectively |
| Release checkpoint integrity | 4/4 local files matched the downloaded release files by SHA-256 |

The local evidence auditor recalculated the saved prediction metrics, paired CV fold summaries, external baseline/sensitivity/composition results and recorded release comparisons. All checks passed. It does not rerun neural inference or inspect the original V2 tensors.

## Reproduce / audit

The prepared supplementary archive is named `NutriVision_Research_Reproducibility_Package.zip` (SHA-256 `d7bbbae56e96ef63883cac56d8a3f8864f3fb5b25c0aaeb1d674b98f94ff8505`). It is supplied with the instructor's submission; publication of this binary archive in the repository is a separate step. After extracting it, install the audit dependencies and run:

```bash
python -m pip install -r requirements-audit.txt
python verify_evidence.py NutriVision_Complete_Research_Evidence.zip
```

The archive contains the 30-cell `NutriVision_Final_Experiments_Replay.ipynb`, original evidence ZIP, audit script and recorded output. The replay notebook was structurally and syntax checked, not independently rerun end-to-end. Original executed research notebooks and supplementary evidence retain the actual run record.

Use the [published model release](https://github.com/srt8-k/ARTI502-Deep-Learning/releases/tag/v3.0-submission). The verified model archive SHA-256 is `3bd6c7012a6898189dec7c68c3d77e0d78cbf2f931552fe312e96c584a19df6f`.

The model files must be placed in Google Drive under `MyDrive/NutriVision_AI/` (the V2 head under `experiments_v2/run_20261119_204646/`). The original V1 normalization checkpoint, Roboflow archive, original model manifest, and Nutrition5k feature cache must be obtained from the team with appropriate access and licensing permissions; these are not part of the four-model public release. Do not substitute a different Roboflow export or publish restricted inputs. Use Food-5K Kaggle mirror `trolukovich/food5k-image-dataset` version 1 and ECUSTFD mirror `ai5labsOfficial/ecustfd` revision `2000fa65170163e91e7043afbc25b708eaff2236`.

Recorded V2 environment: Python 3.13.16; NVIDIA L4; CUDA 13.0; torch 2.14.1+cu130; torchvision 0.29.1+cu130; timm 1.0.31; scikit-learn 1.6.1; NumPy 2.4.6.

## Scope and limitations

The exact reproduced parameters are those of the logistic head using frozen ConvNeXt features, not the entire ConvNeXt training process. The different checkpoint serialization hashes are not a parameter discrepancy. Full ConvNeXt and DINOv2 training has not been repeated. The original 507 Nutrition5k dishes were previously evaluated; ECUSTFD is separate and restricted to 160 portion IDs, no >=500 kcal cases and 14 mixed portions. Reference calories are derived from nutrient densities and weights, not lab-measured energy. Paired CV is development evaluation, not an independent test. The scanner demonstrations do not provide measured nutrition accuracy. The results describe an educational prototype.
