# `02_ml_dl_models/` — ML Baseline, Pose-DANN, CSI-MAE, 3D FK/Diffusion & Live Demo

Standalone machine learning and deep learning package consuming only the standardized HDF5 contract defined in [`shared/schema.py`](../shared/schema.py) (importing pure DSP helpers from `01_data_labeling/dsp/` solely for real-time serial inference).

---

## Block Diagram

```mermaid
flowchart LR
    H5[("csi_pose_dataset.h5<br/>+ unlabeled_csi_mae.h5")] --> SPL["data/splits.py & torch_dataset.py<br/>Zero-Leakage Temporal / LOSO / LORO<br/>+ RF Augs & 0-50% Packet Drop"]

    SPL --> LGBM["ml_baseline/train_lightgbm.py<br/>Stats + FFT + Cross-Node Corr"]
    H5 --> MAE["pretraining/mae_csi.py<br/>65% Block-Masked CSI-MAE"]

    SPL --> ENC["dl_models/encoders.py<br/>Per-Node CSI 2D-ResNet + DFS CNN"]
    MAE -. "Pretrained Backbone" .-> ENC

    ENC --> FUS["dl_models/pose_dann_net.py / pose_3d_net.py<br/>+ (x,y,z) Geometry MLP -> Cross-Node Transformer"]

    FUS --> DEC{"Decoder Head"}
    DEC -- "2D / 3D coord" --> POSE["Pose [B, 17, 2|3]"]
    DEC -- "fk_6d" --> FK["kinematics.py<br/>6D Rot -> SO(3) -> DifferentiableFK"]
    DEC -- "diffusion" --> DIFF["diffusion_head.py<br/>8-Step Conditional DDIM"]
    FUS --> ACT["Activity Head (CE)"]
    FUS --> GRL["GRL -> Domain Head (DANN)"]

    POSE & FK & DIFF --> EVAL["evaluation/metrics.py & run_ablations.py<br/>MPJPE, PA-MPJPE, PCK, MPJVE, Macro-F1"]
    FUS --> TTA["training/tta_adapt.py<br/>Empty-Room TTA"] --> EVAL
    FUS --> LIVE["inference/live_demo.py & live_demo_3d.py<br/>Real-Time 3-ESP32 Skeleton Stream"]
```

---

## Directory Layout

- `config_models.yaml` — Split mode (`temporal | loso | loro`), RF augmentations, model/decoder architecture (`coord | fk_6d | diffusion`), loss weights, training, TTA, and ablation settings.
- `data/`
  - `splits.py` — Leakage-free `temporal`, `loso`, and `loro` group splitters with disjoint `session_id` assertions.
  - `torch_dataset.py` — Lazy HDF5 PyTorch `Dataset` with circular time shift, Gaussian SNR noise, subcarrier dropout, and 0%–50% packet-drop simulation.
- `ml_baseline/`
  - `feature_extract.py` & `train_lightgbm.py` — Fast cross-session LightGBM activity classifier sanity check.
- `pretraining/`
  - `mae_csi.py` & `train_mae.py` — Masked CSI Autoencoder (CSI-MAE) with 65% structured time-subcarrier block masking across 3 nodes.
- `dl_models/`
  - `encoders.py` — Dual-branch per-node `CSIResNetEncoder` + `DFSSpectrogramEncoder`.
  - `pose_dann_net.py` — 2D `MultistaticCSIPoseNet` with `(x, y, z)` geometry embeddings, Cross-Node Transformer, and Gradient Reversal Layer (GRL) DANN head.
  - `losses.py` — Confidence-weighted Smooth-L1, COCO-17 bone-length, velocity, activity, and DANN losses.
  - `kinematics.py` — Differentiable Gram-Schmidt 6D rotation -> `SO(3)` -> Forward Kinematics (`DifferentiableFK`).
  - `diffusion_head.py` — Lightweight Conditional DDIM pose refinement head (8-step sampling).
  - `pose_3d_net.py` & `losses_3d.py` — 3D `MultistaticCSI3DPoseNet` (`coord | fk_6d | diffusion`) and 3D MPJPE/6D/bone/MPJVE/DANN losses.
- `training/`
  - `train_pose.py` — 2D CUDA/AMP training loop with AdamW, cosine LR, GRL warmup, and TensorBoard.
  - `train_pose_3d.py` — 3D training loop supporting CSI-MAE backbone initialization, warmup encoder freeze, and `0.1x` backbone LR unfreezing.
  - `tta_adapt.py` — Few-shot Test-Time Adaptation using 15–30 s of unlabeled empty-room CSI.
- `evaluation/`
  - `metrics.py` — 2D/3D MPJPE, PA-MPJPE, N-MPJPE, PCK, MPJVE, per-limb breakdown, Macro-F1, negative-control false alarm rate, and latency (ms).
  - `run_ablations.py` — Automated CLI benchmark (1/2/3 nodes, modalities, loss terms, 10%–50% packet drops) exporting CSV + Markdown tables.
- `inference/`
  - `live_demo.py` & `live_demo_3d.py` — Real-time 3-ESP32 serial -> DSP -> 2D OpenCV / 3D Matplotlib skeleton stream.
- `tests/`
  - `test_model_pipeline.py` & `test_3d_dl_pipeline.py` — End-to-end `pytest` suites.

---

## Quickstart Commands

```bash
# 1. Verify 2D & 3D modeling pipelines on synthetic HDF5
pytest 02_ml_dl_models/tests/test_model_pipeline.py -v
pytest 02_ml_dl_models/tests/test_3d_dl_pipeline.py -v

# 2. Fast LightGBM activity sanity check
python 02_ml_dl_models/ml_baseline/train_lightgbm.py \
  --h5_path artifacts/csi_pose_dataset.h5 --split_mode temporal

# 3. Optional CSI-MAE self-supervised pretraining
python 02_ml_dl_models/pretraining/train_mae.py \
  --unlabeled_h5 artifacts/unlabeled_csi_mae.h5 --out_ckpt runs/pretrained_csi_mae.pt

# 4. Train 2D or 3D Pose-DANN model (Leave-One-Room-Out)
python 02_ml_dl_models/training/train_pose.py \
  --config 02_ml_dl_models/config_models.yaml --h5_path artifacts/csi_pose_dataset.h5 --split_mode loro

python 02_ml_dl_models/training/train_pose_3d.py \
  --config 02_ml_dl_models/config_models.yaml --h5_path artifacts/csi_pose_dataset.h5 \
  --decoder_type fk_6d --mae_ckpt runs/pretrained_csi_mae.pt

# 5. Unseen-room empty-baseline TTA & automated ablations
python 02_ml_dl_models/training/tta_adapt.py \
  --checkpoint runs/pose_dann/best_pose_dann.pt --empty_room_h5 artifacts/unseen_room_empty.h5
python 02_ml_dl_models/evaluation/run_ablations.py \
  --h5_path artifacts/csi_pose_dataset.h5 --out_dir results/ablations/

# 6. Live 2D or 3D 3-ESP32 inference demo
python 02_ml_dl_models/inference/live_demo_3d.py \
  --config 01_data_labeling/config_labeling.yaml --checkpoint runs/pose_dann/3d_fk_6d/best_pose_3d.pt
```
# 02ML_DL_model_wifi_sensing
