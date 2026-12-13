"""Real-time 3-ESP32 serial -> DSP -> MultistaticCSI3DPoseNet 3D skeleton + DFS viewer."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import List

_PART2_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _PART2_ROOT.parent
_PART1_ROOT = _PROJECT_ROOT / "01_data_labeling"
for _p in (str(_PROJECT_ROOT), str(_PART2_ROOT), str(_PART1_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib.pyplot as plt
import numpy as np
import torch

from shared.config_loader import load_labeling_config
from shared.schema import ACTIVITY_ID_TO_NAME, H36M_BONES

from dsp.calibration import calibrate_csi_stream
from dsp.clutter_and_filters import bandpass_filter, remove_static_clutter
from dsp.spectrograms import compute_dfs_spectrogram
from dl_models.pose_3d_net import MultistaticCSI3DPoseNet
from inference.live_demo import _LiveNodeBuffer


def run_live_demo_3d(
    labeling_cfg_path: Path,
    checkpoint_path: Path,
    elev: float = 18.0,
    azim: float = -65.0,
    no_gui: bool = False,
) -> None:
    """Stream 3x ESP32 serial packets -> DSP -> live 3D H36M-17 skeleton & DFS spectrogram."""
    cfg = load_labeling_config(labeling_cfg_path)
    hw_cfg = cfg["hardware"]
    dsp_cfg = cfg["dsp"]
    window_len = int(cfg["export"]["window_len"])
    num_subcarriers = int(dsp_cfg["num_subcarriers"])
    fs_hz = float(dsp_cfg["sample_rate_hz"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    m_cfg = ckpt["model_cfg"]

    model = MultistaticCSI3DPoseNet(
        d_model=int(m_cfg["d_model"]),
        n_heads=int(m_cfg["n_heads"]),
        n_transformer_layers=int(m_cfg["n_transformer_layers"]),
        dropout=float(m_cfg["dropout"]),
        decoder_type=str(m_cfg.get("decoder_type", "fk_6d")),
        use_phase=bool(m_cfg["use_phase"]),
        use_dfs=bool(m_cfg["use_dfs"]),
        use_activity_head=bool(m_cfg["use_activity_head"]),
        use_dann=bool(m_cfg["use_dann"]),
        num_domains=int(m_cfg["num_domains"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    stop_event = threading.Event()
    node_threads: List[_LiveNodeBuffer] = []
    node_coords = []
    for n_cfg in hw_cfg["nodes"]:
        node_coords.append([float(v) for v in n_cfg["coords_xyz"]])
        th = _LiveNodeBuffer(
            node_id=int(n_cfg["node_id"]),
            port=str(n_cfg["port"]),
            baudrate=int(n_cfg["baudrate"]),
            router_mac=str(hw_cfg["router_mac"]),
            imag_first=bool(dsp_cfg["imag_first"]),
            num_subcarriers=num_subcarriers,
            maxlen=window_len * 2,
            stop_event=stop_event,
        )
        th.start()
        node_threads.append(th)

    coords_t = torch.tensor(node_coords, dtype=torch.float32, device=device).unsqueeze(0)

    fig = None
    ax3d = None
    ax_dfs = None
    if not no_gui:
        plt.ion()
        fig = plt.figure(figsize=(11, 5))
        ax3d = fig.add_subplot(1, 2, 1, projection="3d")
        ax_dfs = fig.add_subplot(1, 2, 2)

    try:
        while not stop_event.is_set():
            snapshots = [th.snapshot(window_len) for th in node_threads]
            if any(s is None for s in snapshots):
                time.sleep(0.05)
                continue

            csi_feats, dfs_specs = [], []
            for s in snapshots:
                assert s is not None
                amp, phase, _ = calibrate_csi_stream(s)
                amp_d = bandpass_filter(remove_static_clutter(amp, mode="ema"), fs_hz=fs_hz)
                ph_d = bandpass_filter(remove_static_clutter(phase, mode="ema"), fs_hz=fs_hz)
                csi_feats.append(np.stack([amp_d, ph_d], axis=0))
                spec, _, _ = compute_dfs_spectrogram((amp_d * np.exp(1j * ph_d)).astype(np.complex64), fs_hz=fs_hz)
                dfs_specs.append(spec)

            csi_t = torch.from_numpy(np.stack(csi_feats, axis=0)).unsqueeze(0).to(device)
            dfs_t = torch.from_numpy(np.stack(dfs_specs, axis=0)).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(csi_t, dfs_t, coords_t)

            pose_3d = out["pose_3d"][0].cpu().numpy()  # [17, 3]
            act_label = "unknown"
            if "activity_logits" in out:
                act_idx = int(out["activity_logits"][0].argmax().item())
                act_label = ACTIVITY_ID_TO_NAME.get(act_idx, str(act_idx))

            if no_gui:
                print(f"[live_demo_3d] activity={act_label} | head={pose_3d[10].round(3)}")
            else:
                assert ax3d is not None and ax_dfs is not None and fig is not None
                ax3d.cla()
                ax3d.view_init(elev=elev, azim=azim)
                ax3d.set_xlim(-1.0, 1.0)
                ax3d.set_ylim(-1.0, 1.0)
                ax3d.set_zlim(-1.0, 1.0)
                ax3d.set_title(f"3D CSI Pose ({act_label})")
                for p, c in H36M_BONES:
                    ax3d.plot(
                        [pose_3d[p, 0], pose_3d[c, 0]],
                        [pose_3d[p, 2], pose_3d[c, 2]],
                        [-pose_3d[p, 1], -pose_3d[c, 1]],
                        "o-",
                        linewidth=2,
                        markersize=3,
                    )
                ax_dfs.cla()
                ax_dfs.imshow(dfs_specs[0], aspect="auto", origin="lower", cmap="magma")
                ax_dfs.set_title("Node 0 DFS Spectrogram")
                plt.pause(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        for th in node_threads:
            th.join(timeout=1.5)
        if fig is not None:
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time 3-ESP32 3D CSI pose viewer.")
    parser.add_argument("--config", type=Path, default=Path("01_data_labeling/config_labeling.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--elev", type=float, default=18.0)
    parser.add_argument("--azim", type=float, default=-65.0)
    parser.add_argument("--no_gui", action="store_true")
    args = parser.parse_args()

    run_live_demo_3d(
        labeling_cfg_path=args.config,
        checkpoint_path=args.checkpoint,
        elev=args.elev,
        azim=args.azim,
        no_gui=args.no_gui,
    )


if __name__ == "__main__":
    main()
