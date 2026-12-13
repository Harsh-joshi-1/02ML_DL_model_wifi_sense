"""Real-time 3-ESP32 serial buffer -> live DSP -> MultistaticCSIPoseNet skeleton stream."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional

_PART2_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _PART2_ROOT.parent
_PART1_ROOT = _PROJECT_ROOT / "01_data_labeling"
for _p in (str(_PROJECT_ROOT), str(_PART2_ROOT), str(_PART1_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import numpy as np
import serial
import torch

from shared.config_loader import load_labeling_config
from shared.schema import ACTIVITY_ID_TO_NAME, COCO_BONES, NUM_NODES

from dsp.calibration import calibrate_csi_stream
from dsp.clutter_and_filters import bandpass_filter, remove_static_clutter
from dsp.parser import parse_csi_line
from dsp.spectrograms import compute_dfs_spectrogram
from dl_models.pose_dann_net import MultistaticCSIPoseNet


class _LiveNodeBuffer(threading.Thread):
    def __init__(
        self,
        node_id: int,
        port: str,
        baudrate: int,
        router_mac: str,
        imag_first: bool,
        num_subcarriers: int,
        maxlen: int,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(name=f"live-node-{node_id}", daemon=True)
        self.node_id = node_id
        self.port = port
        self.baudrate = baudrate
        self.router_mac = router_mac
        self.imag_first = imag_first
        self.num_subcarriers = num_subcarriers
        self.buffer: Deque[np.ndarray] = deque(maxlen=maxlen)
        self.lock = threading.Lock()
        self.stop_event = stop_event

    def run(self) -> None:
        with serial.Serial(self.port, baudrate=self.baudrate, timeout=0.1) as ser:
            while not self.stop_event.is_set():
                raw = ser.readline()
                if not raw:
                    continue
                pkt = parse_csi_line(
                    raw.decode("utf-8", errors="ignore"),
                    expected_mac=self.router_mac,
                    imag_first=self.imag_first,
                    num_subcarriers=self.num_subcarriers,
                )
                if pkt is not None:
                    with self.lock:
                        self.buffer.append(pkt.csi_complex)

    def snapshot(self, window_len: int) -> Optional[np.ndarray]:
        with self.lock:
            if len(self.buffer) < window_len:
                return None
            return np.stack(list(self.buffer)[-window_len:], axis=0)


def _draw_skeleton(pose_2d: np.ndarray, activity_label: str, size: int = 480) -> np.ndarray:
    canvas = np.full((size, size, 3), 24, dtype=np.uint8)
    center = size // 2
    scale = size * 0.25
    pts = (pose_2d[:, :2] * scale + center).astype(np.int32)

    for src, dst in COCO_BONES:
        cv2.line(canvas, tuple(pts[src]), tuple(pts[dst]), (80, 220, 140), 2, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(canvas, (int(x), int(y)), 4, (255, 180, 60), -1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"Activity: {activity_label}",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    return canvas


def run_live_demo(
    labeling_cfg_path: Path,
    checkpoint_path: Path,
    no_gui: bool = False,
) -> None:
    """Stream 3x ESP32 serial packets -> DSP -> MultistaticCSIPoseNet live inference."""
    cfg = load_labeling_config(labeling_cfg_path)
    hw_cfg = cfg["hardware"]
    dsp_cfg = cfg["dsp"]
    window_len = int(cfg["export"]["window_len"])
    num_subcarriers = int(dsp_cfg["num_subcarriers"])
    fs_hz = float(dsp_cfg["sample_rate_hz"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    m_cfg = ckpt["model_cfg"]

    model = MultistaticCSIPoseNet(
        pose_dims=int(m_cfg["pose_dims"]),
        d_model=int(m_cfg["d_model"]),
        n_heads=int(m_cfg["n_heads"]),
        n_transformer_layers=int(m_cfg["n_transformer_layers"]),
        dropout=float(m_cfg["dropout"]),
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

    coords_t = torch.tensor(node_coords, dtype=torch.float32, device=device).unsqueeze(0)  # [1, 3, 3]
    print("[live_demo] Waiting for initial 100-sample window on all 3 ESP32 nodes...")

    try:
        while not stop_event.is_set():
            snapshots = [th.snapshot(window_len) for th in node_threads]
            if any(s is None for s in snapshots):
                time.sleep(0.05)
                continue

            csi_feats = []
            dfs_specs = []
            for s in snapshots:
                assert s is not None
                amp, phase, _ = calibrate_csi_stream(s)
                amp_d = bandpass_filter(remove_static_clutter(amp, mode="ema"), fs_hz=fs_hz)
                ph_d = bandpass_filter(remove_static_clutter(phase, mode="ema"), fs_hz=fs_hz)
                csi_feats.append(np.stack([amp_d, ph_d], axis=0))
                spec, _, _ = compute_dfs_spectrogram((amp_d * np.exp(1j * ph_d)).astype(np.complex64), fs_hz=fs_hz)
                dfs_specs.append(spec)

            csi_t = torch.from_numpy(np.stack(csi_feats, axis=0)).unsqueeze(0).to(device)  # [1, 3, 2, T, K]
            dfs_t = torch.from_numpy(np.stack(dfs_specs, axis=0)).unsqueeze(0).to(device)  # [1, 3, F, T_spec]

            with torch.no_grad():
                out = model(csi_t, dfs_t, coords_t)
            pose_np = out["pose"][0].cpu().numpy()
            act_label = "unknown"
            if "activity_logits" in out:
                act_idx = int(out["activity_logits"][0].argmax().item())
                act_label = ACTIVITY_ID_TO_NAME.get(act_idx, str(act_idx))

            if no_gui:
                print(f"[live_demo] activity={act_label} | nose={pose_np[0].round(3)}")
            else:
                img = _draw_skeleton(pose_np, act_label)
                cv2.imshow("Multistatic Wi-Fi CSI Live Pose", img)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        for th in node_threads:
            th.join(timeout=1.5)
        if not no_gui:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time 3-ESP32 CSI pose inference demo.")
    parser.add_argument("--config", type=Path, default=Path("01_data_labeling/config_labeling.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--no_gui", action="store_true")
    args = parser.parse_args()

    run_live_demo(labeling_cfg_path=args.config, checkpoint_path=args.checkpoint, no_gui=args.no_gui)


if __name__ == "__main__":
    main()
