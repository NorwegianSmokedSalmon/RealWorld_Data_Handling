#!/usr/bin/env python3
"""Detailed visualization utility for robot data stored in HDF5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import cv2
import h5py
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


REQUIRED_KEYS = [
    "endpose",
    "joint_action/vector",
    "joint_state/effort",
    "joint_state/position",
    "joint_state/velocity",
    "observation/head_camera/depth",
    "observation/head_camera/rgb",
    "pointcloud",
]


def validate_camera_cfg(camera_cfg: dict) -> None:
    required = ["image_width", "image_height", "fx", "fy", "cx", "cy", "K", "D"]
    missing = [k for k in required if k not in camera_cfg]
    if missing:
        raise KeyError(f"Missing camera config fields: {missing}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detailed visualization for HDF5 robot data.")
    parser.add_argument("--h5_path", default="Data/episode0.hdf5", help="Path to the HDF5 file.")
    parser.add_argument(
        "--config",
        default="Config/camera_intrinsics.yaml",
        help="Path to camera intrinsic config file.",
    )
    parser.add_argument(
        "--output_dir",
        default="Visualization/output",
        help="Directory for saving visualization outputs.",
    )
    parser.add_argument(
        "--frame_stride",
        type=int,
        default=10,
        help="Use one frame every N frames when generating preview outputs.",
    )
    parser.add_argument(
        "--max_preview_frames",
        type=int,
        default=6,
        help="Maximum frame count for preview panels.",
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=50000,
        help="Maximum number of points for global point cloud scatter plotting.",
    )
    parser.add_argument(
        "--save_ply_frames",
        action="store_true",
        help="Save one PLY point cloud file for each frame.",
    )
    parser.add_argument(
        "--save_rgb_frames",
        action="store_true",
        help="Save one decoded RGB image (.png) for each frame.",
    )
    return parser.parse_args()


def load_camera_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or "camera" not in cfg:
        raise ValueError(f"Invalid camera config format: {config_path}")
    camera_cfg = cfg["camera"]
    validate_camera_cfg(camera_cfg)
    return camera_cfg


def collect_hdf5_structure(file_path: Path) -> str:
    lines: list[str] = []
    with h5py.File(file_path, "r") as f:
        def walk(obj: h5py.Group, prefix: str = "") -> None:
            for key in obj.keys():
                item = obj[key]
                full_path = f"{prefix}/{key}" if prefix else key
                if isinstance(item, h5py.Dataset):
                    lines.append(f"{full_path}: shape={item.shape}, dtype={item.dtype}")
                else:
                    lines.append(f"{full_path}/")
                    walk(item, full_path)

        walk(f)
    return "\n".join(lines)


def decode_rgb(rgb_entry: object) -> np.ndarray:
    if isinstance(rgb_entry, np.ndarray):
        if rgb_entry.dtype == np.uint8:
            encoded = rgb_entry.reshape(-1)
        else:
            encoded = np.asarray(rgb_entry, dtype=np.uint8).reshape(-1)
    elif isinstance(rgb_entry, (bytes, bytearray, memoryview)):
        encoded = np.frombuffer(rgb_entry, dtype=np.uint8)
    else:
        encoded = np.frombuffer(bytes(rgb_entry), dtype=np.uint8)

    image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Failed to decode RGB frame from JPEG bytes.")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def colorize_depth(depth: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    depth = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        empty = np.zeros((*depth.shape, 3), dtype=np.uint8)
        return empty, (0.0, 0.0)

    values = depth[valid]
    lo = float(np.percentile(values, 2))
    hi = float(np.percentile(values, 98))
    hi = max(hi, lo + 1e-6)
    normalized = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
    depth_u8 = (normalized * 255).astype(np.uint8)
    depth_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB), (lo, hi)


def depth_to_xyz(depth: np.ndarray, camera_cfg: dict, step: int = 4) -> np.ndarray:
    fx = float(camera_cfg["fx"])
    fy = float(camera_cfg["fy"])
    cx = float(camera_cfg["cx"])
    cy = float(camera_cfg["cy"])

    sampled = np.asarray(depth, dtype=np.float32)[::step, ::step]
    h, w = sampled.shape
    us, vs = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    us = us * step
    vs = vs * step

    valid = np.isfinite(sampled) & (sampled > 0)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32)

    z = sampled[valid]
    u = us[valid]
    v = vs[valid]
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x, y, z], axis=1)


def pointcloud_frame_to_xy_and_color(pointcloud_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    pointcloud_frame = np.asarray(pointcloud_frame, dtype=np.float32)
    xyz = pointcloud_frame[:, :3]

    colors = None
    if pointcloud_frame.shape[1] >= 6:
        colors = pointcloud_frame[:, 3:6].copy()
        if colors.size > 0 and np.nanmax(colors) > 1.5:
            colors = colors / 255.0
        colors = np.clip(colors, 0.0, 1.0)

    return xyz, colors


def downsample_indices(count: int, max_keep: int) -> np.ndarray:
    if count <= max_keep:
        return np.arange(count)
    rng = np.random.default_rng(42)
    return np.sort(rng.choice(count, size=max_keep, replace=False))


def to_uint8_colors(colors: np.ndarray) -> np.ndarray:
    colors = np.asarray(colors, dtype=np.float32)
    if colors.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    if np.nanmax(colors) <= 1.5:
        colors = colors * 255.0
    return np.clip(np.round(colors), 0, 255).astype(np.uint8)


def save_ply_ascii(frame_xyz: np.ndarray, frame_rgb: np.ndarray | None, output_path: Path) -> None:
    xyz = np.asarray(frame_xyz, dtype=np.float32)
    valid = np.all(np.isfinite(xyz), axis=1)
    xyz = xyz[valid]
    if frame_rgb is not None:
        rgb = np.asarray(frame_rgb)
        rgb = rgb[valid]
        rgb_u8 = to_uint8_colors(rgb)
    else:
        rgb_u8 = None

    with output_path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {xyz.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        if rgb_u8 is not None:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        f.write("end_header\n")
        if rgb_u8 is None:
            for p in xyz:
                f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        else:
            for p, c in zip(xyz, rgb_u8, strict=False):
                f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def save_all_ply_frames(pointcloud_ds: h5py.Dataset, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_count = int(pointcloud_ds.shape[0])
    for i in range(frame_count):
        frame = np.asarray(pointcloud_ds[i], dtype=np.float32)
        xyz = frame[:, :3]
        colors = frame[:, 3:6] if frame.shape[1] >= 6 else None
        save_ply_ascii(xyz, colors, output_dir / f"frame_{i:04d}.ply")


def save_all_rgb_frames(rgb_ds: h5py.Dataset, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_count = int(rgb_ds.shape[0])
    for i in range(frame_count):
        rgb = decode_rgb(rgb_ds[i])
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok = cv2.imwrite(str(output_dir / f"frame_{i:04d}.png"), bgr)
        if not ok:
            raise RuntimeError(f"Failed to save RGB frame image: frame_{i:04d}.png")


def save_frame_panels(
    rgb_ds: h5py.Dataset,
    depth_ds: h5py.Dataset,
    pointcloud_ds: h5py.Dataset,
    camera_cfg: dict,
    frame_ids: Iterable[int],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame_idx in frame_ids:
        rgb = decode_rgb(rgb_ds[frame_idx])
        depth = np.asarray(depth_ds[frame_idx], dtype=np.float32)
        depth_vis, (depth_lo, depth_hi) = colorize_depth(depth)
        xyz, colors = pointcloud_frame_to_xy_and_color(np.asarray(pointcloud_ds[frame_idx]))
        depth_xyz = depth_to_xyz(depth, camera_cfg, step=4)
        keep = downsample_indices(depth_xyz.shape[0], 20000)
        depth_xyz = depth_xyz[keep]

        fig, axes = plt.subplots(1, 4, figsize=(20, 4))
        axes[0].imshow(rgb)
        axes[0].set_title(f"RGB frame {frame_idx}")
        axes[0].axis("off")

        axes[1].imshow(depth_vis)
        axes[1].set_title(f"Depth frame {frame_idx}\n[{depth_lo:.3f}, {depth_hi:.3f}]")
        axes[1].axis("off")

        if colors is None:
            axes[2].scatter(xyz[:, 0], xyz[:, 1], s=4, c=xyz[:, 2], cmap="viridis")
        else:
            axes[2].scatter(xyz[:, 0], xyz[:, 1], s=4, c=colors)
        axes[2].set_title(f"PointCloud XY frame {frame_idx}")
        axes[2].set_xlabel("X")
        axes[2].set_ylabel("Y")
        axes[2].grid(True, alpha=0.2)
        axes[2].set_aspect("equal", adjustable="box")

        if depth_xyz.shape[0] > 0:
            axes[3].scatter(depth_xyz[:, 0], depth_xyz[:, 2], s=1, c=depth_xyz[:, 1], cmap="coolwarm")
        axes[3].set_title(f"Depth Reprojection (X-Z)\nfrom camera intrinsics")
        axes[3].set_xlabel("X")
        axes[3].set_ylabel("Z")
        axes[3].grid(True, alpha=0.2)

        fig.tight_layout()
        fig.savefig(output_dir / f"frame_{frame_idx:04d}_overview.png", dpi=180)
        plt.close(fig)


def build_joint_labels(num_joints: int) -> list[str]:
    return [f"J{i + 1}" for i in range(num_joints)]


def build_pose_labels(num_dims: int) -> list[str]:
    if num_dims == 14:
        base = ["x", "y", "z", "rx", "ry", "rz", "w"]
        return [f"L_{n}" for n in base] + [f"R_{n}" for n in base]
    return [f"pose_{i}" for i in range(num_dims)]


def save_joint_timeseries(
    action: np.ndarray,
    position: np.ndarray,
    velocity: np.ndarray,
    effort: np.ndarray,
    output_path: Path,
) -> None:
    t = np.arange(position.shape[0])
    labels = build_joint_labels(position.shape[1])

    fig, axes = plt.subplots(4, 1, figsize=(16, 18), sharex=True)
    for j, label in enumerate(labels):
        axes[0].plot(t, action[:, j], linewidth=1.1, label=label)
        axes[1].plot(t, position[:, j], linewidth=1.1, label=label)
        axes[2].plot(t, velocity[:, j], linewidth=1.1, label=label)
        axes[3].plot(t, effort[:, j], linewidth=1.1, label=label)

    axes[0].set_title("Joint Action (control vector)")
    axes[1].set_title("Joint Position")
    axes[2].set_title("Joint Velocity")
    axes[3].set_title("Joint Effort")
    for ax in axes:
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=7, fontsize=8, loc="upper right")
    axes[3].set_xlabel("Frame Index")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_endpose_timeseries(endpose: np.ndarray, output_path: Path) -> None:
    t = np.arange(endpose.shape[0])
    labels = build_pose_labels(endpose.shape[1])
    split_idx = endpose.shape[1] // 2

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    for i, label in enumerate(labels):
        target = axes[0] if i < split_idx else axes[1]
        target.plot(t, endpose[:, i], linewidth=1.2, label=label)

    axes[0].set_title("End Pose (first half dims)")
    axes[1].set_title("End Pose (second half dims)")
    for ax in axes:
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=7, fontsize=8, loc="upper right")
    axes[1].set_xlabel("Frame Index")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_global_pointcloud_view(pointcloud: np.ndarray, output_path: Path, max_points: int) -> None:
    pointcloud = np.asarray(pointcloud, dtype=np.float32)
    xyz = pointcloud[:, :, :3].reshape(-1, 3)
    keep = downsample_indices(xyz.shape[0], max_points)
    xyz = xyz[keep]

    colors = None
    if pointcloud.shape[-1] >= 6:
        colors = pointcloud[:, :, 3:6].reshape(-1, 3)[keep]
        if colors.size > 0 and np.nanmax(colors) > 1.5:
            colors = colors / 255.0
        colors = np.clip(colors, 0.0, 1.0)

    fig = plt.figure(figsize=(15, 6))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    ax1.scatter(xyz[:, 0], xyz[:, 1], s=2, c=xyz[:, 2], cmap="viridis")
    ax1.set_title("Global PointCloud Top View (X-Y, color=Z)")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.grid(True, alpha=0.25)
    ax1.set_aspect("equal", adjustable="box")

    if colors is None:
        ax2.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=1, c=xyz[:, 2], cmap="plasma")
    else:
        ax2.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=1, c=colors)
    ax2.set_title("Global PointCloud 3D Scatter")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def compute_array_stats(array: np.ndarray) -> dict:
    return {
        "shape": list(array.shape),
        "min": float(np.nanmin(array)),
        "max": float(np.nanmax(array)),
        "mean": float(np.nanmean(array)),
        "std": float(np.nanstd(array)),
    }


def compute_depth_stats(depth_ds: h5py.Dataset) -> dict:
    depth_min = float("inf")
    depth_max = float("-inf")
    depth_sum = 0.0
    valid_count = 0
    total_count = 0

    for i in range(depth_ds.shape[0]):
        depth = np.asarray(depth_ds[i], dtype=np.float32)
        valid = np.isfinite(depth) & (depth > 0)
        total_count += depth.size
        if np.any(valid):
            values = depth[valid]
            depth_min = min(depth_min, float(np.min(values)))
            depth_max = max(depth_max, float(np.max(values)))
            depth_sum += float(np.sum(values))
            valid_count += int(values.size)

    if valid_count == 0:
        depth_min = 0.0
        depth_max = 0.0
        depth_mean = 0.0
    else:
        depth_mean = depth_sum / valid_count

    return {
        "shape": list(depth_ds.shape),
        "valid_ratio": float(valid_count) / float(total_count) if total_count > 0 else 0.0,
        "min": depth_min,
        "max": depth_max,
        "mean_valid_only": depth_mean,
    }


def main() -> None:
    args = parse_args()
    h5_path = Path(args.h5_path)
    config_path = Path(args.config)
    output_dir = Path(args.output_dir)
    plots_dir = output_dir / "plots"
    frames_dir = output_dir / "frames"
    ply_dir = output_dir / "ply_frames"
    rgb_dir = output_dir / "rgb_frames"
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Camera config not found: {config_path}")

    camera_cfg = load_camera_config(config_path)
    structure_text = collect_hdf5_structure(h5_path)
    (output_dir / "hdf5_structure.txt").write_text(structure_text + "\n", encoding="utf-8")
    (output_dir / "camera_config_used.json").write_text(
        json.dumps(camera_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with h5py.File(h5_path, "r") as f:
        for key in REQUIRED_KEYS:
            if key not in f:
                raise KeyError(f"Missing dataset/group key in HDF5: {key}")

        endpose = np.asarray(f["endpose"], dtype=np.float32)
        joint_action = np.asarray(f["joint_action/vector"], dtype=np.float32)
        joint_position = np.asarray(f["joint_state/position"], dtype=np.float32)
        joint_velocity = np.asarray(f["joint_state/velocity"], dtype=np.float32)
        joint_effort = np.asarray(f["joint_state/effort"], dtype=np.float32)
        depth_ds = f["observation/head_camera/depth"]
        rgb_ds = f["observation/head_camera/rgb"]
        pointcloud_ds = f["pointcloud"]
        pointcloud = np.asarray(pointcloud_ds, dtype=np.float32)
        expected_hw = (int(camera_cfg["image_height"]), int(camera_cfg["image_width"]))
        observed_hw = tuple(int(v) for v in depth_ds.shape[1:3])
        camera_depth_shape_match = expected_hw == observed_hw
        if not camera_depth_shape_match:
            print(
                "[Warn] Depth shape does not match camera config. "
                f"expected={expected_hw}, observed={observed_hw}"
            )

        frame_count = int(endpose.shape[0])
        stride = max(int(args.frame_stride), 1)
        frame_ids = list(range(0, frame_count, stride))
        if args.max_preview_frames > 0:
            frame_ids = frame_ids[: args.max_preview_frames]
        if not frame_ids and frame_count > 0:
            frame_ids = [0]

        stats = {
            "h5_path": str(h5_path),
            "frame_count": frame_count,
            "export_options": {
                "save_ply_frames": bool(args.save_ply_frames),
                "save_rgb_frames": bool(args.save_rgb_frames),
            },
            "camera": {
                "frame_id": camera_cfg.get("frame_id", "unknown"),
                "image_width": int(camera_cfg["image_width"]),
                "image_height": int(camera_cfg["image_height"]),
                "fx": float(camera_cfg["fx"]),
                "fy": float(camera_cfg["fy"]),
                "cx": float(camera_cfg["cx"]),
                "cy": float(camera_cfg["cy"]),
                "depth_shape_match": camera_depth_shape_match,
            },
            "endpose": compute_array_stats(endpose),
            "joint_action": compute_array_stats(joint_action),
            "joint_state_position": compute_array_stats(joint_position),
            "joint_state_velocity": compute_array_stats(joint_velocity),
            "joint_state_effort": compute_array_stats(joint_effort),
            "depth": compute_depth_stats(depth_ds),
            "pointcloud_xyz": compute_array_stats(pointcloud[:, :, :3]),
        }
        if pointcloud.shape[-1] >= 6:
            stats["pointcloud_rgb"] = compute_array_stats(pointcloud[:, :, 3:6])

        (output_dir / "episode_statistics.json").write_text(
            json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        save_joint_timeseries(
            action=joint_action,
            position=joint_position,
            velocity=joint_velocity,
            effort=joint_effort,
            output_path=plots_dir / "joint_timeseries.png",
        )
        save_endpose_timeseries(endpose=endpose, output_path=plots_dir / "endpose_timeseries.png")
        save_global_pointcloud_view(
            pointcloud=pointcloud,
            output_path=plots_dir / "pointcloud_overview.png",
            max_points=max(int(args.max_points), 1000),
        )
        save_frame_panels(
            rgb_ds=rgb_ds,
            depth_ds=depth_ds,
            pointcloud_ds=pointcloud_ds,
            camera_cfg=camera_cfg,
            frame_ids=frame_ids,
            output_dir=frames_dir,
        )
        if args.save_ply_frames:
            save_all_ply_frames(pointcloud_ds=pointcloud_ds, output_dir=ply_dir)
            print(f"[Done] Saved all PLY frames to: {ply_dir.resolve()}")
        if args.save_rgb_frames:
            save_all_rgb_frames(rgb_ds=rgb_ds, output_dir=rgb_dir)
            print(f"[Done] Saved all RGB frames to: {rgb_dir.resolve()}")

    print(f"[Done] Visualization generated in: {output_dir.resolve()}")
    print(f"[Done] Preview frames: {frame_ids}")


if __name__ == "__main__":
    main()
