"""
Convert UniVTAC Lift Can HDF5 episodes into the JSON format consumed by
T-Rex's SftDataset, while keeping Lift Can's native 9D state/action space.

This is intentionally a separate adapter script. It does not modify the
original UniVTAC-to-LeRobot converters or T-Rex training code.

Default output is suitable for a first visual/action smoke run with:
  --action_dim 9 --action_chunk 16
  --use_robot_state 0 --use_tactile_vec 0 --use_tactile_deform 0
  --use_tactile_vqvae 0 --use_flare 0

The T-Rex JSON loader currently expects tactile_f6 statistics during dataset
initialization even when tactile training is disabled. For that reason this
converter writes a 60D all-zero dummy tactile_f6 field and matching stats.

Example:
  python utils/convert_liftcan_univtac_to_trex_json.py \
      --raw-dir /data/bobo/UniVTAC/data/datasets/byml2024/UniVTAC/lift_can/clean \
      --output-root /data/bobo/T-Rex/data/liftcan_trex \
      --num-episodes 30 \
      --json-name liftcan_30_trex_9d_train \
      --overwrite
"""

from __future__ import annotations

import argparse
import json
import shutil
from io import BytesIO
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
from PIL import Image
import tqdm


DEFAULT_RAW_DIR = Path("/data/bobo/UniVTAC/data/datasets/byml2024/UniVTAC/lift_can/clean")
DEFAULT_OUTPUT_ROOT = Path("/data/bobo/T-Rex/data/liftcan_trex")
DEFAULT_JSON_NAME = "liftcan_30_trex_9d_train"
DEFAULT_INSTRUCTION = "lift can"

ACTION_DIM = 9
ACTION_CHUNK = 16
FRAME_STRIDE = 1
TACTILE_F6_DIM = 60
DUMMY_TACF6 = [0.0] * TACTILE_F6_DIM


def decode_jpeg_bytes(chunk: np.bytes_) -> Image.Image:
    buf = BytesIO(np.asarray(chunk).tobytes())
    return Image.open(buf).convert("RGB")


def calculate_stats(data: np.ndarray, mask: Iterable[bool] | None = None) -> dict:
    if mask is None:
        mask = [True] * data.shape[-1]
    return {
        "mean": np.mean(data, axis=0).tolist(),
        "std": np.std(data, axis=0).tolist(),
        "max": np.max(data, axis=0).tolist(),
        "min": np.min(data, axis=0).tolist(),
        "q01": np.quantile(data, 0.01, axis=0).tolist(),
        "q99": np.quantile(data, 0.99, axis=0).tolist(),
        "mask": list(mask),
    }


def build_action_chunk(joints: np.ndarray, frame_idx: int) -> list[list[float]]:
    """Build a [ACTION_CHUNK, 9] chunk of joint deltas from frame_idx.

    This preserves the action semantics used by the existing Lift Can converter:
    action[t] = joints[t + 1] - joints[t]. The chunk is padded at the episode
    boundary by reusing the final zero delta.
    """
    n = len(joints)
    chunk = []
    for k in range(ACTION_CHUNK):
        src = min(frame_idx + k * FRAME_STRIDE, n - 1)
        dst = min(src + 1, n - 1)
        chunk.append((joints[dst] - joints[src]).astype(np.float32).tolist())
    return chunk


def save_rgb_image(img: Image.Image, path: Path, image_size: tuple[int, int] | None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if image_size is not None:
        img = img.resize(image_size, Image.Resampling.LANCZOS)
    img.save(path)
    return str(path)


def save_tactile_gray_image(img: Image.Image, path: Path, image_size: tuple[int, int]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    # T-Rex's DeformEncoder path opens these as grayscale. Keeping the file
    # grayscale makes the adaptation explicit, while resize keeps the downstream
    # feature size compatible with deform_proj if tactile_deform is enabled.
    img = img.convert("L").resize(image_size, Image.Resampling.LANCZOS)
    img.save(path)
    return str(path)


def convert_episode(
    ep_path: Path,
    episode_index: int,
    image_root: Path,
    instruction: str,
    image_size: tuple[int, int] | None,
    include_tactile_images: bool,
    tactile_size: tuple[int, int],
) -> list[dict]:
    records = []
    ep_dir = image_root / f"episode_{episode_index:06d}"

    with h5py.File(ep_path, "r") as f:
        required_keys = [
            "embodiment/joint",
            "observation/head/rgb",
            "observation/wrist/rgb",
        ]
        if include_tactile_images:
            required_keys.extend(
                [
                    "tactile/left_gsmini/rgb_marker",
                    "tactile/right_gsmini/rgb_marker",
                ]
            )
        for key in required_keys:
            if key not in f:
                raise KeyError(f"{ep_path} is missing required dataset {key!r}")

        joints = f["embodiment/joint"][:].astype(np.float32)
        n = min(
            len(joints),
            len(f["observation/head/rgb"]),
            len(f["observation/wrist/rgb"]),
        )
        if include_tactile_images:
            n = min(
                n,
                len(f["tactile/left_gsmini/rgb_marker"]),
                len(f["tactile/right_gsmini/rgb_marker"]),
            )

        for t in range(n):
            stem = f"image{t:06d}"
            head_path = save_rgb_image(
                decode_jpeg_bytes(f["observation/head/rgb"][t]),
                ep_dir / f"{stem}_head.png",
                image_size,
            )
            wrist_path = save_rgb_image(
                decode_jpeg_bytes(f["observation/wrist/rgb"][t]),
                ep_dir / f"{stem}_wrist.png",
                image_size,
            )

            tactile_paths = []
            if include_tactile_images:
                tactile_paths.append(
                    save_tactile_gray_image(
                        decode_jpeg_bytes(f["tactile/left_gsmini/rgb_marker"][t]),
                        ep_dir / f"{stem}_tactile_left_rgb_marker.png",
                        tactile_size,
                    )
                )
                tactile_paths.append(
                    save_tactile_gray_image(
                        decode_jpeg_bytes(f["tactile/right_gsmini/rgb_marker"][t]),
                        ep_dir / f"{stem}_tactile_right_rgb_marker.png",
                        tactile_size,
                    )
                )

            state = joints[t].astype(np.float32).tolist()
            records.append(
                {
                    "episode_id": f"liftcan/{ep_path.stem}",
                    "frame_index": t,
                    "input_prompt": instruction,
                    "input_image_slow": [head_path],
                    "input_image_fast": [wrist_path],
                    "input_image_resolution": list(image_size) if image_size else [480, 270],
                    "action": build_action_chunk(joints[:n], t),
                    "state_slow": state,
                    "state_fast": state,
                    "tactile_f6": DUMMY_TACF6,
                    "tactile_image_deform": tactile_paths,
                }
            )

    return records


def write_statistics(json_path: Path, records: list[dict], dataset_name: str) -> Path:
    actions = np.asarray([r["action"] for r in records], dtype=np.float32)
    states = np.asarray([r["state_fast"] for r in records], dtype=np.float32)
    tactile_f6 = np.asarray([r["tactile_f6"] for r in records], dtype=np.float32)
    episode_ids = {r["episode_id"] for r in records}

    stats = {
        dataset_name: {
            "action": calculate_stats(actions, [True] * ACTION_DIM),
            "state": calculate_stats(states, [True] * ACTION_DIM),
            "tactile_f6": calculate_stats(tactile_f6, [True] * TACTILE_F6_DIM),
            # With --use_robot_state 0 this is unused, but keeping a correctly
            # shaped placeholder preserves the expected statistics schema.
            "tracking_error": {
                "mean": [0.0] * ACTION_DIM,
                "std": [0.0] * ACTION_DIM,
                "mean_abs": [0.0] * ACTION_DIM,
                "mask": [True] * ACTION_DIM,
            },
            "num_transitions": int(len(records)),
            "num_trajectories": int(len(episode_ids)),
        }
    }
    stats_path = json_path.with_name(json_path.stem + "_statistics.json")
    with stats_path.open("w") as f:
        json.dump(stats, f, indent=2)
    return stats_path


def parse_size(value: list[int] | None) -> tuple[int, int] | None:
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError("image size must be WIDTH HEIGHT")
    return int(value[0]), int(value[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--json-name", default=DEFAULT_JSON_NAME)
    parser.add_argument("--num-episodes", type=int, default=30)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--dataset-name", default="rlbench")
    parser.add_argument("--image-size", type=int, nargs=2, default=[384, 288], metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--include-tactile-images", action="store_true")
    parser.add_argument("--tactile-size", type=int, nargs=2, default=[240, 240], metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_root.exists() and args.overwrite:
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    hdf5_files = sorted(args.raw_dir.glob("*.hdf5"), key=lambda p: int(p.stem))
    if args.num_episodes is not None:
        hdf5_files = hdf5_files[: args.num_episodes]
    if not hdf5_files:
        raise FileNotFoundError(f"No HDF5 files found in {args.raw_dir}")

    json_dir = args.output_root / "json"
    image_root = args.output_root / "images" / args.json_name
    json_dir.mkdir(parents=True, exist_ok=True)
    image_root.mkdir(parents=True, exist_ok=True)

    json_path = json_dir / f"{args.json_name}.json"
    image_size = parse_size(args.image_size)
    tactile_size = parse_size(args.tactile_size)

    all_records = []
    for ep_idx, ep_path in enumerate(tqdm.tqdm(hdf5_files, desc="Converting Lift Can to T-Rex JSON")):
        all_records.extend(
            convert_episode(
                ep_path=ep_path,
                episode_index=ep_idx,
                image_root=image_root,
                instruction=args.instruction,
                image_size=image_size,
                include_tactile_images=args.include_tactile_images,
                tactile_size=tactile_size,
            )
        )

    with json_path.open("w") as f:
        json.dump(all_records, f, indent=2)
    stats_path = write_statistics(json_path, all_records, args.dataset_name)

    print(f">>> wrote JSON: {json_path}")
    print(f">>> wrote stats: {stats_path}")
    print(f">>> episodes: {len(hdf5_files)}")
    print(f">>> transitions: {len(all_records)}")
    print(f">>> action shape per sample: [{ACTION_CHUNK}, {ACTION_DIM}]")
    print(f">>> tactile images included: {args.include_tactile_images}")


if __name__ == "__main__":
    main()
