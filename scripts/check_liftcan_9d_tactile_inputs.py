#!/usr/bin/env python
"""Lightweight preflight checks for the LiftCan 9D tactile JSON path.

This intentionally avoids constructing the full Qwen3-VL/T-Rex model, so it can
run while all GPUs are busy. It verifies:
  * Qwen processor loads from the local base-model directory.
  * T-Rex JSON + statistics have the expected LiftCan 9D shapes.
  * SftDataset.collate_fn can produce a training batch with tactile deform
    images and dummy F6 history for the embedded VQ-VAE path.
"""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

from transformers import AutoProcessor

from train import SftDataset


class _PrintOnlyAccelerator:
    def print(self, *args, **kwargs):
        print(*args, **kwargs)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="/data/bobo/Qwen3-VL-2B-Instruct")
    p.add_argument(
        "--data-path",
        default="/data/bobo/T-Rex/data/liftcan_trex_tactile/json/liftcan_30_trex_9d_tactile_train.json",
    )
    p.add_argument("--batch-size", type=int, default=2)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.data_path) as f:
        rows = json.load(f)
    if not rows:
        raise RuntimeError(f"empty JSON: {args.data_path}")
    s0 = rows[0]
    print(f"samples={len(rows)}")
    print(f"action_shape={len(s0['action'])}x{len(s0['action'][0])}")
    print(f"state_fast_len={len(s0['state_fast'])}")
    print(f"tactile_f6_len={len(s0['tactile_f6'])}")
    print(f"tactile_deform_len={len(s0['tactile_image_deform'])}")

    stats_path = args.data_path.replace(".json", "_statistics.json")
    with open(stats_path) as f:
        stats = json.load(f)
    key = next(iter(stats))
    block = stats[key]
    print(f"stats_key={key}")
    print(f"stats_action_shape={len(block['action']['q01'])}x{len(block['action']['q01'][0])}")
    print(f"stats_state_len={len(block['state']['q01'])}")
    print(f"stats_tactile_f6_len={len(block['tactile_f6']['q01'])}")

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    print("processor=ok")

    cfg = SimpleNamespace(
        data_path=args.data_path,
        action_dim=9,
        image_size=(384, 288),
        use_tactile_vec=0,
        use_tactile_deform=1,
        use_tactile_vqvae=0,
        vqvae_window=16,
        use_robot_state=0,
        use_flare=0,
        n_flare_steps=0,
        flare_frame_stride=4,
    )
    ds = SftDataset(cfg, processor, _PrintOnlyAccelerator())
    batch = [ds[i] for i in range(min(args.batch_size, len(ds)))]
    out = ds.collate_fn(batch)

    def shape(name):
        x = out.get(name)
        return None if x is None else tuple(x.shape)

    print(f"batch_input_ids={shape('input_ids')}")
    print(f"batch_pixel_values={shape('pixel_values')}")
    print(f"batch_noisy_actions={shape('noisy_actions')}")
    print(f"batch_target={shape('target')}")
    print(f"batch_tactile_deforms={shape('tactile_deforms')}")
    print(f"batch_tactile_f6_history={shape('tactile_f6_history')}")
    print("preflight=ok")


if __name__ == "__main__":
    main()
