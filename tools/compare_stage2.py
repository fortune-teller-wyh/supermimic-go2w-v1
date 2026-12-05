# SPDX-License-Identifier: MIT
"""Compare Stage-2 active-suspension evaluation runs (table, grouped plots, and 2x2 side-by-side MP4)."""

from __future__ import annotations

import argparse
import json
import os

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_run(name: str, folder: str) -> dict:
    mpath = os.path.join(folder, "eval_metrics.json")
    if not os.path.exists(mpath):
        raise FileNotFoundError(f"Missing metrics for '{name}': {mpath}")
    with open(mpath) as f:
        metrics = json.load(f)
    vpath = os.path.join(folder, "eval_video.mp4")
    return {"name": name, "dir": folder, "metrics": metrics, "video": vpath if os.path.exists(vpath) else None}


def build_summary_markdown(runs: list[dict]) -> str:
    lines = [
        "# Stage 2 Active Suspension Comparison (5-Scenario Undulating Terrain Suite)",
        "",
        "## Overall Mean Metrics",
        "",
        "| Method | `vx_rmse` (m/s) | `wz_rmse` (rad/s) | `height_rmse` (m) | `tilt_rms` (deg) | `a_back_rms` (m/s^2) | **`a_back_z_rms`** (m/s^2) | **`a_back_p95`** (m/s^2) | `a_back_err_rms` (m/s^2) | `hip_dev_rms` (deg) | `leg_dev_rms` (deg) | Survival |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in runs:
        o = r["metrics"]["_overall"]
        hip_val = o.get("hip_dev_rms_deg")
        hip_str = f"`{hip_val:.2f}`" if hip_val is not None else "—"
        leg_deg = o.get("leg_dev_rms_deg", 0.0)
        lines.append(
            f"| {r['name']} | `{o['vx_rmse']:.3f}` | `{o['wz_rmse']:.3f}` | `{o['height_rmse']:.4f}` | "
            f"`{o['tilt_rms_deg']:.2f}` | `{o['a_back_rms']:.3f}` | **`{o['a_back_z_rms']:.3f}`** | "
            f"**`{o['a_back_p95']:.2f}`** | `{o['a_back_err_rms']:.3f}` | {hip_str} | `{leg_deg:.2f}` | `{o['survival_rate']*100:.0f}%` |"
        )

    scenarios = [k for k in runs[0]["metrics"].keys() if not k.startswith("_")]
    lines += ["", "## Per-Scenario `a_back_z_rms` (m/s^2) & `tilt_rms_deg` (deg)", ""]
    header = "| Scenario | " + " | ".join(r["name"] for r in runs) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in runs) + " |"
    lines += [header, sep]
    for sc in scenarios:
        cells = []
        for r in runs:
            m = r["metrics"][sc]
            s_flag = "" if m["survived"] else " [FAIL]"
            cells.append(f"`az={m['a_back_z_rms']:.2f} / tilt={m['tilt_rms_deg']:.1f}°`{s_flag}")
        lines.append(f"| `{sc}` | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def build_comparison_plot(runs: list[dict], out_path: str) -> None:
    scenarios = [k for k in runs[0]["metrics"].keys() if not k.startswith("_")]
    x = np.arange(len(scenarios) + 1)
    labels = scenarios + ["OVERALL"]
    width = 0.78 / max(len(runs), 1)
    colors = ["#7f8c8d", "#e67e22", "#2980b9", "#27ae60"]

    plot_specs = [
        ("a_back_z_rms", "Vertical Back Accel RMS (m/s^2) [lower is better]"),
        ("a_back_p95", "Peak Back Accel P95 (m/s^2) [lower is better]"),
        ("tilt_rms_deg", "Body Tilt RMS (deg) [lower is better]"),
        ("wz_rmse", "Yaw Rate Tracking RMSE (rad/s) [lower is better]"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, (key, title) in zip(axes.flat, plot_specs):
        for i, r in enumerate(runs):
            vals = [r["metrics"][sc][key] for sc in scenarios] + [r["metrics"]["_overall"][key]]
            offset = (i - 0.5 * (len(runs) - 1)) * width
            bars = ax.bar(x + offset, vals, width=width, label=r["name"], color=colors[i % len(colors)], alpha=0.9)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7, rotation=0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_grid_video(runs: list[dict], out_path: str, fps: int = 25) -> None:
    vids = [r for r in runs if r["video"] is not None]
    if len(vids) < 2:
        return
    readers = [imageio.get_reader(r["video"]) for r in vids]
    try:
        n_frames = min(r.count_frames() for r in readers)
    except Exception:
        n_frames = 1000

    # Tile up to 4 videos in 2x2 (or 1xN if <=2)
    n = min(len(readers), 4)
    cols = 2
    rows = 1 if n <= 2 else 2
    tile_w, tile_h = 640, 360

    out_frames = []
    for fi in range(n_frames):
        tiles = []
        ok = True
        for i in range(n):
            try:
                fr = readers[i].get_data(fi)
            except Exception:
                ok = False
                break
            fr = cv2.resize(fr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            tiles.append(fr)
        if not ok:
            break
        while len(tiles) < rows * cols:
            tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
        row_imgs = [np.concatenate(tiles[r * cols : (r + 1) * cols], axis=1) for r in range(rows)]
        out_frames.append(np.concatenate(row_imgs, axis=0))

    for rd in readers:
        rd.close()
    if out_frames:
        imageio.mimsave(out_path, out_frames, fps=fps, macro_block_size=None)
        print(f"[compare] saved tiled comparison video ({len(out_frames)} frames): {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Stage-2 evaluation folders")
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="List of label=dir pairs, e.g. Baseline=eval_stage2_baseline Stage1Flat=eval_stage2_stage1flat",
    )
    parser.add_argument("--out_dir", type=str, default="eval_stage2_compare")
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    runs = []
    for item in args.runs:
        if "=" not in item:
            raise SystemExit(f"Expected label=dir, got '{item}'")
        label, folder = item.split("=", 1)
        runs.append(load_run(label, folder))

    md = build_summary_markdown(runs)
    md_path = os.path.join(args.out_dir, "summary.md")
    with open(md_path, "w") as f:
        f.write(md)
    print(md)

    js_path = os.path.join(args.out_dir, "summary.json")
    with open(js_path, "w") as f:
        json.dump({r["name"]: r["metrics"] for r in runs}, f, indent=2)

    plot_path = os.path.join(args.out_dir, "comparison.png")
    build_comparison_plot(runs, plot_path)
    print(f"[compare] saved comparison plot: {plot_path}", flush=True)

    vid_path = os.path.join(args.out_dir, "comparison_2x2.mp4")
    build_grid_video(runs, vid_path, fps=args.fps)


if __name__ == "__main__":
    main()
