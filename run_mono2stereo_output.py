#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace


DEFAULT_TEST_DATA = Path("..") / "mono2stereo-test"
DEFAULT_OUTPUT_DIR = Path("Mono2StereoOutput")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def import_runtime_deps():
    global cv2, np, torch, cudnn, DDPMScheduler, Image, Conv2d, Parameter
    global Compose, pil_to_tensor, tqdm, metrics, DepthAnythingV2
    global MyResize, NormalizeImage, PrepareForNet, MarigoldPipeline, Stereo
    global recursive_load_config, generate_seed_sequence

    import cv2
    import numpy as np
    import torch
    import torch.backends.cudnn as cudnn
    from diffusers import DDPMScheduler
    from PIL import Image
    from torch.nn import Conv2d
    from torch.nn.parameter import Parameter
    from torchvision.transforms import Compose
    from torchvision.transforms.functional import pil_to_tensor
    from tqdm import tqdm

    import utils_depth.metrics as metrics
    from depth.depth_anything_v2.dpt import DepthAnythingV2
    from depth.depth_anything_v2.util.transform import MyResize, NormalizeImage, PrepareForNet
    from marigold.marigold_pipeline import MarigoldPipeline
    from stereo.stereo_pipeline import Stereo
    from util.config_util import recursive_load_config
    from util.seeding import generate_seed_sequence


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Mono2Stereo on mono2stereo-test and save predictions plus visual comparisons."
    )
    parser.add_argument("--weights", type=Path, default=Path("checkpoints") / "mono2stereo.ckpt")
    parser.add_argument("--test_data", type=Path, default=DEFAULT_TEST_DATA)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config", type=Path, default=Path("config") / "train_stereo.yaml")
    parser.add_argument("--base_ckpt_dir", type=Path, default=Path("checkpoint"))
    parser.add_argument("--sd_pretrained", type=str, default="sd2-community/stable-diffusion-2")
    parser.add_argument("--encoder", type=str, default="vits", choices=["vits", "vitb", "vitl", "vitg"])
    parser.add_argument("--depth_weights", type=Path, default=None)
    parser.add_argument("--eval_width", type=int, default=1280)
    parser.add_argument("--eval_height", type=int, default=800)
    parser.add_argument("--model_width", type=int, default=1280)
    parser.add_argument("--model_height", type=int, default=800)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max_samples", type=int, default=0, help="0 means all samples.")
    parser.add_argument("--denoising_steps", type=int, default=None)
    parser.add_argument("--processing_res", type=int, default=None)
    parser.add_argument("--match_input_res", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_path(path: Path, root: Path) -> Path:
    return path if path.is_absolute() else (root / path).resolve()


def relative_or_abs(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def find_weights(path: Path, root: Path) -> Path:
    candidate = resolve_path(path, root)
    if candidate.is_file():
        return candidate

    fallback = resolve_path(Path("checkpoint") / path.name, root)
    if fallback.is_file():
        print(f"[WARN] {candidate} not found, using {fallback}")
        return fallback

    ckpt_dir = resolve_path(path.parent, root)
    if ckpt_dir.is_dir():
        ckpts = sorted([p for p in ckpt_dir.iterdir() if p.suffix.lower() in {".ckpt", ".pth", ".pt"}])
        if len(ckpts) == 1:
            print(f"[WARN] {candidate} not found, using the only checkpoint in {ckpt_dir}: {ckpts[0]}")
            return ckpts[0]

    raise FileNotFoundError(f"Checkpoint not found: {candidate}")


def load_model(ckpt_path: Path, model: torch.nn.Module):
    ckpt_dict = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(ckpt_dict, dict) and ("model" in ckpt_dict or "optimizer" in ckpt_dict):
        state_dict = ckpt_dict["model"]
    else:
        state_dict = ckpt_dict

    weights = {}
    for key, value in state_dict.items():
        weights[key[7:] if key.startswith("module.") else key] = value

    model.load_state_dict(weights)
    print(f"Loaded Mono2Stereo UNet weights from: {ckpt_path}")
    if isinstance(ckpt_dict, dict) and ckpt_dict.get("best_mse"):
        return ckpt_dict["best_mse"]
    return None


def replace_unet_conv_in_12(painter: MarigoldPipeline):
    old_weight = painter.unet.conv_in.weight.clone()
    old_bias = painter.unet.conv_in.bias.clone()
    new_weight = old_weight.repeat((1, 3, 1, 1)) * 0.33333
    new_conv_in = Conv2d(
        12,
        painter.unet.conv_in.out_channels,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
    )
    new_conv_in.weight = Parameter(new_weight)
    new_conv_in.bias = Parameter(old_bias)
    painter.unet.conv_in = new_conv_in
    painter.unet.config["in_channels"] = 12
    return painter


def collect_pairs(test_root: Path, max_samples: int):
    subsets = []
    for subset_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        left_dir = subset_dir / "left"
        right_dir = subset_dir / "right"
        if not left_dir.is_dir() or not right_dir.is_dir():
            continue

        pairs = []
        for left_path in sorted(p for p in left_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            right_path = right_dir / left_path.name
            if not right_path.exists():
                candidates = sorted(right_dir.glob(f"{left_path.stem}.*"))
                if not candidates:
                    continue
                right_path = candidates[0]
            pairs.append((left_path, right_path))

        if max_samples > 0:
            pairs = pairs[:max_samples]
        if pairs:
            subsets.append((subset_dir.name, pairs))
    return subsets


def pil_resize(path: Path, size):
    with Image.open(path) as img:
        return img.convert("RGB").resize(size, Image.BILINEAR)


def make_depth_tensor(rgb_np: np.ndarray, transform, device: torch.device):
    rgb_for_depth = transform({"image": rgb_np.astype(np.float32) / 255.0})["image"]
    return torch.from_numpy(rgb_for_depth).unsqueeze(0).to(device)


def add_label(img, title, metrics_text=None):
    canvas = img.copy()
    bar_h = 44 if metrics_text is None else 72
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], bar_h), (0, 0, 0), -1)
    canvas = cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0)
    cv2.putText(canvas, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    if metrics_text:
        cv2.putText(canvas, metrics_text, (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def make_visualization(left, pred, right, sample_metrics):
    overlay = cv2.addWeighted(pred, 0.5, right, 0.5, 0.0)
    metrics_text = (
        f"PSNR {sample_metrics['psnr']:.2f} dB   "
        f"SSIM {sample_metrics['ssim']:.4f}   "
        f"SIoU {sample_metrics['siou']:.4f}"
    )
    panels = [
        add_label(left, "Left"),
        add_label(pred, "Pred Right", metrics_text),
        add_label(right, "GT Right"),
        add_label(overlay, "Pred / GT Overlay"),
        add_label(cv2.absdiff(pred, right), "Abs Difference"),
    ]
    return np.concatenate(panels, axis=1)


def build_model(args, root: Path, device: torch.device):
    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
    }

    cfg = recursive_load_config(str(resolve_path(args.config, root)))
    base_ckpt_dir = resolve_path(args.base_ckpt_dir, root)
    cfg_scheduler = cfg.trainer.training_noise_scheduler.pretrained_path
    scheduler_path = base_ckpt_dir / cfg_scheduler / "scheduler"
    runtime_args = SimpleNamespace(
        encoder=args.encoder,
        base_ckpt_dir=str(base_ckpt_dir),
        training_noise_scheduler=DDPMScheduler.from_pretrained(str(scheduler_path)),
        cfg=cfg,
    )

    if args.depth_weights is None:
        depth_ckpt_dir = root / "depth" / "checkpoints"
        depth_weight_candidates = [
            depth_ckpt_dir / f"depth_anything_v2_{args.encoder}.pth",
            depth_ckpt_dir / f"depth_anything_{args.encoder}14.pth",
            depth_ckpt_dir / f"depth_anything_{args.encoder}.pth",
        ]
        depth_weights = next((p for p in depth_weight_candidates if p.is_file()), depth_weight_candidates[0])
    else:
        depth_weights = resolve_path(args.depth_weights, root)
    if not depth_weights.is_file():
        raise FileNotFoundError(f"Depth Anything weights not found: {depth_weights}")

    depth_model = DepthAnythingV2(**model_configs[args.encoder])
    depth_model.load_state_dict(torch.load(str(depth_weights), map_location="cpu"))
    depth_model = depth_model.to(device).eval()

    sd_pretrained = str(resolve_path(Path(args.sd_pretrained), root)) if Path(args.sd_pretrained).exists() else args.sd_pretrained
    painter = MarigoldPipeline.from_pretrained(sd_pretrained, scale_invariant=True, shift_invariant=True).to(device)
    if painter.unet.config["in_channels"] != 12:
        painter = replace_unet_conv_in_12(painter)

    model = Stereo(depth_model=depth_model, painter=painter, args=runtime_args).to(device)
    load_model(find_weights(args.weights, root), model.painter.unet)
    model.eval()
    return model, cfg


def run_one(model, cfg, left_eval: Image.Image, model_size, eval_size, transform, device, generator, args):
    left_model = left_eval.resize(model_size, Image.BILINEAR)
    left_model_np = np.array(left_model, dtype=np.uint8)
    rgb_left_norm = pil_to_tensor(left_model).unsqueeze(0)
    rgb_left_norm = (rgb_left_norm / 255.0 * 2.0 - 1.0).to(device)
    rgb_for_depth = make_depth_tensor(left_model_np, transform, device)

    denoising_steps = args.denoising_steps or cfg.validation.denoising_steps
    processing_res = args.processing_res if args.processing_res is not None else cfg.validation.processing_res
    match_input_res = args.match_input_res or bool(cfg.validation.match_input_res)

    viewpoint_latent = model.generate_viewpoint(rgb_left_norm, rgb_for_depth)
    pipe_out = model.painter(
        left_model,
        viewpoint_latent,
        denoising_steps=denoising_steps,
        ensemble_size=cfg.validation.ensemble_size,
        processing_res=processing_res,
        match_input_res=match_input_res,
        generator=generator,
        batch_size=1,
        color_map=None,
        show_progress_bar=False,
        resample_method=cfg.validation.resample_method,
    )

    pred = pipe_out.right_visual
    if pred.shape[1] != eval_size[0] or pred.shape[0] != eval_size[1]:
        pred = np.array(Image.fromarray(pred).resize(eval_size, Image.BILINEAR), dtype=np.uint8)
    return pred


def main():
    args = parse_args()
    import_runtime_deps()

    root = Path(__file__).resolve().parent
    test_root = resolve_path(args.test_data, root)
    output_root = resolve_path(args.output_dir, root)
    if not test_root.is_dir():
        raise FileNotFoundError(f"Test data not found: {test_root}")

    pred_root = output_root / "pred_right"
    vis_root = output_root / "visualizations"
    pred_root.mkdir(parents=True, exist_ok=True)
    vis_root.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    cudnn.benchmark = torch.cuda.is_available()
    model, cfg = build_model(args, root, device)

    seed = args.seed
    if seed is None:
        val_seed_ls = generate_seed_sequence(cfg.validation.init_seed, length=1)
        seed = val_seed_ls.pop()
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    transform = Compose([
        MyResize(
            width=518,
            height=518,
            resize_target=False,
            keep_aspect_ratio=True,
            ensure_multiple_of=14,
            resize_method="lower_bound",
            image_interpolation_method=cv2.INTER_CUBIC,
        ),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])

    subsets = collect_pairs(test_root, args.max_samples)
    if not subsets:
        raise RuntimeError(f"No left/right pairs found under {test_root}")

    eval_size = (args.eval_width, args.eval_height)
    model_size = (args.model_width, args.model_height)
    rows = []
    total = sum(len(pairs) for _, pairs in subsets)
    pbar = tqdm(total=total, desc="Testing Mono2Stereo", dynamic_ncols=True)

    with torch.inference_mode():
        for subset, pairs in subsets:
            (pred_root / subset).mkdir(parents=True, exist_ok=True)
            (vis_root / subset).mkdir(parents=True, exist_ok=True)
            for left_path, right_path in pairs:
                out_name = f"{left_path.stem}.png"
                pred_path = pred_root / subset / out_name
                vis_path = vis_root / subset / f"{left_path.stem}_vis.jpg"

                left_eval_img = pil_resize(left_path, eval_size)
                right_eval_img = pil_resize(right_path, eval_size)
                left_np = np.array(left_eval_img, dtype=np.uint8)
                right_np = np.array(right_eval_img, dtype=np.uint8)

                pred_np = run_one(model, cfg, left_eval_img, model_size, eval_size, transform, device, generator, args)
                sample_metrics = metrics.eval_stereo(pred_np, right_np, left_np)

                if args.overwrite or not pred_path.exists():
                    Image.fromarray(pred_np).save(pred_path)
                if args.overwrite or not vis_path.exists():
                    Image.fromarray(make_visualization(left_np, pred_np, right_np, sample_metrics)).save(vis_path, quality=92)

                rows.append({
                    "subset": subset,
                    "name": left_path.name,
                    "left": relative_or_abs(left_path, root.parent),
                    "right": relative_or_abs(right_path, root.parent),
                    "pred_right": relative_or_abs(pred_path, root),
                    "visualization": relative_or_abs(vis_path, root),
                    "psnr": sample_metrics["psnr"],
                    "ssim": sample_metrics["ssim"],
                    "siou": sample_metrics["siou"],
                })
                pbar.update(1)
    pbar.close()

    csv_path = output_root / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    subset_summary = {}
    for subset, _ in subsets:
        vals = [r for r in rows if r["subset"] == subset]
        subset_summary[subset] = {
            "count": len(vals),
            "psnr": float(np.mean([r["psnr"] for r in vals])),
            "ssim": float(np.mean([r["ssim"] for r in vals])),
            "siou": float(np.mean([r["siou"] for r in vals])),
        }

    summary = {
        "test_data": relative_or_abs(test_root, root.parent),
        "output_dir": relative_or_abs(output_root, root),
        "eval_size": {"width": args.eval_width, "height": args.eval_height},
        "model_size": {"width": args.model_width, "height": args.model_height},
        "overall": {
            "count": len(rows),
            "psnr": float(np.mean([r["psnr"] for r in rows])),
            "ssim": float(np.mean([r["ssim"] for r in rows])),
            "siou": float(np.mean([r["siou"] for r in rows])),
        },
        "subsets": subset_summary,
    }
    with open(output_root / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary["overall"], indent=2))
    print(f"Saved predictions to: {pred_root}")
    print(f"Saved visualizations to: {vis_root}")
    print(f"Saved metrics to: {csv_path}")


if __name__ == "__main__":
    main()
