#!/usr/bin/env python3
import argparse
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def import_runtime_deps():
    global cv2, np, torch, cudnn, dist, DDPMScheduler, Image, ssim
    global Conv2d, Parameter, Compose, pil_to_tensor, tqdm
    global DepthAnythingV2, MyResize, NormalizeImage, PrepareForNet
    global MarigoldPipeline, Stereo, recursive_load_config, generate_seed_sequence

    import cv2
    import numpy as np
    import torch
    import torch.backends.cudnn as cudnn
    import torch.distributed as dist
    from diffusers import DDPMScheduler
    from PIL import Image
    from skimage.metrics import structural_similarity as ssim
    from torch.nn import Conv2d
    from torch.nn.parameter import Parameter
    from torchvision.transforms import Compose
    from torchvision.transforms.functional import pil_to_tensor
    from tqdm import tqdm

    from depth.depth_anything_v2.dpt import DepthAnythingV2
    from depth.depth_anything_v2.util.transform import MyResize, NormalizeImage, PrepareForNet
    from marigold.marigold_pipeline import MarigoldPipeline
    from stereo.stereo_pipeline import Stereo
    from util.config_util import recursive_load_config
    from util.seeding import generate_seed_sequence


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Mono2Stereo on the mono2stereo test set.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Single-machine 8-GPU example:\n"
            "  torchrun --standalone --nproc_per_node=8 test_mono2stereo_dataset.py \\\n"
            "    --weights checkpoint/mono2stereo.ckpt \\\n"
            "    --depth_weights depth/checkpoints/depth_anything_vits14.pth \\\n"
            "    --sd_pretrained sd2-community/stable-diffusion-2 \\\n"
            "    --test_data ../SP_Data/mono2stereo-test \\\n"
            "    --output_dir ../SP_Data/test_results_mono2stereo\n"
        ),
    )
    parser.add_argument("--weights", type=str, default="checkpoint/mono2stereo.ckpt",
                        help="Mono2Stereo UNet checkpoint.")
    parser.add_argument("--depth_weights", type=str, default="depth/checkpoints/depth_anything_vits14.pth",
                        help="Depth Anything checkpoint. Updated default: depth_anything_vits14.pth.")
    parser.add_argument("--sd_pretrained", type=str, default="sd2-community/stable-diffusion-2",
                        help="Stable Diffusion 2 base model. Updated default: sd2-community/stable-diffusion-2.")
    parser.add_argument("--config", type=str, default="config/train_stereo.yaml")
    parser.add_argument("--test_data", type=str, default="../SP_Data/mono2stereo-test")
    parser.add_argument("--output_dir", type=str, default="../SP_Data/test_results_mono2stereo")
    parser.add_argument("--encoder", type=str, default="vits", choices=["vits", "vitb", "vitl", "vitg"])
    parser.add_argument("--eval_width", type=int, default=1280)
    parser.add_argument("--eval_height", type=int, default=800)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max samples per subset. None means all samples.")
    parser.add_argument("--save_images", action="store_true",
                        help="Save predicted right images. Metrics are always saved.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--denoising_steps", type=int, default=None)
    parser.add_argument("--processing_res", type=int, default=None)
    parser.add_argument("--match_input_res", action="store_true")
    return parser.parse_args()


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and torch.cuda.is_available():
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def cleanup_ddp(is_ddp):
    if is_ddp and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def all_reduce_sum(tensor):
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def gather_rows(rows, is_ddp, world_size):
    if not is_ddp:
        return rows
    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, rows)
    merged = []
    for part in gathered:
        merged.extend(part)
    return merged


def resolve_path(path, root):
    path = Path(path)
    return path if path.is_absolute() else (root / path).resolve()


def detect_edges(image, low, high):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return cv2.Canny(gray, low, high)


def edge_overlap(edge1, edge2):
    intersection = np.logical_and(edge1, edge2).sum()
    union = np.logical_or(edge1, edge2).sum()
    if union == 0:
        return 0.0
    return intersection / union


def compute_siou(pred, target, left):
    pred_uint8 = pred.astype(np.uint8)
    target_uint8 = target.astype(np.uint8)
    left_uint8 = left.astype(np.uint8)

    pred_edges = detect_edges(pred_uint8, 100, 200)
    right_edges = detect_edges(target_uint8, 100, 200)
    edge_overlap_gr = edge_overlap(pred_edges, right_edges)

    diff_gl = np.abs(pred.astype(np.float32) - left.astype(np.float32))
    diff_rl = np.abs(target.astype(np.float32) - left.astype(np.float32))
    if len(diff_gl.shape) == 3:
        diff_gl = cv2.cvtColor(diff_gl.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    if len(diff_rl.shape) == 3:
        diff_rl = cv2.cvtColor(diff_rl.astype(np.uint8), cv2.COLOR_BGR2GRAY)

    diff_gl_bin = np.zeros_like(diff_gl, dtype=np.uint8)
    diff_rl_bin = np.zeros_like(diff_rl, dtype=np.uint8)
    diff_gl_bin[diff_gl > 5] = 1
    diff_rl_bin[diff_rl > 5] = 1
    diff_overlap_grl = edge_overlap(diff_gl_bin, diff_rl_bin)

    return 0.75 * edge_overlap_gr + 0.25 * diff_overlap_grl


def eval_metrics(pred, target, left):
    diff = pred.astype(np.float32) - target.astype(np.float32)
    mse_err = np.mean(diff ** 2)
    rmse = np.sqrt(mse_err)
    psnr = 100.0 if rmse == 0 else 20 * np.log10(255.0 / rmse)

    min_dim = min(pred.shape[0], pred.shape[1])
    win_size = 7
    if win_size > min_dim:
        win_size = min_dim if min_dim % 2 == 1 else min_dim - 1
    if win_size < 3:
        raise ValueError(f"Image is too small for SSIM: min_dim={min_dim}")

    try:
        ssim_ret = ssim(pred, target, full=True, channel_axis=2, win_size=win_size)
    except TypeError:
        ssim_ret = ssim(pred, target, full=True, multichannel=True, win_size=win_size)
    ssim_value = ssim_ret[0] if isinstance(ssim_ret, tuple) else ssim_ret

    return {
        "psnr": float(psnr),
        "ssim": float(ssim_value),
        "siou": float(compute_siou(pred, target, left)),
    }


def load_unet_checkpoint(ckpt_path, unet):
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    weights = {}
    for key, value in state_dict.items():
        weights[key[len("module."):] if key.startswith("module.") else key] = value
    unet.load_state_dict(weights)


def replace_unet_conv_in_12(painter):
    weight = painter.unet.conv_in.weight.clone().repeat((1, 3, 1, 1)) * 0.33333
    bias = painter.unet.conv_in.bias.clone()
    new_conv_in = Conv2d(
        12,
        painter.unet.conv_in.out_channels,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
    )
    new_conv_in.weight = Parameter(weight)
    new_conv_in.bias = Parameter(bias)
    painter.unet.conv_in = new_conv_in
    painter.unet.config["in_channels"] = 12
    return painter


def pil_resize(path, size):
    with Image.open(path) as image:
        return image.convert("RGB").resize(size, Image.BILINEAR)


def collect_subsets(test_root, max_samples):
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
                candidates = sorted(right_dir.glob(left_path.stem + ".*"))
                if not candidates:
                    continue
                right_path = candidates[0]
            pairs.append((left_path, right_path))

        if max_samples is not None:
            pairs = pairs[:max_samples]
        if pairs:
            subsets.append((subset_dir.name, pairs))
    return subsets


def build_depth_transform():
    return Compose([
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


def build_model(args, root, device):
    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
    }

    cfg = recursive_load_config(str(resolve_path(args.config, root)))

    depth_weights = resolve_path(args.depth_weights, root)
    if not depth_weights.is_file():
        raise FileNotFoundError(f"Depth Anything weights not found: {depth_weights}")
    depth_model = DepthAnythingV2(**model_configs[args.encoder])
    depth_model.load_state_dict(torch.load(str(depth_weights), map_location="cpu"))
    depth_model = depth_model.to(device).eval()

    painter = MarigoldPipeline.from_pretrained(
        args.sd_pretrained,
        scale_invariant=True,
        shift_invariant=True,
    ).to(device)
    if painter.unet.config["in_channels"] != 12:
        painter = replace_unet_conv_in_12(painter)

    try:
        scheduler = DDPMScheduler.from_pretrained(args.sd_pretrained, subfolder="scheduler")
    except Exception:
        scheduler_path = root / "checkpoint" / "stable-diffusion-2" / "scheduler"
        scheduler = DDPMScheduler.from_pretrained(str(scheduler_path))

    runtime_args = SimpleNamespace(
        encoder=args.encoder,
        gpu=str(device),
        training_noise_scheduler=scheduler,
        cfg=cfg,
    )
    model = Stereo(depth_model=depth_model, painter=painter, args=runtime_args).to(device)

    weights = resolve_path(args.weights, root)
    if not weights.is_file():
        raise FileNotFoundError(f"Mono2Stereo checkpoint not found: {weights}")
    load_unet_checkpoint(weights, model.painter.unet)
    model.eval()

    return model, cfg


def make_generator(seed, sample_index, device):
    if seed is None:
        return None
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed) + int(sample_index))
    return generator


def run_mono2stereo(model, cfg, args, left_image, transform, device, generator):
    left_np = np.array(left_image, dtype=np.uint8)
    rgb_left_norm = pil_to_tensor(left_image).unsqueeze(0)
    rgb_left_norm = (rgb_left_norm / 255.0 * 2.0 - 1.0).to(device)

    rgb_for_depth = transform({"image": left_np.astype(np.float32) / 255.0})["image"]
    rgb_for_depth = torch.from_numpy(rgb_for_depth).unsqueeze(0).to(device)

    viewpoint_latent = model.generate_viewpoint(rgb_left_norm, rgb_for_depth)
    pipe_out = model.painter(
        left_image,
        viewpoint_latent,
        denoising_steps=args.denoising_steps or cfg.validation.denoising_steps,
        ensemble_size=cfg.validation.ensemble_size,
        processing_res=args.processing_res if args.processing_res is not None else cfg.validation.processing_res,
        match_input_res=args.match_input_res or bool(cfg.validation.match_input_res),
        generator=generator,
        batch_size=1,
        color_map=None,
        show_progress_bar=False,
        resample_method=cfg.validation.resample_method,
    )
    return pipe_out.right_visual


def main():
    args = parse_args()
    import_runtime_deps()

    root = Path(__file__).resolve().parent
    test_root = resolve_path(args.test_data, root)
    output_root = resolve_path(args.output_dir, root)
    if not test_root.is_dir():
        raise FileNotFoundError(f"Test data not found: {test_root}")

    is_ddp, rank, world_size, local_rank = setup_ddp()
    is_main = rank == 0

    if is_main:
        output_root.mkdir(parents=True, exist_ok=True)
    pred_root = output_root / "pred_right"
    if is_main and args.save_images:
        pred_root.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    if is_ddp:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    cudnn.benchmark = torch.cuda.is_available()

    model, cfg = build_model(args, root, device)
    transform = build_depth_transform()

    seed = args.seed
    if seed is None:
        seed = generate_seed_sequence(cfg.validation.init_seed, length=1).pop()

    eval_size = (args.eval_width, args.eval_height)
    subsets = collect_subsets(test_root, args.max_samples)
    if not subsets:
        raise RuntimeError(f"No test pairs found under {test_root}")

    if is_main:
        print(
            f"Evaluation mode: {'DDP' if is_ddp else 'single-device'} | "
            f"world_size={world_size} | device={device}"
        )
        print(f"Loaded depth weights: {resolve_path(args.depth_weights, root)}")
        print(f"Loaded SD2 base model: {args.sd_pretrained}")
        print(f"Loaded Mono2Stereo weights: {resolve_path(args.weights, root)}")

    total_metrics = {"psnr": 0.0, "ssim": 0.0, "siou": 0.0, "count": 0}
    subset_results = {}
    rows = []

    log_file_path = output_root / "mono2stereo_evaluation_results.txt"
    metrics_file_path = output_root / "mono2stereo_metrics_summary.json"
    csv_file_path = output_root / "mono2stereo_metrics.csv"

    if is_main:
        with open(log_file_path, "w", encoding="utf-8") as f:
            f.write("Mono2Stereo Evaluation Results\n")
            f.write(f"Weights: {resolve_path(args.weights, root)}\n")
            f.write(f"Depth weights: {resolve_path(args.depth_weights, root)}\n")
            f.write(f"SD pretrained: {args.sd_pretrained}\n")
            f.write(f"Eval resolution: {args.eval_width}x{args.eval_height}\n")
            f.write(f"World size: {world_size} (DDP={is_ddp})\n")
            f.write("=" * 80 + "\n")

    with torch.inference_mode():
        for subset, pairs in subsets:
            subset_metrics = {"psnr": 0.0, "ssim": 0.0, "siou": 0.0, "count": 0}
            if args.save_images:
                (pred_root / subset).mkdir(parents=True, exist_ok=True)
            if is_ddp:
                dist.barrier()

            indexed_pairs = list(enumerate(pairs))
            my_pairs = indexed_pairs[rank::world_size] if is_ddp else indexed_pairs

            pbar = tqdm(
                my_pairs,
                desc=f"[rank {rank}] Testing {subset}",
                dynamic_ncols=True,
                disable=not is_main,
            )
            for sample_index, (left_path, right_path) in pbar:
                left_image = pil_resize(left_path, eval_size)
                right_image = pil_resize(right_path, eval_size)
                left_np = np.array(left_image, dtype=np.uint8)
                right_np = np.array(right_image, dtype=np.uint8)

                generator = make_generator(seed, sample_index, device)
                pred_np = run_mono2stereo(model, cfg, args, left_image, transform, device, generator)

                if pred_np.shape[:2] != right_np.shape[:2]:
                    pred_np = np.array(Image.fromarray(pred_np).resize(eval_size, Image.BILINEAR), dtype=np.uint8)

                sample_metrics = eval_metrics(pred_np, right_np, left_np)

                if args.save_images:
                    Image.fromarray(pred_np).save(pred_root / subset / f"{left_path.stem}.png")

                for metric in ("psnr", "ssim", "siou"):
                    subset_metrics[metric] += sample_metrics[metric]
                subset_metrics["count"] += 1

                rows.append({
                    "subset": subset,
                    "image": left_path.name,
                    "rank": rank,
                    "psnr": sample_metrics["psnr"],
                    "ssim": sample_metrics["ssim"],
                    "siou": sample_metrics["siou"],
                })
                if is_main:
                    pbar.set_postfix({
                        "PSNR": f"{sample_metrics['psnr']:.2f}",
                        "SSIM": f"{sample_metrics['ssim']:.4f}",
                        "SIoU": f"{sample_metrics['siou']:.4f}",
                    })

            agg = torch.tensor(
                [
                    subset_metrics["psnr"],
                    subset_metrics["ssim"],
                    subset_metrics["siou"],
                    float(subset_metrics["count"]),
                ],
                dtype=torch.float64,
                device=device,
            )
            all_reduce_sum(agg)
            g_psnr, g_ssim, g_siou, g_cnt = agg.tolist()
            g_cnt = int(g_cnt)

            if g_cnt == 0:
                continue

            if is_main:
                msg = (
                    f"Subset: {subset:12s} | Count: {g_cnt:4d} | "
                    f"PSNR: {g_psnr/g_cnt:6.4f} | "
                    f"SSIM: {g_ssim/g_cnt:6.4f} | "
                    f"SIoU: {g_siou/g_cnt:6.4f}"
                )
                print(msg)
                with open(log_file_path, "a", encoding="utf-8") as f:
                    f.write(msg + "\n")

                subset_results[subset] = {
                    "count": g_cnt,
                    "psnr": g_psnr / g_cnt,
                    "ssim": g_ssim / g_cnt,
                    "siou": g_siou / g_cnt,
                }

                total_metrics["psnr"] += g_psnr
                total_metrics["ssim"] += g_ssim
                total_metrics["siou"] += g_siou
                total_metrics["count"] += g_cnt

    rows = gather_rows(rows, is_ddp, world_size)
    if is_main:
        rows.sort(key=lambda row: (row["subset"], row["image"], row["rank"]))

    c = total_metrics["count"] if is_main else 0
    if is_main and c > 0:
        overall = {
            "count": c,
            "psnr": total_metrics["psnr"] / c,
            "ssim": total_metrics["ssim"] / c,
            "siou": total_metrics["siou"] / c,
        }
        msg = (
            f"\n{'=' * 80}\n"
            f"Overall Average | Count: {c:4d} | "
            f"SIoU: {overall['siou']:6.4f} | "
            f"SSIM: {overall['ssim']:6.4f} | "
            f"PSNR: {overall['psnr']:6.4f}"
        )
        print(msg)
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

        with open(metrics_file_path, "w", encoding="utf-8") as f:
            json.dump({
                "weights": str(resolve_path(args.weights, root)),
                "depth_weights": str(resolve_path(args.depth_weights, root)),
                "sd_pretrained": args.sd_pretrained,
                "test_data": str(test_root),
                "eval_resolution": f"{args.eval_width}x{args.eval_height}",
                "subsets": subset_results,
                "overall": overall,
            }, f, indent=2, ensure_ascii=False)

        with open(csv_file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["subset", "image", "rank", "psnr", "ssim", "siou"])
            writer.writeheader()
            writer.writerows(rows)

    if is_main:
        print(f"Saved log: {log_file_path}")
        print(f"Saved summary: {metrics_file_path}")
        print(f"Saved csv: {csv_file_path}")
        if args.save_images:
            print(f"Saved predictions: {pred_root}")
    cleanup_ddp(is_ddp)


if __name__ == "__main__":
    main()
