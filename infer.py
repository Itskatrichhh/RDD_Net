"""
Standalone CLI inference script for RDD-Net Multi-Domain Video Deraining.
Supports an input .mp4 video or a directory of sequential image frames.
"""
import os
import sys
import argparse
import cv2
import numpy as np
from PIL import Image
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from models.rdd import Net as RDD_Net


def load_frames_from_video(video_path: str):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def load_frames_from_dir(dir_path: str):
    files = sorted([f for f in os.listdir(dir_path) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
    frames = [np.asarray(Image.open(os.path.join(dir_path, f)).convert("RGB")) for f in files]
    return frames, 25.0


@torch.no_grad()
def derain_frames(frames: list, ckpt_path: str, n_frames: int = 7, device: str = "cuda:0", side_by_side: bool = False):
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    model = RDD_Net(num_channels=3, base_filter=256, feat=64, num_stages=3, n_resblock=2, nFrames=n_frames, scale_factor=4)
    obj = torch.load(ckpt_path, map_location="cpu")
    sd = obj["model_state"] if (isinstance(obj, dict) and "model_state" in obj) else obj
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model = model.to(dev).eval()

    tt = n_frames // 2
    T = len(frames)
    tensors = [torch.from_numpy(np.ascontiguousarray(f.astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0) for f in frames]

    outputs = []
    for t in range(T):
        x = tensors[t].to(dev)
        neis = []
        for off in range(-tt, tt + 1):
            if off == 0:
                continue
            idx = max(0, min(T - 1, t + off))
            neis.append(tensors[idx].to(dev))
        with torch.cuda.amp.autocast(enabled=(dev.type == "cuda")):
            pred_b, _, _ = model(x, neis, None)
        out_rgb = (np.clip(pred_b.squeeze(0).float().cpu().numpy().transpose(1, 2, 0), 0.0, 1.0) * 255.0).round().astype(np.uint8)
        if side_by_side:
            outputs.append(np.hstack([frames[t], out_rgb]))
        else:
            outputs.append(out_rgb)
    return outputs


def main():
    parser = argparse.ArgumentParser(description="RDD-Net Multi-Domain Video Deraining Inference")
    parser.add_argument("--input", required=True, help="Path to input .mp4 video or folder of ordered frames")
    parser.add_argument("--output", required=True, help="Path to output .mp4 video or output folder")
    parser.add_argument("--weights", default=os.path.join(ROOT, "weights", "stage2_best_inference.pth"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--side_by_side", action="store_true", help="Save Input | Restored side-by-side")
    args = parser.parse_args()

    if os.path.isdir(args.input):
        frames, fps = load_frames_from_dir(args.input)
    else:
        frames, fps = load_frames_from_video(args.input)
    if not frames:
        raise RuntimeError(f"No frames found at {args.input}")

    out_frames = derain_frames(frames, args.weights, device=args.device, side_by_side=args.side_by_side)

    if args.output.lower().endswith(".mp4"):
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        h, w = out_frames[0].shape[:2]
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in out_frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
    else:
        os.makedirs(args.output, exist_ok=True)
        for i, f in enumerate(out_frames, 1):
            cv2.imwrite(os.path.join(args.output, f"restored_{i:05d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    print(f"Saved {len(out_frames)} restored frames to {args.output}")


if __name__ == "__main__":
    main()
