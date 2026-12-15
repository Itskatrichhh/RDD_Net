"""
Generates pixel-aligned, temporally consistent synthetic rainy video sequences
from clean IRDE videos (DRDO_DATA_08-10/Videos) using RDD-Net Eq. (2) synthesis.

Saves into processed_data/IRDE_Temporal_Synth/{train,val}/<seq_id>/
with clean separation of source scene videos between train and val.
"""
import os
import sys
import cv2
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from synthetic.rain_synthesis import synthesize_temporal_rain_sequence, save_synthetic_sequence
VID_DIR = os.path.join(ROOT, "DRDO_DATA_08-10", "Videos")
OUT_DIR = os.path.join(ROOT, "processed_data", "IRDE_Temporal_Synth")

# Verified clean source videos from DRDO_DATA_08-10/Videos (split strictly by video ID)
TRAIN_SOURCES = ["C0007.MP4", "C0014.MP4", "C0022.MP4", "C0030.MP4"]
VAL_SOURCES = ["C0042.MP4"]


def load_frames(mp4_path, start_frame=0, num_frames=40, target_size=(640, 360)):
    cap = cv2.VideoCapture(mp4_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    while len(frames) < num_frames:
        ret, fr = cap.read()
        if not ret:
            break
        fr = cv2.resize(fr, target_size, interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    specs = [
        ("light", "preserve", "static", "rgb"),
        ("medium", "low_light", "static", "rgb"),
        ("heavy", "preserve", "pan", "rgb"),
        ("dense", "night", "pan", "mwir"),
        ("medium", "preserve", "static", "swir"),
        ("heavy", "low_light", "static", "snir"),
        ("medium", "night", "static", "rgb"),
    ]
    manifest = []
    for split, sources in [("train", TRAIN_SOURCES), ("val", VAL_SOURCES)]:
        sp_out = os.path.join(OUT_DIR, split)
        os.makedirs(sp_out, exist_ok=True)
        for vid_idx, vid_name in enumerate(sources):
            vp = os.path.join(VID_DIR, vid_name)
            if not os.path.exists(vp):
                continue
            for s_idx, (intensity, lighting, cam, modality) in enumerate(specs):
                seq_id = f"{os.path.splitext(vid_name)[0]}_{intensity}_{lighting}_{cam}_{modality}"
                seq_out = os.path.join(sp_out, seq_id)
                if os.path.exists(os.path.join(seq_out, "metadata.json")):
                    continue
                frames = load_frames(vp, start_frame=s_idx * 40, num_frames=36, target_size=(640, 360))
                if len(frames) < 15:
                    continue
                syn = synthesize_temporal_rain_sequence(
                    frames,
                    intensity=intensity,
                    lighting=lighting,
                    camera_motion=cam,
                    modality=modality,
                    seed=1000 + vid_idx * 10 + s_idx,
                )
                syn["metadata"]["scene_id"] = os.path.splitext(vid_name)[0]
                syn["metadata"]["source_video"] = vid_name
                syn["metadata"]["split"] = split
                save_synthetic_sequence(seq_out, syn)
                manifest.append(syn["metadata"])
                print(f"[IRDE Synth] Saved {split}/{seq_id} ({len(frames)} frames)", flush=True)

    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Done. Generated {len(manifest)} new sequences in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
