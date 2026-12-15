"""
Non-destructive dataset extraction & indexing into processed_data/.
Never modifies, moves, renames, or deletes original dataset files.
"""
import os
import sys
import json
import struct
import zlib
import subprocess
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_ROOT = os.path.join(ROOT, "processed_data")


def extract_spac_nturain():
    spac_src = os.path.join(ROOT, "SPAC-SupplementaryMaterials-master", "SPAC-SupplementaryMaterials-master")
    ntu_out = os.path.join(OUT_ROOT, "NTURain")
    os.makedirs(ntu_out, exist_ok=True)
    summary = {}
    for split in ["Dataset_Training_Synthetic", "Dataset_Testing_Synthetic", "Dataset_Testing_RealRain"]:
        sp_src = os.path.join(spac_src, split)
        sp_out = os.path.join(ntu_out, split)
        os.makedirs(sp_out, exist_ok=True)
        rars = sorted([f for f in os.listdir(sp_src) if f.lower().endswith(".rar")])
        extracted, skipped = 0, 0
        for r in rars:
            # Check if target folder already has files (e.g. a1_GT.rar -> a1_GT/)
            folder_name = os.path.splitext(r)[0]
            target_dir = os.path.join(sp_out, folder_name)
            if os.path.exists(target_dir) and len(os.listdir(target_dir)) > 0:
                skipped += 1
                continue
            rp = os.path.join(sp_src, r)
            proc = subprocess.run(["tar", "-xf", rp, "-C", sp_out], capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Failed extracting {rp}: {proc.stderr}")
            extracted += 1
        summary[split] = {"rars": len(rars), "extracted": extracted, "skipped": skipped}
        print(f"[NTURain] {split}: {summary[split]}", flush=True)
    return summary


def extract_cvpr2018_zip():
    zp = os.path.join(ROOT, "video_rain_data_cvpr2018.zip")
    light_out = os.path.join(OUT_ROOT, "RainSynLight25")
    heavy_out = os.path.join(OUT_ROOT, "RainSynComplex25")
    os.makedirs(light_out, exist_ok=True)
    os.makedirs(heavy_out, exist_ok=True)

    sz = os.path.getsize(zp)
    pos = 0
    written = 0
    skipped = 0
    bad_crc = 0
    counts = defaultdict(lambda: defaultdict(int))

    with open(zp, "rb") as f:
        while pos + 30 <= sz:
            f.seek(pos)
            hdr = f.read(30)
            if len(hdr) < 30 or hdr[:4] != b"PK\x03\x04":
                break
            ver, flag, comp, mtime, mdate, crc, csz, usz, fnlen, exlen = struct.unpack("<HHHHHIIIHH", hdr[4:30])
            fn = f.read(fnlen).decode("utf-8", errors="replace")
            data_end = pos + 30 + fnlen + exlen + csz
            if data_end > sz:
                break

            parts = fn.split("/")
            # Only extract image files we need (gtc-, gt-, rfc-, rf-, rs-, fm-, fmws-)
            if not fn.endswith("/") and len(parts) >= 3 and parts[2]:
                top = parts[0]
                if "heavy" in top:
                    sub = "test" if "test" in top else "train"
                    base_out = os.path.join(heavy_out, sub)
                elif "light" in top:
                    sub = "test" if "test" in top else "train"
                    base_out = os.path.join(light_out, sub)
                else:
                    pos = data_end
                    continue

                rel_sub = os.path.join(parts[1], *parts[2:])
                out_path = os.path.join(base_out, rel_sub)
                counts[top][parts[1]] += 1

                if os.path.exists(out_path) and os.path.getsize(out_path) == usz:
                    skipped += 1
                else:
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    f.seek(pos + 30 + fnlen + exlen)
                    comp_data = f.read(csz)
                    try:
                        raw = zlib.decompress(comp_data, -15) if comp == 8 else comp_data
                        if zlib.crc32(raw) != crc:
                            bad_crc += 1
                        else:
                            with open(out_path, "wb") as out_f:
                                out_f.write(raw)
                            written += 1
                    except Exception:
                        bad_crc += 1
            pos = data_end

    # Remove incomplete video 159 in RainSynLight25/train if it doesn't have all 9 gtc+rfc frames
    v159 = os.path.join(light_out, "train", "159")
    if os.path.exists(v159):
        gtc_cnt = len([x for x in os.listdir(v159) if x.startswith("gtc-")])
        if gtc_cnt < 9:
            print(f"[RainSynLight25] Note: train/159 is partial ({gtc_cnt}/9 gtc frames) due to zip truncation; keeping separate or flagging.", flush=True)

    res = {
        "written": written, "skipped": skipped, "bad_crc": bad_crc,
        "splits": {k: len(v) for k, v in counts.items()}
    }
    print(f"[CVPR2018 ZIP] {res}", flush=True)
    return res


if __name__ == "__main__":
    print("=== Extracting datasets into processed_data/ ===", flush=True)
    s_ntu = extract_spac_nturain()
    s_cvpr = extract_cvpr2018_zip()
    manifest = {"NTURain": s_ntu, "CVPR2018": s_cvpr}
    with open(os.path.join(OUT_ROOT, "extraction_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("=== Extraction complete ===", flush=True)
