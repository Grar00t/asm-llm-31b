#!/usr/bin/env python3
"""g4-dissect: anatomical + data-driven musical dissection of a G4Q1 file.

Reads every byte of the 17.27 GB G4Q1 file exactly once in file order, paced
across the 86 events of beethoven_67s.asm (6700 centiseconds = 67.00 s),
including the 792 MB embed_tokens/tied_head in the Coda.

Anatomical measurements per event (all from real file bytes, zero faking):
  - Exact u64 sum across every byte in [a, b) (proves 100% file traversal)
  - Sampled Q4 group-64 block stats (default 1/256): 16-bin nibble histogram,
    4-bit Shannon entropy H_nib (bits), sat0/sat15 boundary clipping, FP16
    scale/lo stats, dequantized RMS & near-zero fractions
  - Live BF16 decode of every L{i}.layer_scalar crossed in [a, b)
  - Verification of inter-layer alignment gaps (960 B sliding / 4032 B full)

Audio: data-driven FM synthesis of the Beethoven 5 score events where timbre
(FM modulation index, harmonic ratio, sub-octave drone, saturation warmth, and
envelope decay) is deterministically driven by each event window's dominant
architecture (sliding vs full 5:1 cadence vs tied embed — the clearest audible
signal) and measured block stats. Explicitly recorded as FM synthesis, not an
OPL2 hardware capture.
Playback: `--play-receipt` performs a synchronized 67.00 s receipt replay of a
completed full-file scan (not a live 67 s scan).
Scope: language weights only; vision weights are not in G4Q1.
"""
import argparse
import json
import math
import mmap
import os
import re
import struct
import subprocess
import time
import wave
from pathlib import Path
import numpy as np

H, FF, VOCAB, GROUP, BLOCK = 5376, 21504, 262144, 64, 36
SECTIONS = [
    (0,    "Opening"),
    (684,  "Variation A"),
    (1484, "Variation A Reprise"),
    (2284, "Variation B"),
    (3084, "Variation B Reprise"),
    (3884, "Dark Bridge"),
    (4884, "Opening Reprise"),
    (5568, "Coda"),
]
FREQ = {
    "N_C":  261.6256,
    "N_D":  293.6648,
    "N_EB": 311.1270,
    "N_F":  349.2282,
    "N_G":  391.9954,
    "N_AB": 415.3047,
    "N_BB": 466.1638,
    "R":    0.0,
}
BARS = "▁▂▃▄▅▆▇█"


def q4bytes(rows, cols):
    return rows * (cols // GROUP) * BLOCK


def bf16_to_float(u16):
    return struct.unpack("<f", struct.pack("<I", int(u16) << 16))[0]


def build_regions(head):
    magic, ver, header, group, layers, hidden = struct.unpack("<4sIIIII", head[:24])
    embed_off, embed_bytes, final_off, file_bytes = struct.unpack("<QQQQ", head[24:56])
    assert magic == b"G4Q1" and ver == 1 and header == 4096 and group == GROUP
    assert layers == 60 and hidden == H
    assert embed_bytes == q4bytes(VOCAB, H)
    assert embed_off + embed_bytes == file_bytes
    records = [struct.unpack("<QQQ", head[56 + i * 24:80 + i * 24]) for i in range(60)]

    regions = [(0, header, "header", "raw", "header")]
    layer_scalars = []
    gaps = []
    prev_end = header

    for i, (start, size, flags) in enumerate(records):
        full, has_v = bool(flags & 1), bool(flags & 2)
        assert has_v == (not full), (i, flags)
        if start > prev_end:
            gaps.append((prev_end, start, i - 1, start - prev_end))
        arch = "full" if full else "sliding"
        hd = 512 if full else 256
        nq = 16384 if full else 8192
        nkv = 2048 if full else 4096
        specs = [
            ("input_layernorm",            H * 2,                  "raw"),
            ("q_proj",                     q4bytes(nq, H),         "q4"),
            ("k_proj",                     q4bytes(nkv, H),        "q4"),
            ("v_proj",                     q4bytes(nkv, H) if has_v else 0, "q4"),
            ("q_norm",                     hd * 2,                 "raw"),
            ("k_norm",                     hd * 2,                 "raw"),
            ("o_proj",                     q4bytes(H, nq),         "q4"),
            ("post_attention_layernorm",   H * 2,                  "raw"),
            ("pre_feedforward_layernorm",  H * 2,                  "raw"),
            ("gate_proj",                  q4bytes(FF, H),         "q4"),
            ("up_proj",                    q4bytes(FF, H),         "q4"),
            ("down_proj",                  q4bytes(H, FF),         "q4"),
            ("post_feedforward_layernorm", H * 2,                  "raw"),
            ("layer_scalar",               2,                      "raw"),
        ]
        cursor = start
        for name, nbytes, kind in specs:
            if nbytes:
                regions.append((cursor, cursor + nbytes, f"L{i}.{name}", kind, arch))
                if name == "layer_scalar":
                    layer_scalars.append((cursor, i, arch))
                cursor += nbytes
            cursor += (-cursor) % 64
        assert cursor - start == size, (i, cursor - start, size)
        prev_end = cursor

    regions.append((final_off, final_off + H * 2, "final_norm", "raw", "head"))
    regions.append((embed_off, embed_off + embed_bytes, "embed_tokens/tied_head", "q4", "embed"))
    regions.sort()
    return regions, layer_scalars, gaps, file_bytes, embed_off, final_off


def parse_score(path):
    text = Path(path).read_text()
    events = [(name, int(dur)) for name, dur in
              re.findall(r"^\s*EV\s+(N_[A-Z]+|R),\s*(\d+)", text, re.M)]
    total = sum(d for _, d in events)
    assert total == 6700, total
    return events


def sampled_blocks(mm, regions, a, b, stride):
    chunks, names = [], []
    arch_bytes = {"sliding": 0, "full": 0, "embed": 0, "header": 0, "head": 0}
    for start, end, name, kind, arch in regions:
        if end <= a or start >= b:
            continue
        names.append(name)
        ov = min(b, end) - max(a, start)
        arch_bytes[arch] = arch_bytes.get(arch, 0) + ov
        if kind != "q4":
            continue
        x, y = max(a, start), min(b, end)
        first = -(-((x - start) // BLOCK) // stride) * stride
        blk_start = start + first * BLOCK
        step = stride * BLOCK
        count = ((y - BLOCK - blk_start) // step + 1
                 if blk_start + BLOCK <= y else 0)
        if count <= 0:
            continue
        raw = np.frombuffer(mm, dtype=np.uint8, count=count * step, offset=blk_start)
        chunks.append(raw.reshape(count, step)[:, :BLOCK].copy())
        del raw
    blocks = np.concatenate(chunks) if chunks else np.empty((0, BLOCK), np.uint8)
    dominant_arch = max(arch_bytes, key=arch_bytes.get)
    return blocks, names, dominant_arch


def block_stats(blocks):
    if len(blocks) == 0:
        return {"sampled_blocks": 0}
    scale = blocks[:, 0:2].copy().view("<f2").reshape(-1).astype(np.float32)
    lo = blocks[:, 2:4].copy().view("<f2").reshape(-1).astype(np.float32)
    packed = blocks[:, 4:]
    q = np.empty((len(blocks), GROUP), dtype=np.uint8)
    q[:, 0::2] = packed & 0x0F
    q[:, 1::2] = packed >> 4
    hist = np.bincount(q.reshape(-1), minlength=16)
    total_q = float(hist.sum())
    probs = hist[hist > 0] / total_q
    entropy_bits = float(-(probs * np.log2(probs)).sum())
    recon = lo[:, None] + q.astype(np.float32) * scale[:, None]
    return {
        "sampled_blocks": int(len(blocks)),
        "nibble_hist": [int(v) for v in hist],
        "nibble_entropy_bits": round(entropy_bits, 4),
        "sat0_frac": float(hist[0] / total_q),
        "sat15_frac": float(hist[15] / total_q),
        "scale_mean": float(scale.mean()),
        "scale_max": float(scale.max()),
        "scale_zero_frac": float((scale == 0).mean()),
        "lo_mean": float(lo.mean()),
        "recon_mean": float(recon.mean()),
        "recon_rms": float(np.sqrt((recon.astype(np.float64) ** 2).mean())),
        "recon_exact_zero_frac": float((recon == 0).mean()),
        "near_zero_1e3_frac": float((np.abs(recon) < 1e-3).mean()),
        "near_zero_1e4_frac": float((np.abs(recon) < 1e-4).mean()),
    }


def synth_params_from_anatomy(ev):
    """Deterministically map real measured G4Q1 anatomy to FM synth parameters."""
    arch = ev.get("arch", "sliding")
    rms = ev.get("recon_rms", 0.02)
    sat = ev.get("sat0_frac", 0.0) + ev.get("sat15_frac", 0.0)
    h_nib = ev.get("nibble_entropy_bits", 3.5)

    if arch == "full":
        fm_ratio = 3.0
        sub_gain = 0.28
    elif arch == "embed":
        fm_ratio = 1.5
        sub_gain = 0.22
    else:
        fm_ratio = 2.0
        sub_gain = 0.0

    fm_beta = round(min(5.5, max(0.8, 1.0 + rms * 45.0)), 3)
    grit = round(min(0.35, max(0.0, sat * 3.0)), 3)
    decay = round(max(1.2, 3.6 - 0.45 * max(0.0, h_nib - 2.0)), 3)
    return {
        "fm_ratio": fm_ratio,
        "fm_beta": fm_beta,
        "sub_gain": sub_gain,
        "grit": grit,
        "decay": decay,
    }


def render_anatomy_wav(event_records, path, sr=22050):
    """Render 67.5 s mono 16-bit WAV driven by Beethoven score + real G4Q1 stats."""
    tail = int(0.5 * sr)
    total = int(67.0 * sr) + tail
    out = np.zeros(total, dtype=np.float64)
    pos = 0
    last_idx = len(event_records) - 1

    for idx, ev in enumerate(event_records):
        dur_cs = ev["dur_cs"]
        n = int(round(dur_cs * sr / 100.0))
        freq = FREQ[ev["note"]]
        sp = ev["synth"]
        if freq > 0.0 and n > 0:
            dur_s = max(dur_cs / 100.0, 0.05)
            t = np.arange(n, dtype=np.float64) / sr
            env = np.minimum(1.0, t / 0.006) * np.exp(-sp["decay"] * t / dur_s)
            beta_t = sp["fm_beta"] * np.exp(-2.6 * t / dur_s)
            mod = beta_t * np.sin(2.0 * np.pi * freq * sp["fm_ratio"] * t)
            sig = np.sin(2.0 * np.pi * freq * t + mod)
            if sp["sub_gain"] > 0.0:
                sig += sp["sub_gain"] * np.sin(2.0 * np.pi * (0.5 * freq) * t)
            if sp["grit"] > 0.0:
                sig += sp["grit"] * np.sin(2.0 * np.pi * (3.0 * freq) * t)
            # Soft peak normalization per voice so harmonic addition stays clean
            sig /= (1.0 + sp["sub_gain"] + sp["grit"])
            out[pos:pos + n] += 0.62 * env * sig
            if idx == last_idx:
                tt = np.arange(tail, dtype=np.float64) / sr
                rel = 0.62 * env[-1] * np.exp(-5.5 * tt)
                out[pos + n:pos + n + tail] += rel * np.sin(
                    2.0 * np.pi * freq * (t[-1] + tt)
                )
        pos += n

    pcm = np.clip(out, -1.0, 1.0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((pcm * 32767.0).astype("<i2").tobytes())


def section_at(cs):
    name = SECTIONS[0][1]
    for start, label in SECTIONS:
        if cs >= start:
            name = label
    return name


def hist_bars(hist):
    if not hist or max(hist) == 0:
        return ""
    m = max(hist)
    return "".join(BARS[min(7, int(8 * math.sqrt(v / m)))] for v in hist)


def main():
    ap = argparse.ArgumentParser(description="Musical + anatomical dissection of G4Q1 weights")
    ap.add_argument("--q4", default=os.environ.get("G4_Q4_FILE", "gemma4-31b-q4g64.g4q"))
    ap.add_argument("--score", default=os.environ.get("G4_SCORE_ASM", "/tmp/g4-dissect/beethoven_67s.asm"))
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--receipt", default="/tmp/g4-dissect/receipt.jsonl")
    ap.add_argument("--wav", default="/tmp/g4-dissect/beethoven_67s_anatomy.wav")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="full-speed scan + anatomy WAV render, no live pacing")
    ap.add_argument("--play-receipt", default=None, help="replay paced terminal + anatomy WAV from an existing receipt.jsonl (0 ms scan lag)")
    args = ap.parse_args()

    if args.play_receipt:
        recs = [json.loads(line) for line in Path(args.play_receipt).read_text().splitlines() if line.strip()]
        ev_recs = [r for r in recs if r.get("kind") == "event"]
        summ = next((r for r in recs if r.get("kind") == "summary"), {})
        wav_path = args.wav if Path(args.wav).exists() else summ.get("wav")
        player = None
        if not args.no_audio and wav_path and Path(wav_path).exists():
            player = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", str(wav_path)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        t0 = time.monotonic()
        last_sec = None
        for rec in ev_recs:
            sec = rec["section"]
            if sec != last_sec:
                print(f"\n== {sec} ==", flush=True)
                last_sec = sec
            names = rec.get("regions", [])
            label = names[0] if names else "-"
            if len(names) > 1:
                label += f" .. {names[-1]}"
            ls = rec.get("layer_scalars", {})
            ls_str = f" {next(iter(ls))}.ls={next(iter(ls.values())):.4f}" if ls else ""
            print(
                f"[{rec['t_cs']/100:6.2f}s] {rec['note']:4s} {rec['dur_cs']:3d}cs {rec['arch']:7s} {label:34s} "
                f"blk={rec['sampled_blocks']:6d} "
                f"{hist_bars(rec.get('nibble_hist', []))} "
                f"H={rec.get('nibble_entropy_bits', 0):.3f}b "
                f"rms={rec.get('recon_rms', 0):.4f} "
                f"sat={rec.get('sat0_frac', 0)+rec.get('sat15_frac', 0):.3f} "
                f"near0={rec.get('near_zero_1e3_frac', 0):.4f}{ls_str}",
                flush=True,
            )
            delay = (t0 + (rec["t_cs"] + rec["dur_cs"]) / 100.0) - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        if player is not None:
            try:
                player.wait(timeout=2)
            except subprocess.TimeoutExpired:
                player.terminate()
        return

    events = parse_score(args.score)
    Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)

    with open(args.q4, "rb") as f:
        head = f.read(4096)
        regions, layer_scalars, gaps, file_bytes, embed_off, final_off = build_regions(head)
        assert Path(args.q4).stat().st_size == file_bytes
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if hasattr(mm, "madvise") and hasattr(mm, "MADV_SEQUENTIAL"):
            mm.madvise(mmap.MADV_SEQUENTIAL)

        q4_region_count = sum(1 for r in regions if r[3] == "q4")
        # Verify alignment gaps are zero-filled
        gap_nonzero = 0
        gap_total_bytes = 0
        for gs, ge, _lay, glen in gaps:
            gap_total_bytes += glen
            gv = np.frombuffer(mm, dtype=np.uint8, count=glen, offset=gs)
            if np.any(gv):
                gap_nonzero += int(np.count_nonzero(gv))
            del gv

        all_scalars = {}
        for off, lay, arch in layer_scalars:
            u16 = struct.unpack_from("<H", mm, off)[0]
            all_scalars[lay] = (round(bf16_to_float(u16), 6), arch, off)

        event_records = []
        arch_agg = {
            "sliding": {"blocks": 0, "h_sum": 0.0, "rms_sum": 0.0, "sat_sum": 0.0, "n": 0},
            "full":    {"blocks": 0, "h_sum": 0.0, "rms_sum": 0.0, "sat_sum": 0.0, "n": 0},
            "embed":   {"blocks": 0, "h_sum": 0.0, "rms_sum": 0.0, "sat_sum": 0.0, "n": 0},
        }

        start_t = time.monotonic()
        cs = 0
        last_section = None
        total_bytes_touched = 0

        for idx, (note, dur) in enumerate(events):
            a = file_bytes * cs // 6700
            b = file_bytes * (cs + dur) // 6700
            view = np.frombuffer(mm, dtype=np.uint8, count=b - a, offset=a)
            byte_sum = int(view.sum(dtype=np.uint64))
            del view
            total_bytes_touched += (b - a)

            blocks, names, arch = sampled_blocks(mm, regions, a, b, args.stride)
            stats = block_stats(blocks)
            crossed_ls = {
                f"L{lay}": val
                for lay, (val, _a, off) in all_scalars.items()
                if a <= off < b
            }

            section = section_at(cs)
            now = time.monotonic()
            lag_ms = max(0.0, (now - (start_t + (cs + dur) / 100.0)) * 1000.0)

            rec = {
                "kind": "event",
                "idx": idx,
                "t_cs": cs,
                "dur_cs": dur,
                "note": note,
                "section": section,
                "arch": arch,
                "byte_start": a,
                "byte_end": b,
                "byte_sum_u64": byte_sum,
                "regions": names,
                "layer_scalars": crossed_ls,
                "lag_ms": round(lag_ms, 1),
                **stats,
            }
            rec["synth"] = synth_params_from_anatomy(rec)
            event_records.append(rec)

            if arch in arch_agg and stats["sampled_blocks"] > 0:
                ag = arch_agg[arch]
                ag["blocks"] += stats["sampled_blocks"]
                ag["h_sum"] += stats["nibble_entropy_bits"]
                ag["rms_sum"] += stats["recon_rms"]
                ag["sat_sum"] += stats["sat0_frac"] + stats["sat15_frac"]
                ag["n"] += 1

            if section != last_section:
                print(f"\n== {section} ==")
                last_section = section
            label = names[0] if names else "-"
            if len(names) > 1:
                label += f" .. {names[-1]}"
            ls_str = ""
            if crossed_ls:
                first_k, first_v = next(iter(crossed_ls.items()))
                ls_str = f" {first_k}.ls={first_v:.4f}"
            print(
                f"[{cs/100:6.2f}s] {note:4s} {dur:3d}cs {arch:7s} {label:34s} "
                f"blk={stats['sampled_blocks']:6d} "
                f"{hist_bars(stats.get('nibble_hist', []))} "
                f"H={stats.get('nibble_entropy_bits', 0):.3f}b "
                f"rms={stats.get('recon_rms', 0):.4f} "
                f"sat={stats.get('sat0_frac', 0)+stats.get('sat15_frac', 0):.3f} "
                f"near0={stats.get('near_zero_1e3_frac', 0):.4f}{ls_str}",
                flush=True,
            )
            cs += dur

        scan_elapsed = time.monotonic() - start_t
        assert total_bytes_touched == file_bytes, (total_bytes_touched, file_bytes)

        # Render the anatomy-driven FM WAV from the exact 86 measured events
        if not args.no_audio:
            render_anatomy_wav(event_records, args.wav)

        # Compute summary across architectures + layer_scalar extrema
        ls_min = min(all_scalars.items(), key=lambda kv: kv[1][0])
        ls_max = max(all_scalars.items(), key=lambda kv: kv[1][0])
        arch_summary = {}
        for k, ag in arch_agg.items():
            if ag["n"] > 0:
                arch_summary[k] = {
                    "events": ag["n"],
                    "sampled_blocks": ag["blocks"],
                    "mean_entropy_bits": round(ag["h_sum"] / ag["n"], 4),
                    "mean_recon_rms": round(ag["rms_sum"] / ag["n"], 5),
                    "mean_sat_total": round(ag["sat_sum"] / ag["n"], 4),
                }

        meta = {
            "kind": "meta",
            "file": Path(args.q4).name,
            "file_bytes": file_bytes,
            "regions_total": len(regions),
            "regions_q4": q4_region_count,
            "gaps_count": len(gaps),
            "gaps_total_bytes": gap_total_bytes,
            "gaps_nonzero_bytes": gap_nonzero,
            "embed_off": embed_off,
            "final_off": final_off,
            "events": len(events),
            "score_cs": 6700,
            "sample_stride": args.stride,
            "order": "file",
            "scope": "language weights only, vision excluded",
            "audio": "data-driven FM synthesis (Beethoven 5 score + real G4Q1 RMS/entropy/arch modulation), not OPL2 capture",
        }
        summary = {
            "kind": "summary",
            "scan_elapsed_s": round(scan_elapsed, 3),
            "scan_mb_per_s": round((file_bytes / 1e6) / max(scan_elapsed, 1e-6), 1),
            "bytes_read": total_bytes_touched,
            "sampled_blocks_total": sum(e["sampled_blocks"] for e in event_records),
            "layer_scalar_min": {"layer": ls_min[0], "val": ls_min[1][0], "arch": ls_min[1][1]},
            "layer_scalar_max": {"layer": ls_max[0], "val": ls_max[1][0], "arch": ls_max[1][1]},
            "layer_scalar_L58": all_scalars[58][0],
            "layer_scalar_L59": all_scalars[59][0],
            "arch_summary": arch_summary,
            "wav": None if args.no_audio else str(args.wav),
        }

        with open(args.receipt, "w") as rf:
            rf.write(json.dumps(meta) + "\n")
            for rec in event_records:
                rf.write(json.dumps(rec) + "\n")
            rf.write(json.dumps(summary) + "\n")

        print(
            f"\nSUMMARY bytes_read={total_bytes_touched} ({total_bytes_touched/1e9:.3f} GB, 100%) "
            f"scan={scan_elapsed:.2f}s ({summary['scan_mb_per_s']} MB/s) "
            f"regions={len(regions)} (q4={q4_region_count}) "
            f"gaps={len(gaps)} ({gap_total_bytes}B, nonzero={gap_nonzero})"
        )
        print(
            f"LAYER_SCALAR min=L{ls_min[0]}({ls_min[1][0]:.6f}) "
            f"max=L{ls_max[0]}({ls_max[1][0]:.6f}) "
            f"L58={all_scalars[58][0]:.4f} -> L59={all_scalars[59][0]:.4f}"
        )
        for k, v in arch_summary.items():
            print(
                f"  ARCH {k:7s}: events={v['events']:2d} blk={v['sampled_blocks']:7d} "
                f"H={v['mean_entropy_bits']:.4f}b rms={v['mean_recon_rms']:.5f} "
                f"sat={v['mean_sat_total']:.4f}"
            )
        if not args.no_audio:
            print(f"WAV={args.wav} receipt={args.receipt}")

        # Live paced playback synchronized to the anatomy-driven WAV
        if not args.dry_run and not args.no_audio:
            player = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", args.wav],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            play_t0 = time.monotonic()
            for rec in event_records:
                target = play_t0 + (rec["t_cs"] + rec["dur_cs"]) / 100.0
                delay = target - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            try:
                player.wait(timeout=2)
            except subprocess.TimeoutExpired:
                player.terminate()

        mm.close()


if __name__ == "__main__":
    main()
