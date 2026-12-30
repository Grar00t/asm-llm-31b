#!/usr/bin/env python3
"""
Layer 5 (full_attention) numerical precision verification against an fp64 reference.

Verifies Gemma 4 31B Layer 5 geometry:
  - global_head_dim = 512, 32 Q heads (16384), 4 KV heads (2048) -> 8:1 GQA
  - attention_k_eq_v = true (V is a raw copy of k_proj -> weightless RMSNorm, no RoPE)
  - proportional RoPE: theta = 1,000,000.0, denom = 512, j = 0..63 rotated against 256+j
  - causal softmax attention (scale = 1.0), GeGLU MLP, BF16 exp==0 flush, layer_scalar

Checks BOTH:
  1. Standalone `g4_layer_full/g4_layer_full` (Layer 5) vs fp64 reference
  2. Full 60-layer CLI `build/g4-run --layers 6` (`--threads 4` == `--threads auto`
     bit-exact parity) vs fp64 reference.

Works out of the box with zero external downloads via a deterministic sparse-file
safetensors fixture in a temporary directory, or against a real Shard 2 via `--shard2`.
"""

import argparse
import math
import re
import struct
import subprocess
import tempfile
from pathlib import Path
import numpy as np

H = 5376
FF = 21504
HD_FULL = 512
NQ_HEADS = 32
NKV_HEADS = 4
NQ_FULL = NQ_HEADS * HD_FULL      # 16384
NKV_FULL = NKV_HEADS * HD_FULL    # 2048
HALF_ROT = 64                     # 512 * 0.25 / 2
ROPE_THETA = 1000000.0
RMS_EPS = 1e-6
LOW60 = (1 << 60) - 1
S1_HEADER_LEN = 136896
S2_HEADER_LEN = 23584

# Exact Layer 5 byte offsets in model-00002-of-00002.safetensors (from g4_full_equs.s)
L5 = {
    "input_ln":     (9094982710, (H,)),
    "layer_scalar": (9094993462, (1,)),
    "down_proj":    (9094993464, (H, FF)),
    "gate_proj":    (9326204472, (FF, H)),
    "up_proj":      (9557415480, (FF, H)),
    "post_attn_ln": (9788626488, (H,)),
    "post_ff_ln":   (9788637240, (H,)),
    "pre_ff_ln":    (9788647992, (H,)),
    "k_norm":       (9788658744, (HD_FULL,)),
    "k_proj":       (9788659768, (NKV_FULL, H)),
    "o_proj":       (9810679864, (H, NQ_FULL)),
    "q_norm":       (9986840632, (HD_FULL,)),
    "q_proj":       (9986841656, (NQ_FULL, H)),
}
L5_MAP_END = 10163002424


def f32_to_bf16(arr: np.ndarray) -> np.ndarray:
    u = np.asarray(arr, dtype=np.float32).view(np.uint32)
    return (u >> 16).astype(np.uint16)


def bf16_to_f64_flushed(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    u32 = np.where((u32 & 0x7F800000) == 0, 0, u32)
    return u32.view(np.float32).astype(np.float64)


def parse_g4_table(repo_root: Path):
    rows = []
    equs = {}
    with open(repo_root / "g4_forward" / "g4_table.s", "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\s*\.quad\s+(.*?)#", line)
            if m:
                rows.append([int(x.strip()) for x in m.group(1).split(",") if x.strip()])
            e = re.match(r"\s*\.equ\s+(\w+),\s*(\d+)", line)
            if e:
                equs[e.group(1)] = int(e.group(2))
    return rows, equs


def rmsnorm_f64(x: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(ms + RMS_EPS)
    if w is not None:
        y = y * w
    return y


def proportional_rope_f64(t: np.ndarray) -> np.ndarray:
    T = t.shape[0]
    out = t.copy()
    j = np.arange(HALF_ROT, dtype=np.float64)
    inv_freq = np.power(ROPE_THETA, -2.0 * j / float(HD_FULL))
    pos = np.arange(T, dtype=np.float64)[:, None]
    angles = pos * inv_freq[None, :]
    c = np.cos(angles)[:, None, :]
    s = np.sin(angles)[:, None, :]
    x0 = t[:, :, 0:HALF_ROT]
    x1 = t[:, :, 256:256 + HALF_ROT]
    out[:, :, 0:HALF_ROT] = x0 * c - x1 * s
    out[:, :, 256:256 + HALF_ROT] = x1 * c + x0 * s
    return out


def read_vec_f64(s2_path: Path, name: str) -> np.ndarray:
    off, shape = L5[name]
    mm = np.memmap(s2_path, dtype=np.uint16, mode="r", offset=off, shape=shape)
    return bf16_to_f64_flushed(np.asarray(mm))


def matmul_s2_f64(x_f64: np.ndarray, s2_path: Path, name: str) -> np.ndarray:
    """Streaming chunked fp64 matmul: x_f64 [T, in] @ W.T [in, out] -> [T, out]."""
    off, (rows, cols) = L5[name]
    mm = np.memmap(s2_path, dtype=np.uint16, mode="r", offset=off, shape=(rows, cols))
    out = np.empty((x_f64.shape[0], rows), dtype=np.float64)
    step = 1024
    for r in range(0, rows, step):
        n = min(step, rows - r)
        w_blk = bf16_to_f64_flushed(np.asarray(mm[r:r + n]))
        out[:, r:r + n] = x_f64 @ w_blk.T
    return out


def layer5_fp64_reference(x_in_f32: np.ndarray, s2_path: Path) -> np.ndarray:
    T = x_in_f32.shape[0]
    x = x_in_f32.astype(np.float64)

    # Attention block
    h = rmsnorm_f64(x, read_vec_f64(s2_path, "input_ln"))
    q = matmul_s2_f64(h, s2_path, "q_proj").reshape(T, NQ_HEADS, HD_FULL)
    k_raw = matmul_s2_f64(h, s2_path, "k_proj").reshape(T, NKV_HEADS, HD_FULL)
    v_raw = k_raw.copy()  # attention_k_eq_v = true

    q = rmsnorm_f64(q, read_vec_f64(s2_path, "q_norm"))
    k = rmsnorm_f64(k_raw, read_vec_f64(s2_path, "k_norm"))
    v = rmsnorm_f64(v_raw, None)  # weightless RMSNorm on V, no RoPE

    q = proportional_rope_f64(q)
    k = proportional_rope_f64(k)

    # Causal attention, 8:1 GQA (32 Q heads / 4 KV heads), scale = 1.0
    att = np.zeros((T, NQ_HEADS, HD_FULL), dtype=np.float64)
    for t in range(T):
        for qh in range(NQ_HEADS):
            kvh = qh >> 3
            scores = k[: t + 1, kvh, :] @ q[t, qh, :]
            scores = scores - np.max(scores)
            probs = np.exp(scores)
            probs = probs / np.sum(probs)
            att[t, qh, :] = probs @ v[: t + 1, kvh, :]

    o = matmul_s2_f64(att.reshape(T, NQ_FULL), s2_path, "o_proj")
    x = x + rmsnorm_f64(o, read_vec_f64(s2_path, "post_attn_ln"))

    # GeGLU MLP block
    h2 = rmsnorm_f64(x, read_vec_f64(s2_path, "pre_ff_ln"))
    g = matmul_s2_f64(h2, s2_path, "gate_proj")
    u = matmul_s2_f64(h2, s2_path, "up_proj")
    c = math.sqrt(2.0 / math.pi)
    gelu = 0.5 * g * (1.0 + np.tanh(c * (g + 0.044715 * (g ** 3))))
    d = matmul_s2_f64(gelu * u, s2_path, "down_proj")
    x = x + rmsnorm_f64(d, read_vec_f64(s2_path, "post_ff_ln"))

    # layer_scalar
    x = x * read_vec_f64(s2_path, "layer_scalar")[0]
    return x


def build_sparse_l5_fixture(repo_root: Path, tmp_dir: Path, tokens: list[int]):
    """Build sparse S1 + S2 where layers 0..4 are identity passes (layer_scalar=1.0,
    all projections 0) and Layer 5 has full realistic non-zero BF16 weights."""
    tbl, equs = parse_g4_table(repo_root)
    need_s1 = equs["EMBED_ENC"] + 262144 * H * 2
    need_s2 = L5_MAP_END
    for i in range(6):
        need_s1 = max(need_s1, tbl[i][15])
        need_s2 = max(need_s2, tbl[i][16])

    s1_path = tmp_dir / "model-00001-of-00002.safetensors"
    s2_path = tmp_dir / "model-00002-of-00002.safetensors"

    for path, hlen, sz in [(s1_path, S1_HEADER_LEN, need_s1), (s2_path, S2_HEADER_LEN, need_s2)]:
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", hlen))
            f.write(b"{" + b" " * (hlen - 2) + b"}")
            f.truncate(sz)

    rng = np.random.default_rng(20260505)

    with open(s1_path, "r+b") as fs1, open(s2_path, "r+b") as fs2:
        sfiles = [fs1, fs2]

        # Populate embeddings for tokens -> exact input x0 = bf16(emb) * sqrt(H)
        emb_base = equs["EMBED_ENC"]
        emb_scale = np.float32(math.sqrt(float(H)))
        x0_rows = []
        for tok in tokens:
            raw_u16 = f32_to_bf16(rng.standard_normal(H, dtype=np.float32) * 0.025)
            fs1.seek(emb_base + tok * H * 2)
            fs1.write(raw_u16.tobytes())
            row_f32 = bf16_to_f64_flushed(raw_u16).astype(np.float32) * emb_scale
            x0_rows.append(row_f32)
        x0_f32 = np.stack(x0_rows, axis=0)

        # Layers 0..4: layer_scalar = 1.0 (BF16 0x3F80), all weights 0 (sparse identity pass)
        one_bf16 = struct.pack("<H", 0x3F80)
        for li in range(5):
            enc = tbl[li][5]
            sfiles[enc >> 60].seek(enc & LOW60)
            sfiles[enc >> 60].write(one_bf16)

        # Layer 5: populate every tensor with realistic BF16 weights + subnormal flush probes
        pool = f32_to_bf16(rng.standard_normal((512, FF), dtype=np.float32) * 0.02)
        for name, (off, shape) in L5.items():
            if len(shape) == 1:
                if name == "layer_scalar":
                    u16 = f32_to_bf16(np.array([0.75], dtype=np.float32))
                else:
                    u16 = f32_to_bf16(1.0 + rng.standard_normal(shape[0], dtype=np.float32) * 0.08)
                fs2.seek(off)
                fs2.write(u16.tobytes())
            else:
                rows, cols = shape
                seed_idx = sum(ord(c) for c in name)
                fs2.seek(off)
                for r in range(0, rows, 512):
                    n = min(512, rows - r)
                    shift = (seed_idx * 73 + r) % (FF - cols + 1) if cols < FF else 0
                    blk = pool[:n, shift:shift + cols].copy()
                    if ((seed_idx + (r // 512)) & 1):
                        blk ^= np.uint16(0x8000)
                    if r == 0:
                        blk[0, 0] = np.uint16(0x0001)  # min positive BF16 subnormal -> flush +0.0
                        blk[0, 1] = np.uint16(0x8000)  # -0.0 -> flush +0.0
                        blk[0, 2] = np.uint16(0x807F)  # max negative BF16 subnormal -> flush +0.0
                    fs2.write(blk.tobytes())

    return s1_path, s2_path, x0_f32


def metrics(got_f32: np.ndarray, ref_f64: np.ndarray):
    got = got_f32.astype(np.float64).ravel()
    ref = ref_f64.ravel()
    diff = got - ref
    rmse = float(np.sqrt(np.mean(diff * diff)))
    rms = float(np.sqrt(np.mean(ref * ref)))
    rel_rmse = rmse / rms if rms > 0.0 else rmse
    max_abs = float(np.max(np.abs(diff)))
    cos = float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref)))
    return cos, rmse, rel_rmse, max_abs


def main():
    ap = argparse.ArgumentParser(description="Verify Layer 5 full_attention against fp64 reference")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--shard2", default=None, help="Optional real model-00002-of-00002.safetensors")
    args = ap.parse_args()

    repo = Path(args.repo)
    bin_full = repo / "g4_layer_full" / "g4_layer_full"
    bin_run = repo / "build" / "g4-run"
    tokens = [2, 100, 500, 1000]

    with tempfile.TemporaryDirectory(prefix="g4_l5_verify_") as td:
        tmp = Path(td)
        if args.shard2:
            s2_path = Path(args.shard2)
            rng = np.random.default_rng(20260505)
            x0_f32 = rng.standard_normal((len(tokens), H), dtype=np.float32) * 1.5
            s1_path = None
        else:
            s1_path, s2_path, x0_f32 = build_sparse_l5_fixture(repo, tmp, tokens)

        ref_f64 = layer5_fp64_reference(x0_f32, s2_path)

        # 1. Verify standalone g4_layer_full (Layer 5)
        proc = subprocess.run(
            [str(bin_full), str(s2_path), "5"],
            input=x0_f32.tobytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        got_full = np.frombuffer(proc.stdout, dtype=np.float32).reshape(len(tokens), H)
        cos_f, rmse_f, rel_f, max_f = metrics(got_full, ref_f64)
        assert np.all(np.isfinite(got_full)), "g4_layer_full produced non-finite values"
        assert cos_f > 0.999999999, f"g4_layer_full cosine too low: {cos_f}"
        assert rel_f < 1e-5, f"g4_layer_full rel_rmse too high: {rel_f}"
        assert max_f < 1e-4, f"g4_layer_full max_abs too high: {max_f}"

        extra = ""
        # 2. Verify build/g4-run --layers 6 (--threads 4 == --threads auto bit-exact parity)
        if s1_path is not None:
            tok_csv = ",".join(str(t) for t in tokens)
            out_t4 = subprocess.check_output(
                [str(bin_run), "--shard1", str(s1_path), "--shard2", str(s2_path),
                 "--layers", "6", "--tokens", tok_csv, "--threads", "4", "--quiet"]
            )
            out_mt = subprocess.check_output(
                [str(bin_run), "--shard1", str(s1_path), "--shard2", str(s2_path),
                 "--layers", "6", "--tokens", tok_csv, "--threads", "auto", "--quiet"]
            )
            assert out_t4 == out_mt, "g4-run Layer 5 --threads 4 != --threads auto"
            got_run = np.frombuffer(out_mt, dtype=np.float32).reshape(len(tokens), H)
            cos_r, rmse_r, rel_r, max_r = metrics(got_run, ref_f64)
            diff_full_run = float(np.max(np.abs(got_full.astype(np.float64) - got_run.astype(np.float64))))
            assert cos_r > 0.999999999, f"g4-run Layer 5 cosine too low: {cos_r}"
            assert rel_r < 1e-5, f"g4-run Layer 5 rel_rmse too high: {rel_r}"
            assert max_r < 1e-4, f"g4-run Layer 5 max_abs too high: {max_r}"
            extra = (
                f" g4_run_l5(cos={cos_r:.12f},rmse={rmse_r:.3e},rmse_over_rms={rel_r:.3e},"
                f"max_abs={max_r:.3e},mt_bit_exact=PASS,vs_layer_full_max={diff_full_run:.3e})"
            )

        print(
            f"LAYER5_FULL_ATTN_FP64=PASS tokens={len(tokens)} hd=512 gqa=8:1 k_eq_v=1 rope_theta=1e6 "
            f"g4_layer_full(cos={cos_f:.12f},rmse={rmse_f:.3e},rmse_over_rms={rel_f:.3e},max_abs={max_f:.3e})"
            f"{extra}"
        )


if __name__ == "__main__":
    main()
