#!/usr/bin/env python3
"""
End-to-end pure x86-64 assembly pipeline verification for build/g4-run:
  1. Pure-assembly UTF-8 G4V1 tokenizer (--prompt / --chat / --no-think / --system / --encode-only)
     round-trip verification across English, Arabic, C99 code, emojis, byte-fallback, and >32-token prompts.
  2. Real 60-layer G4Q1 execution with >32-token chunked prefill into the 512-ctx sys_mmap KV-cache,
     --trace-tokens stderr receipts, --threads 4 == --threads auto bit-exact parity,
     and KV-cache vs --no-kv-cache bit-exact token parity.
  3. Real multi-turn --repl interactive pure-assembly chat loop (persistent KV-cache, /reset, /quit, EOF).
"""

import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "build" / "g4-run"
VOCAB_PATH = REPO / "vocab.g4v"
H = 5376
FF = 21504
VOCAB = 262144
GROUP = 64


def load_vocab_g4v(path: Path):
    raw = path.read_bytes()
    magic, ver, n, pool_len = struct.unpack_from("<4sIII", raw, 0)
    assert magic == b"G4V1" and ver == 1 and n == VOCAB
    pool_off = 16 + n * 8
    idx = [struct.unpack_from("<II", raw, 16 + i * 8) for i in range(n)]
    pool = raw[pool_off : pool_off + pool_len]
    return idx, pool


def decode_ids(ids, idx, pool) -> bytes:
    out = bytearray()
    for tid in ids:
        off, ln = idx[tid]
        out.extend(pool[off : off + ln])
    return bytes(out)


def parse_encode_only(stdout_text: str):
    m = re.match(r"^encoded_tokens=(\d+)\s+ids=([0-9,]+)\s*$", stdout_text.strip())
    assert m, f"unexpected --encode-only output: {stdout_text!r}"
    n = int(m.group(1))
    ids = [int(x) for x in m.group(2).split(",")]
    assert len(ids) == n
    return ids


def test_asm_tokenizer_roundtrip(idx, pool):
    cases = [
        "One bash command to show open TCP ports?",
        "اشرح BGP في سطر واحد.",
        "Explain Linux epoll vs poll in C99.",
        "🚀 UTF-8 + العربية + C99! []{}<>/*\\\"",
        "\x01\x02\x07byte-fallback-check\x1f",
        (
            "This is a long real-world engineering prompt designed to exceed the old "
            "32-token context ceiling by a wide margin: explain how Linux XDP, eBPF maps, "
            "BGP route reflection, RFC 5635 S-RTBH, and AVX2 FMA 4-bit quantized matrix "
            "multiplication interact on a 16 GB RAM Linux host running pure x86-64 assembly."
        ),
    ]
    for text in cases:
        out = subprocess.check_output(
            [str(BIN), "--vocab", str(VOCAB_PATH), "--prompt", text, "--no-bos", "--encode-only"],
            text=True,
        )
        ids = parse_encode_only(out)
        rt = decode_ids(ids, idx, pool).decode("utf-8")
        assert rt == text, f"roundtrip mismatch: {rt!r} != {text!r}"

    # Verify >32 tokens encoded cleanly for the long prompt
    long_out = subprocess.check_output(
        [str(BIN), "--vocab", str(VOCAB_PATH), "--prompt", cases[-1], "--chat", "--no-think", "--encode-only"],
        text=True,
    )
    long_ids = parse_encode_only(long_out)
    assert len(long_ids) > 50, f"expected >50 tokens for long prompt, got {len(long_ids)}"
    assert long_ids[:4] == [2, 105, 2364, 107], f"bad chat header: {long_ids[:4]}"
    assert long_ids[-10:] == [106, 107, 105, 4368, 107, 100, 45518, 107, 101][1:] or long_ids[-9:] == [106, 107, 105, 4368, 107, 100, 45518, 107, 101]
    assert long_ids[-9:] == [106, 107, 105, 4368, 107, 100, 45518, 107, 101]

    # Verify --prompt - (stdin UTF-8) + --system
    stdin_out = subprocess.check_output(
        [str(BIN), "--vocab", str(VOCAB_PATH), "--prompt", "-", "--chat", "--system", "Be brief.", "--encode-only"],
        input="مرحبا بك في لغة التجميع".encode("utf-8"),
    ).decode("utf-8")
    s_ids = parse_encode_only(stdin_out)
    assert s_ids[:4] == [2, 105, 9731, 107], f"bad system turn header: {s_ids[:4]}"
    assert 2364 in s_ids and 4368 in s_ids

    # Verify >512 tokens cleanly rejected with rc=65
    too_long = "word " * 600
    rc = subprocess.run(
        [str(BIN), "--vocab", str(VOCAB_PATH), "--prompt", too_long, "--encode-only"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode
    assert rc == 65, f"expected rc=65 on >512-token prompt, got {rc}"

    return long_ids


def parse_q4_table():
    rows = []
    equs = {}
    with open(REPO / "g4_forward" / "g4_q4_table.s", "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\s*\.quad\s+(.*?)#", line)
            if m:
                rows.append([int(x.strip()) for x in m.group(1).split(",") if x.strip()])
            e = re.match(r"\s*\.equ\s+(\w+),\s*(\d+)", line)
            if e:
                equs[e.group(1)] = int(e.group(2))
    return rows, equs


def f32_to_bf16(arr):
    return (np.asarray(arr, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def quantize_q4_rows(w_f32):
    rows, cols = w_f32.shape
    g = cols // GROUP
    x = w_f32.reshape(rows, g, GROUP)
    lo = x.min(axis=2)
    hi = x.max(axis=2)
    scale = (hi - lo) / 15.0
    scale = np.where(scale == 0.0, 1.0, scale)
    scale_f16 = scale.astype(np.float16)
    lo_f16 = lo.astype(np.float16)
    scale_r = scale_f16.astype(np.float32)
    lo_r = lo_f16.astype(np.float32)
    scale_safe = np.where(scale_r == 0.0, 1.0, scale_r)
    q = np.clip(np.rint((x - lo_r[:, :, None]) / scale_safe[:, :, None]), 0, 15).astype(np.uint8)
    packed = q[:, :, 0::2] | (q[:, :, 1::2] << 4)
    out = np.empty((rows, g, 36), dtype=np.uint8)
    out[:, :, 0:2] = scale_f16.view(np.uint8).reshape(rows, g, 2)
    out[:, :, 2:4] = lo_f16.view(np.uint8).reshape(rows, g, 2)
    out[:, :, 4:36] = packed
    return out.tobytes()


def build_tiny_sparse_q4(tmp: Path, active_tokens: set[int]) -> Path:
    """Create a valid 17.3 GB logical G4Q1 sparse file using <25 MB physical tmpfs:
    - All 60 layers have layer_scalar=1.0 and unit norms
    - Layer 0 has real non-zero Q4 k_proj/q_proj/v_proj/o_proj weights (first 256 rows)
    - Active prompt & candidate output rows in embed_tokens have distinct non-zero Q4 vectors
    """
    q4_tbl, q4_eq = parse_q4_table()
    q4_path = tmp / "e2e_sparse.g4q"
    with open(q4_path, "wb") as f:
        hdr = bytearray(4096)
        struct.pack_into(
            "<4sIIIIIQQQQ", hdr, 0,
            b"G4Q1", 1, 4096, 64, 60, H,
            q4_eq["Q4_EMBED_ENC"], VOCAB * 3024,
            q4_eq["Q4_FINAL_NORM_ENC"], q4_eq["Q4_FILE_BYTES"],
        )
        for i in range(60):
            rec = q4_tbl[i]
            lstart = rec[17]
            lsize = rec[15] - rec[17]
            flags = (rec[0] & 1) | (2 if rec[8] != 0 else 0)
            struct.pack_into("<QQQ", hdr, 56 + i * 24, lstart, lsize, flags)
        f.write(hdr)
        f.truncate(q4_eq["Q4_FILE_BYTES"])

    rng = np.random.default_rng(20261230)
    one_bf16 = f32_to_bf16(np.ones(H, dtype=np.float32)).tobytes()
    one_s = f32_to_bf16(np.array([1.0], dtype=np.float32)).tobytes()
    one_hd256 = f32_to_bf16(np.ones(256, dtype=np.float32)).tobytes()
    one_hd512 = f32_to_bf16(np.ones(512, dtype=np.float32)).tobytes()

    with open(q4_path, "r+b") as f:
        # Unit norms and layer_scalar=1.0 for all 60 layers
        for li in range(60):
            rec = q4_tbl[li]
            for ni in (1, 2, 3, 4):
                f.seek(rec[ni])
                f.write(one_bf16)
            f.seek(rec[5])
            f.write(one_s)
            hd_bytes = one_hd512 if rec[0] else one_hd256
            f.seek(rec[10])
            f.write(hd_bytes)
            f.seek(rec[11])
            f.write(hd_bytes)

        # Final norm = 1.0
        f.seek(q4_eq["Q4_FINAL_NORM_ENC"])
        f.write(one_bf16)

        # Populate non-zero Q4 projections in Layer 0 (sliding) & Layer 5 (full)
        # so multi-token attention + KV-cache + RoPE actually produce position-dependent states!
        for li in (0, 5):
            rec = q4_tbl[li]
            f.seek(rec[6])  # q_proj first 256 rows
            f.write(quantize_q4_rows(rng.standard_normal((256, H), dtype=np.float32) * 0.05))
            f.seek(rec[7])  # k_proj first 256 rows
            f.write(quantize_q4_rows(rng.standard_normal((256, H), dtype=np.float32) * 0.05))
            if rec[8] != 0:
                f.seek(rec[8])  # v_proj first 256 rows
                f.write(quantize_q4_rows(rng.standard_normal((256, H), dtype=np.float32) * 0.05))
            f.seek(rec[9])  # o_proj first 128 rows
            nq = 16384 if rec[0] else 8192
            f.write(quantize_q4_rows(rng.standard_normal((128, nq), dtype=np.float32) * 0.05))

        # Populate distinct embed_tokens rows for active tokens + candidate output tokens
        emb_base = q4_eq["Q4_EMBED_ENC"]
        cand_tokens = set(active_tokens) | {500, 1000, 2000, 4906, 15008, 21694, 51054}
        for tid in sorted(cand_tokens):
            row = rng.standard_normal((1, H), dtype=np.float32) * 0.1
            f.seek(emb_base + tid * 3024)
            f.write(quantize_q4_rows(row))

    return q4_path


def main():
    idx, pool = load_vocab_g4v(VOCAB_PATH)
    long_ids = test_asm_tokenizer_roundtrip(idx, pool)

    short_prompt = "Hi"
    short_ids = parse_encode_only(
        subprocess.check_output(
            [str(BIN), "--vocab", str(VOCAB_PATH), "--prompt", short_prompt, "--chat", "--no-think", "--encode-only"],
            text=True,
        )
    )
    repl_ids = set()
    for txt in ("Hello", "Next", "Again"):
        repl_ids.update(
            parse_encode_only(
                subprocess.check_output(
                    [str(BIN), "--vocab", str(VOCAB_PATH), "--prompt", txt, "--chat", "--no-think", "--encode-only"],
                    text=True,
                )
            )
        )

    tmp_parent = REPO / "build"
    tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="g4_e2e_asm_", dir=str(tmp_parent)) as td:
        q4_path = build_tiny_sparse_q4(Path(td), set(long_ids) | set(short_ids) | repl_ids)

        # 1. KV-cache vs --no-kv-cache bit-exact parity on pure-asm --prompt --chat --no-think (60 layers)
        out_kv = Path(td) / "kv.u32"
        out_nokv = Path(td) / "nokv.u32"
        p_kv = subprocess.run(
            [str(BIN), "--q4", str(q4_path), "--vocab", str(VOCAB_PATH),
             "--prompt", short_prompt, "--chat", "--no-think",
             "--max-tokens", "2", "--threads", "auto", "--trace-tokens", "--quiet",
             "--out", str(out_kv)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        p_nokv = subprocess.run(
            [str(BIN), "--q4", str(q4_path), "--vocab", str(VOCAB_PATH),
             "--prompt", short_prompt, "--chat", "--no-think", "--no-kv-cache",
             "--max-tokens", "2", "--threads", "auto", "--quiet",
             "--out", str(out_nokv)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        assert out_kv.read_bytes() == out_nokv.read_bytes(), "KV-cache != --no-kv-cache tokens!"
        assert p_kv.stdout == p_nokv.stdout and len(p_kv.stdout) > 0
        kv_toks = struct.unpack("<2I", out_kv.read_bytes())
        kv_err = p_kv.stderr.decode("utf-8")
        assert "[tok 1 id=" in kv_err and "[tok 2 id=" in kv_err

        # 2. >32-token chunked prefill (99 prompt tokens = 4 chunks: 32+32+32+3) into 512-ctx KV-cache:
        #    (a) Exact bit-for-bit FP32 hidden-state parity t4 == t_auto across layers 0..5 (sliding + full attn)
        #    (b) Full 60-layer generation + --trace-tokens + --bench
        long_prompt = (
            "This is a long real-world engineering prompt designed to exceed the old "
            "32-token context ceiling by a wide margin: explain how Linux XDP, eBPF maps, "
            "BGP route reflection, RFC 5635 S-RTBH, and AVX2 FMA 4-bit quantized matrix "
            "multiplication interact on a 16 GB RAM Linux host running pure x86-64 assembly."
        )
        out_t4 = Path(td) / "long_l6_t4.f32"
        out_tauto = Path(td) / "long_l6_auto.f32"
        subprocess.run(
            [str(BIN), "--q4", str(q4_path), "--vocab", str(VOCAB_PATH),
             "--prompt", long_prompt, "--chat", "--no-think",
             "--layers", "6", "--threads", "4", "--quiet", "--out", str(out_t4)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        subprocess.run(
            [str(BIN), "--q4", str(q4_path), "--vocab", str(VOCAB_PATH),
             "--prompt", long_prompt, "--chat", "--no-think",
             "--layers", "6", "--threads", "auto", "--quiet", "--out", str(out_tauto)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        assert out_t4.read_bytes() == out_tauto.read_bytes(), "Chunked >32-tok prefill t4 != t_auto!"
        assert len(out_t4.read_bytes()) == (len(long_ids) % 32 or 32) * H * 4

        out_mt = Path(td) / "long_60l.u32"
        p_long = subprocess.run(
            [str(BIN), "--q4", str(q4_path), "--vocab", str(VOCAB_PATH),
             "--prompt", long_prompt, "--chat", "--no-think",
             "--max-tokens", "2", "--threads", "auto", "--trace-tokens", "--bench", "--quiet",
             "--out", str(out_mt)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        long_gen = struct.unpack("<2I", out_mt.read_bytes())
        assert b"BENCH binary_bytes=" in p_long.stdout

        # 3. Multi-turn pure-assembly --repl (persistent KV-cache across turns + /reset + /quit)
        repl_in = "Hello\nNext\n/reset\nAgain\n/quit\n".encode("utf-8")
        p_repl = subprocess.run(
            [str(BIN), "--q4", str(q4_path), "--vocab", str(VOCAB_PATH),
             "--repl", "--no-think", "--max-tokens", "1", "--threads", "auto",
             "--trace-tokens", "--quiet"],
            input=repl_in, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        repl_err = p_repl.stderr.decode("utf-8")
        assert repl_err.count("[tok 1 id=") == 3, f"expected 3 REPL turns, stderr={repl_err!r}"
        assert "[ctx reset]" in repl_err
        assert p_repl.stdout.count(b"\n") >= 3

        # 4. Zero network syscalls under strace on pure-asm tokenizer
        st = subprocess.run(
            ["strace", "-f", "-e", "trace=%network", str(BIN),
             "--vocab", str(VOCAB_PATH), "--prompt", "Test", "--chat", "--no-think", "--encode-only"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
        )
        net_calls = [ln for ln in st.stderr.splitlines() if "(" in ln and "exited" not in ln and "+++" not in ln]
        assert not net_calls, f"unexpected network syscalls: {net_calls}"

    print(
        f"E2E_ASM_PIPELINE=PASS asm_tokenizer=roundtrip_exact long_prompt_tokens={len(long_ids)} "
        f"kv_parity=bit_exact(toks={list(kv_toks)}) chunked_prefill_mt_parity=bit_exact(toks={list(long_gen)}) "
        f"repl_turns=3 net_syscalls=0"
    )


if __name__ == "__main__":
    main()
