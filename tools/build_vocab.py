#!/usr/bin/env python3
"""Convert a HuggingFace tokenizer.json into a flat G4V1 binary vocab table.

Format (little-endian):
  Header (16 bytes):
    0..3   magic        = b"G4V1"
    4..7   version      = uint32(1)
    8..11  vocab_size   = uint32(N)
    12..15 string_bytes = uint32(M)
  Index table (N * 8 bytes):
    For each token id in 0..N-1:
      uint32 offset (relative to start of string pool)
      uint32 length (byte length in UTF-8)
  String pool (M bytes):
    Concatenated raw UTF-8 token pieces.
"""
import json
import re
import struct
import sys

BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def piece_to_bytes(piece: str) -> bytes:
    m = BYTE_TOKEN_RE.match(piece)
    if m:
        return bytes([int(m.group(1), 16)])
    return piece.replace("\u2581", " ").encode("utf-8")


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("usage: build_vocab.py <tokenizer.json> <out.g4v>\n")
        return 2

    src_path, dst_path = sys.argv[1], sys.argv[2]
    with open(src_path, "r", encoding="utf-8") as f:
        tok = json.load(f)

    raw_vocab = tok.get("model", {}).get("vocab")
    id_to_piece = {}
    if isinstance(raw_vocab, dict):
        for piece, tid in raw_vocab.items():
            if isinstance(tid, int) and tid >= 0:
                id_to_piece[tid] = piece
    elif isinstance(raw_vocab, list):
        for tid, item in enumerate(raw_vocab):
            if isinstance(item, (list, tuple)) and item:
                id_to_piece[tid] = str(item[0])
            elif isinstance(item, str):
                id_to_piece[tid] = item
    else:
        sys.stderr.write("error: unsupported tokenizer.json model.vocab format\n")
        return 1

    for entry in tok.get("added_tokens", []):
        tid = entry.get("id")
        content = entry.get("content")
        if isinstance(tid, int) and tid >= 0 and isinstance(content, str):
            id_to_piece[tid] = content

    if not id_to_piece:
        sys.stderr.write("error: empty vocabulary\n")
        return 1

    vocab_size = max(id_to_piece.keys()) + 1
    index = bytearray()
    pool = bytearray()
    for tid in range(vocab_size):
        piece = id_to_piece.get(tid, "")
        raw = piece_to_bytes(piece)
        off = len(pool)
        pool.extend(raw)
        index.extend(struct.pack("<II", off, len(raw)))

    header = struct.pack("<4sIII", b"G4V1", 1, vocab_size, len(pool))
    with open(dst_path, "wb") as out:
        out.write(header)
        out.write(index)
        out.write(pool)

    sys.stdout.write(
        f"VOCAB_BUILT path={dst_path} vocab_size={vocab_size} string_bytes={len(pool)} total_bytes={16 + len(index) + len(pool)}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
