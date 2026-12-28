#!/usr/bin/env python3
"""Stdlib-only G4V1 binary vocab builder, BPE encoder (--encode), and decoder (--decode).

Modes:
  Build:  build_vocab.py <tokenizer.json> <out.g4v>
  Encode: build_vocab.py --encode <tokenizer.json> [--bos] <text | ->
          Writes packed uint32 little-endian token IDs to stdout.
  Decode: build_vocab.py --decode <vocab.g4v> [--ids id1,id2,...]
          Reads packed uint32 LE IDs from stdin (or --ids) and writes UTF-8 to stdout.

G4V1 binary format (little-endian):
  Header (16 bytes): magic=b"G4V1", version=1, vocab_size=N, string_bytes=M
  Index (N * 8 bytes): repeated (uint32 offset, uint32 length) into string pool
  Pool  (M bytes): concatenated raw UTF-8 token pieces
"""
import json
import re
import signal
import struct
import sys

BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
G4V_MAGIC = b"G4V1"
G4V_VER = 1


def piece_to_bytes(piece: str) -> bytes:
    m = BYTE_TOKEN_RE.match(piece)
    if m:
        return bytes([int(m.group(1), 16)])
    return piece.replace("\u2581", " ").encode("utf-8")


def load_tokenizer_json(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"error: failed to load tokenizer '{path}': {exc}\n")
        raise SystemExit(1)
    if not isinstance(data, dict) or not isinstance(data.get("model"), dict):
        sys.stderr.write(f"error: invalid tokenizer.json structure in '{path}'\n")
        raise SystemExit(1)
    return data


def extract_vocab_maps(tok: dict):
    raw_vocab = tok["model"].get("vocab")
    id_to_piece = {}
    piece_to_id = {}
    if isinstance(raw_vocab, dict):
        for piece, tid in raw_vocab.items():
            if isinstance(tid, int) and tid >= 0:
                id_to_piece[tid] = piece
                piece_to_id[piece] = tid
    elif isinstance(raw_vocab, list):
        for tid, item in enumerate(raw_vocab):
            if isinstance(item, (list, tuple)) and item:
                piece = str(item[0])
            elif isinstance(item, str):
                piece = item
            else:
                continue
            id_to_piece[tid] = piece
            piece_to_id[piece] = tid
    else:
        sys.stderr.write("error: unsupported tokenizer.json model.vocab format\n")
        raise SystemExit(1)

    added_special = {}
    for entry in tok.get("added_tokens", []):
        if not isinstance(entry, dict):
            continue
        tid = entry.get("id")
        content = entry.get("content")
        if isinstance(tid, int) and tid >= 0 and isinstance(content, str):
            id_to_piece[tid] = content
            piece_to_id[content] = tid
            if content:
                added_special[content] = tid

    if not id_to_piece:
        sys.stderr.write("error: empty vocabulary\n")
        raise SystemExit(1)

    return id_to_piece, piece_to_id, added_special


def cmd_build(src_path: str, dst_path: str) -> int:
    tok = load_tokenizer_json(src_path)
    id_to_piece, _, _ = extract_vocab_maps(tok)

    vocab_size = max(id_to_piece.keys()) + 1
    index = bytearray()
    pool = bytearray()
    for tid in range(vocab_size):
        piece = id_to_piece.get(tid, "")
        raw = piece_to_bytes(piece)
        off = len(pool)
        pool.extend(raw)
        index.extend(struct.pack("<II", off, len(raw)))

    header = struct.pack("<4sIII", G4V_MAGIC, G4V_VER, vocab_size, len(pool))
    with open(dst_path, "wb") as out:
        out.write(header)
        out.write(index)
        out.write(pool)

    sys.stdout.write(
        f"VOCAB_BUILT path={dst_path} vocab_size={vocab_size} string_bytes={len(pool)} total_bytes={16 + len(index) + len(pool)}\n"
    )
    return 0


def parse_merges(raw_merges) -> dict:
    ranks = {}
    if not isinstance(raw_merges, list):
        return ranks
    for idx, entry in enumerate(raw_merges):
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            pair = (str(entry[0]), str(entry[1]))
        elif isinstance(entry, str):
            parts = entry.split(" ", 1)
            if len(parts) != 2:
                continue
            pair = (parts[0], parts[1])
        else:
            continue
        if pair not in ranks:
            ranks[pair] = idx
    return ranks


def normalize_text(text: str, tok: dict) -> str:
    norm = tok.get("normalizer")
    if isinstance(norm, dict) and norm.get("type") == "Replace":
        pat = norm.get("pattern", {})
        if isinstance(pat, dict) and "String" in pat and isinstance(norm.get("content"), str):
            return text.replace(pat["String"], norm["content"])
    return text.replace(" ", "\u2581")


def bpe_encode_segment(seg: str, piece_to_id: dict, merge_ranks: dict, byte_fallback: bool, unk_id: int) -> list:
    if not seg:
        return []
    syms = []
    for ch in seg:
        if ch in piece_to_id:
            syms.append(ch)
        elif byte_fallback:
            for b in ch.encode("utf-8"):
                bt = f"<0x{b:02X}>"
                if bt in piece_to_id:
                    syms.append(bt)
                else:
                    syms.append(None)
        else:
            syms.append(None)

    if merge_ranks and len(syms) > 1:
        while len(syms) > 1:
            best_rank = None
            best_pair = None
            for i in range(len(syms) - 1):
                a, b = syms[i], syms[i + 1]
                if a is None or b is None:
                    continue
                r = merge_ranks.get((a, b))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = (a, b)
            if best_pair is None:
                break
            merged = best_pair[0] + best_pair[1]
            out = []
            i = 0
            n = len(syms)
            while i < n:
                if i + 1 < n and syms[i] == best_pair[0] and syms[i + 1] == best_pair[1]:
                    out.append(merged)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            syms = out

    ids = []
    for s in syms:
        if s is not None and s in piece_to_id:
            ids.append(piece_to_id[s])
        elif s is not None and byte_fallback:
            for b in s.encode("utf-8"):
                bt = f"<0x{b:02X}>"
                ids.append(piece_to_id.get(bt, unk_id))
        else:
            ids.append(unk_id)
    return ids


def cmd_encode(args: list) -> int:
    use_bos = False
    pos = []
    i = 0
    while i < len(args):
        if args[i] == "--bos":
            use_bos = True
            i += 1
        else:
            pos.append(args[i])
            i += 1

    if len(pos) != 2:
        sys.stderr.write("usage: build_vocab.py --encode <tokenizer.json> [--bos] <text | ->\n")
        return 2

    tok_path, text_arg = pos[0], pos[1]
    tok = load_tokenizer_json(tok_path)
    _, piece_to_id, added_special = extract_vocab_maps(tok)
    merge_ranks = parse_merges(tok["model"].get("merges", []))
    byte_fallback = bool(tok["model"].get("byte_fallback", True))
    unk_tok = tok["model"].get("unk_token") or "<unk>"
    unk_id = piece_to_id.get(unk_tok, 3)

    if text_arg == "-":
        text = sys.stdin.buffer.read().decode("utf-8")
    else:
        text = text_arg

    if not text:
        sys.stderr.write("error: empty input text\n")
        return 1

    ids = []
    if use_bos:
        bos_id = piece_to_id.get("<bos>", 2)
        ids.append(bos_id)

    # Split around explicit added tokens so control tokens stay intact
    if added_special:
        special_pat = re.compile("(" + "|".join(re.escape(k) for k in sorted(added_special, key=len, reverse=True)) + ")")
        chunks = special_pat.split(text)
    else:
        chunks = [text]

    for ch in chunks:
        if not ch:
            continue
        if ch in added_special:
            ids.append(added_special[ch])
        else:
            norm = normalize_text(ch, tok)
            ids.extend(bpe_encode_segment(norm, piece_to_id, merge_ranks, byte_fallback, unk_id))

    if not ids:
        sys.stderr.write("error: encoded zero tokens\n")
        return 1

    sys.stdout.buffer.write(struct.pack(f"<{len(ids)}I", *ids))
    sys.stdout.buffer.flush()
    return 0


def cmd_decode(args: list) -> int:
    ids_csv = None
    pos = []
    i = 0
    while i < len(args):
        if args[i] == "--ids" and i + 1 < len(args):
            ids_csv = args[i + 1]
            i += 2
        else:
            pos.append(args[i])
            i += 1

    if len(pos) != 1:
        sys.stderr.write("usage: build_vocab.py --decode <vocab.g4v> [--ids id1,id2,...]\n")
        return 2

    g4v_path = pos[0]
    try:
        raw = open(g4v_path, "rb").read()
    except OSError as exc:
        sys.stderr.write(f"error: cannot read '{g4v_path}': {exc}\n")
        return 1

    if len(raw) < 16:
        sys.stderr.write("error: truncated G4V1 header\n")
        return 1
    magic, ver, vocab_size, string_bytes = struct.unpack_from("<4sIII", raw, 0)
    pool_off = 16 + vocab_size * 8
    if magic != G4V_MAGIC or ver != G4V_VER or vocab_size == 0 or pool_off + string_bytes > len(raw):
        sys.stderr.write("error: invalid or truncated G4V1 file\n")
        return 1

    if ids_csv is not None:
        if not ids_csv:
            sys.stderr.write("error: empty --ids\n")
            return 1
        try:
            ids = [int(x) for x in ids_csv.split(",")]
        except ValueError:
            sys.stderr.write("error: invalid integer in --ids\n")
            return 1
    else:
        buf = sys.stdin.buffer.read()
        if not buf or (len(buf) % 4) != 0:
            sys.stderr.write("error: stdin must contain 1+ packed uint32 LE token IDs\n")
            return 1
        ids = list(struct.unpack(f"<{len(buf) // 4}I", buf))

    out = bytearray()
    for tid in ids:
        if tid < 0 or tid >= vocab_size:
            sys.stderr.write(f"error: token id {tid} out of range (vocab_size={vocab_size})\n")
            return 1
        off, length = struct.unpack_from("<II", raw, 16 + tid * 8)
        if off > string_bytes or length > string_bytes - off:
            sys.stderr.write(f"error: corrupt index entry for token {tid}\n")
            return 1
        out.extend(raw[pool_off + off : pool_off + off + length])

    sys.stdout.buffer.write(out)
    sys.stdout.buffer.flush()
    return 0


def main() -> int:
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        sys.stderr.write(
            "usage:\n"
            "  build_vocab.py <tokenizer.json> <out.g4v>\n"
            "  build_vocab.py --encode <tokenizer.json> [--bos] <text | ->\n"
            "  build_vocab.py --decode <vocab.g4v> [--ids id1,id2,...]\n"
        )
        return 0 if argv else 2

    if argv[0] == "--encode":
        return cmd_encode(argv[1:])
    if argv[0] == "--decode":
        return cmd_decode(argv[1:])
    if len(argv) == 2:
        return cmd_build(argv[0], argv[1])

    sys.stderr.write("error: invalid arguments (use --help)\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
