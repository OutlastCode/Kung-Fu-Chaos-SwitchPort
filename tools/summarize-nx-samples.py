#!/usr/bin/env python3
"""Symbolize KFC Switch sample captures (KFCPRO1 legacy and KFCPRO2 JIT-aware)."""

import argparse
from bisect import bisect_right
from collections import Counter
from pathlib import Path
import struct
import subprocess

RECORD_V1 = struct.Struct("<IIII")
RECORD_V2 = struct.Struct("<IIIIII")
THREAD_NAMES = ("guest-main", "executor")
DEFAULT_NM = (Path(__file__).resolve().parents[1] /
              "build/sdk/opt/devkitpro/devkitA64/bin/aarch64-none-elf-nm")

SPACE_NRO        = 0
SPACE_JIT_BLOCK  = 1
SPACE_JIT_STUB   = 2
SPACE_TRAMPOLINE = 3
SPACE_UNKNOWN    = 4

JIT_STUB_NAMES = {
    1:  "JIT:enter_stub",
    2:  "JIT:exit_stub",
    3:  "JIT:dispatch_stub",
    4:  "JIT:fallback_stub",
    5:  "JIT:mmio_rd_stub",
    6:  "JIT:mmio_wr_stub",
    7:  "JIT:eflags_sub",
    8:  "JIT:eflags_add",
    9:  "JIT:eflags_logic",
    10: "JIT:eflags_incdec",
}


def symbols(nm, elf):
    output = subprocess.run(
        [nm, "-S", "-n", "--defined-only", elf],
        check=True, text=True, capture_output=True,
    ).stdout
    base_addr = 0
    raw = []
    for line in output.splitlines():
        parts = line.split(maxsplit=3)
        if len(parts) == 3:
            addr, kind, name = parts
            if name == "_start":
                base_addr = int(addr, 16)
            continue
        if len(parts) != 4:
            continue
        start, size, kind, name = parts
        address, length = int(start, 16), int(size, 16)
        if name == "_start":
            base_addr = address
            continue
        if kind not in "tTwW":
            continue
        if length:
            raw.append((address, length, name))
    table = {}
    for address, length, name in raw:
        off = address - base_addr
        if off >= 0:
            table[off] = (off + length, name)
    return table, sorted(table), base_addr


def classify_bucket(space, name):
    if space == SPACE_JIT_BLOCK:
        return "JIT:native_blocks"
    if space == SPACE_JIT_STUB:
        if name.startswith("JIT:eflags_"):
            return "JIT:eflags_stubs"
        return name
    if space == SPACE_TRAMPOLINE:
        return "JIT:trampoline"
    if space == SPACE_NRO:
        if any(k in name for k in ("kfc_jit_fallback", "kfc_x86_", "exec_map", "exec_x87", "exec_sse", "exec_mmx", "exec_string")):
            return "NRO:interpreter_fallback"
        if any(k in name for k in ("mmio", "nv2a", "KickOff", "kickoff", "pb_exec", "kfc_gl")):
            return "NRO:mmio_and_gpu"
        if any(k in name for k in ("kfc_jit_", "compile_block")):
            return "NRO:jit_compiler"
        return "NRO:runtime_and_os"
    return "unknown"


def report(path, elf, nm, top, start, end):
    data = path.read_bytes()
    magic = data[:8]
    if magic == b"KFCPRO1\0":
        version = 1
        build_id = "legacy-KFCPRO1"
        body = data[8:]
        rec = RECORD_V1
    elif magic == b"KFCPRO2\0":
        if len(data) < 32:
            raise ValueError("truncated KFCPRO2 header")
        version = 2
        build_id = data[8:32].split(b"\0", 1)[0].decode("ascii", errors="replace") or "unknown"
        body = data[32:]
        rec = RECORD_V2
    else:
        raise ValueError("unrecognized KFC profile header")

    table, starts, base_addr = symbols(nm, elf)
    if not starts:
        raise ValueError("ELF has no usable text symbols")

    def identify_nro(offset):
        i = bisect_right(starts, offset) - 1
        if i >= 0 and offset < table[starts[i]][0]:
            return table[starts[i]][1]
        return "outside known text"

    def identify_v2(space, val):
        if space == SPACE_NRO:
            return identify_nro(val)
        if space == SPACE_JIT_BLOCK:
            return f"JIT_BLOCK 0x{val:08x}"
        if space == SPACE_JIT_STUB:
            return JIT_STUB_NAMES.get(val, f"JIT:stub_{val}")
        if space == SPACE_TRAMPOLINE:
            return "JIT:trampoline"
        return "outside known text"

    counts = [Counter() for _ in THREAD_NAMES]
    buckets = [Counter() for _ in THREAD_NAMES]
    contexts = [Counter() for _ in THREAD_NAMES]
    locations = [Counter() for _ in THREAD_NAMES]

    trailing = len(body) % rec.size
    if trailing:
        print(f"Ignoring {trailing} bytes of an incomplete final record")
    first, last = None, None
    usable = body[:len(body) - trailing]

    if version == 1:
        for ms, slot, pc, lr in rec.iter_unpack(usable):
            if slot >= len(THREAD_NAMES):
                raise ValueError(f"unrecognized thread slot {slot}")
            if not start <= ms / 1000 <= end:
                continue
            first = ms if first is None else first
            last = ms
            name = identify_nro(pc)
            space = SPACE_NRO if name != "outside known text" else SPACE_UNKNOWN
            counts[slot][name] += 1
            buckets[slot][classify_bucket(space, name)] += 1
            locations[slot][name, pc] += 1
            lr_name = identify_nro(lr - 4) if 4 <= lr < 0xFFFFFFFF else "outside known text"
            contexts[slot][name, lr_name] += 1
    else:
        for ms, slot, pc_sp, pc_val, lr_sp, lr_val in rec.iter_unpack(usable):
            if slot >= len(THREAD_NAMES):
                raise ValueError(f"unrecognized thread slot {slot}")
            if not start <= ms / 1000 <= end:
                continue
            first = ms if first is None else first
            last = ms
            name = identify_v2(pc_sp, pc_val)
            lr_name = identify_v2(lr_sp, lr_val)
            counts[slot][name] += 1
            buckets[slot][classify_bucket(pc_sp, name)] += 1
            locations[slot][name, pc_val] += 1
            contexts[slot][name, lr_name] += 1

    if first is None:
        raise ValueError("no samples in the selected interval")
    print(f"Profile format: KFCPRO{version} (build={build_id}, ELF _start=0x{base_addr:x})")
    print(f"Selected samples span {first / 1000:.3f}–{last / 1000:.3f} s after profile init")
    for slot, thread in enumerate(THREAD_NAMES):
        total = sum(counts[slot].values())
        print(f"\n{thread} ({total} samples)")
        if not total:
            continue
        print("  Category breakdown (estimated CPU share)")
        for bname, count in buckets[slot].most_common():
            print(f"    {count / total:6.1%}  {count:6d}  {bname}")
        print(f"  Top {top} symbols / guest blocks")
        for name, count in counts[slot].most_common(top):
            print(f"    {count / total:6.1%}  {count:6d}  {name}")
        print("  Most sampled PCs / guest block VAs")
        for (name, pc), count in locations[slot].most_common(top):
            print(f"    0x{pc:08x}  {count:6d}  {name}")
        print("  PC and link-register context (approximate)")
        for (name, lr_name), count in contexts[slot].most_common(top):
            print(f"    {count:6d}  {name} / {lr_name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("elf", type=Path)
    parser.add_argument("--nm", default=str(DEFAULT_NM))
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--from-seconds", type=float, default=0)
    parser.add_argument("--to-seconds", type=float, default=float("inf"))
    args = parser.parse_args()
    if args.top < 1 or not 0 <= args.from_seconds <= args.to_seconds:
        parser.error("invalid report limit or time range")
    try:
        report(args.profile, args.elf, args.nm, args.top,
               args.from_seconds, args.to_seconds)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
