#!/usr/bin/env python3
"""Reject binaries incompatible with the hard-coded KFC addresses/patches."""
import argparse, hashlib, json, struct, sys
from pathlib import Path
EXPECTED = "ebdd732d77ee72058cbf69fbcc2b9426286e4a1f3a7c50a9fb19a1b5b8b95635"
def verify(path):
    data = Path(path).read_bytes()
    if len(data) < 0x180 or data[:4] != b"XBEH":
        raise ValueError("not a complete XBE header")
    u32 = lambda offset: struct.unpack_from("<I", data, offset)[0]
    base = u32(0x104)
    cert = u32(0x118) - base
    if base != 0x10000 or cert < 0 or cert + 12 > len(data):
        raise ValueError("unexpected base/certificate")
    entry = u32(0x128) ^ 0xA8FC57AB
    title = u32(cert + 8)
    digest = hashlib.sha256(data).hexdigest()
    if title != 0x4D530031 or entry != 0x1D8CB0 or digest != EXPECTED:
        raise ValueError(f"unsupported XBE revision: title={title:08X} entry={entry:08X} sha256={digest}")
    return {"title_id": f"0x{title:08X}", "entry_point": f"0x{entry:08X}",
            "size": len(data), "sha256": digest}
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xbe")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.xbe), indent=2))
    except (OSError, ValueError, struct.error) as error:
        sys.exit(f"Input verification failed: {error}")
