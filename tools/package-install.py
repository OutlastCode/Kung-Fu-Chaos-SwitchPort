"""Create an SD-card install ZIP from a locally built Switch NRO."""
import argparse
from pathlib import Path
import struct
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
APP = "switch/kungfuchaos/"

def package(nro, output, expected_version=None):
    with nro.open("rb") as f:
        f.seek(0x10)
        if f.read(4) != b"NRO0":
            raise ValueError("Expected a Switch NRO.")
        f.seek(0x18)
        f.seek(struct.unpack("<I", f.read(4))[0])
        aset = f.tell()
        if f.read(4) != b"ASET":
            raise ValueError("Missing application metadata.")
        f.seek(aset + 24)
        nacp, size = struct.unpack("<QQ", f.read(16))
        f.seek(aset + nacp + 0x3060)
        ver = f.read(16).split(b"\0")[0]
        allowed = (expected_version.encode("ascii"),) if expected_version else (b"0.5.13", b"0.6.0", b"0.6.1", b"0.6.2", b"0.6.3")
        if size < 0x3070 or ver not in allowed:
            raise ValueError(f"Unexpected NACP version {ver!r}; expected one of {allowed!r}.")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp)
        artifact = tmp / "install.zip"
        with zipfile.ZipFile(artifact, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(nro, APP + "kfc.nro")
            z.writestr(APP + "game/", b"")
            z.write(ROOT / "switch/release/kfc-gpu.env", APP + "kfc-gpu.env")
            z.write(ROOT / "switch/release/INSTALL.txt", "INSTALL.txt")
            z.write(ROOT / "LICENSE", "licenses/port.txt")
            for name in ("LICENSE", "NOTICE"):
                z.write(ROOT / "third_party/xboxrecomp-kfc" / name, "licenses/xboxrecomp-" + name + ".txt")
            for f in sorted((ROOT / "third_party/xboxrecomp-kfc/LICENSES").glob("*.txt")):
                z.write(f, "licenses/" + f.name)
        artifact.replace(output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nro", type=Path)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--version", default=None, help="Require an exact NACP version (e.g. 0.6.0)")
    args = parser.parse_args()
    package(args.nro, args.zip, expected_version=args.version)
