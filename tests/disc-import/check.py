"""Exercise the importer with the owner's XISO and existing extracted reference."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.digest()

def check(binary, iso, reference):
    with tempfile.TemporaryDirectory() as tmp:
        game = Path(tmp) / "game"
        game.mkdir()
        def run(expected, stop=0):
            env = dict(os.environ, KFC_TEST_STOP_AT=str(stop)) if stop else os.environ.copy()
            if not stop:
                env.pop("KFC_TEST_STOP_AT", None)
            proc = subprocess.run([binary, game], env=env, capture_output=True, text=True)
            output = (proc.stdout + proc.stderr).strip()
            assert proc.returncode == expected and "Sanitizer" not in output and "runtime error:" not in output, output
            return output
        assert "Place your Xbox ISO" in run(1)
        invalid = game / "bad.iso"
        invalid.write_bytes(b"invalid")
        assert "Unsupported disc" in run(1)
        image = game / "my disc.XISO"
        image.symlink_to(iso.resolve())
        assert "exactly one" in run(1)
        invalid.unlink()
        assert "Import stopped" in run(1, 5000000)
        installed = game / "imported"
        assert not installed.exists()
        stage = game / ".kfc-importing"
        with (stage / "default.xbe").open("r+b") as f:
            f.write(b"BAD!")
        assert run(0) == "imported" and not stage.exists()
        actual = {p.relative_to(installed) for p in installed.rglob("*") if p.is_file()}
        expected = {p.relative_to(reference) for p in reference.rglob("*") if p.is_file() and p.name != ".DS_Store"}
        assert actual == expected and len(actual) == 400
        assert all(digest(installed / path) == digest(reference / path) for path in actual)
        image.unlink()
        assert run(0) == "imported"
        (game / "default.xbe").touch()
        assert run(0) == "existing"
        print("PASS: input errors, interrupted import, repair, 400 file hashes, ISO removal and existing install")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "iso", "reference"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    check(a.binary.resolve(), a.iso, a.reference)
