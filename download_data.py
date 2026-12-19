"""Download only three named UCI files; never extract arbitrary archive paths."""
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
FILES = ("optdigits.tra", "optdigits.tes", "optdigits.names")


def main():
    root = Path(__file__).resolve().parent / "data"
    root.mkdir(exist_ok=True)
    if not all((root / n).exists() for n in FILES):
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        for name in FILES:
            (root / name).write_bytes(archive.read(name))
    manifest = {
        "source": URL,
        "doi": "https://doi.org/10.24432/C50P49",
        "attribution": "E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository",
        "license": "CC BY 4.0, per UCI dataset landing page accessed 2026-10-26",
        "files": {n: {"bytes": (root / n).stat().st_size,
                      "sha256": hashlib.sha256((root / n).read_bytes()).hexdigest()}
                  for n in FILES},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
