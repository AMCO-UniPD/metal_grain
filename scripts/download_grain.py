"""Download and unpack the public Grain 316L benchmark (Zenodo 10.5281/zenodo.22039777, CC BY 4.0, Grain.zip, ~100 MB).

    python scripts/download_grain.py data/
Afterwards pass --data data/ to reproduce_316L.py (it looks for Grain/{val,test}/{images,masks})."""
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/22039777/files/Grain.zip/content"
dst = Path(sys.argv[1] if len(sys.argv) > 1 else "data"); dst.mkdir(parents=True, exist_ok=True)
zf = dst / "Grain.zip"
if not zf.exists():
    print("downloading", URL, flush=True)
    urllib.request.urlretrieve(URL, zf)
with zipfile.ZipFile(zf) as z:
    z.extractall(dst)
print("unpacked in", dst)
