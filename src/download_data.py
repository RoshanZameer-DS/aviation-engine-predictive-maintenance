"""Fetch the NASA C-MAPSS files (44 MB) into data/raw/.

NASA's own server (phm-datasets.s3.amazonaws.com) returned AccessDenied on 2026-12-02, so this uses a
community mirror on Hugging Face that holds the unmodified NASA files. Integrity: file hashes were
cross-checked against a second, independent mirror and row/engine counts match NASA's published figures.
"""
import hashlib
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/DeveloperMindset123/CMAPSS_Jet_Engine_Simulated_Data/resolve/main/"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FILES = [f"{k}_FD00{i}.txt" for k in ("train", "test", "RUL") for i in range(1, 5)]
# sha256 prefixes of the files as verified on 2026-12-02 (identical on two mirrors)
CHECK = {"train_FD001.txt": "963b5e22825b34d8", "test_FD001.txt": "3cda7109ce17bafb",
         "RUL_FD001.txt": "a19c8ec94931949d", "train_FD004.txt": "27ef6160b6a1dcb2", "RUL_FD004.txt": "196b836b85a95ac7"}

if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dest = RAW / f
        if not dest.exists():
            print("downloading", f)
            urllib.request.urlretrieve(BASE + f, dest)
        if f in CHECK:
            h = hashlib.sha256(dest.read_bytes()).hexdigest()[:16]
            assert h == CHECK[f], f"{f}: hash {h} differs from the verified copy"
    print("done:", len(FILES), "files in", RAW)
