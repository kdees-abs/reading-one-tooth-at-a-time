"""Download DenPAR (Zenodo record 16645076, CC BY 4.0) and check it against the published MD5.

    python scripts/download_denpar.py --out data/DenPAR
"""
import argparse
import hashlib
import os
import urllib.request
import zipfile

URL = "https://zenodo.org/records/16645076/files/DenPAR%20Radiographs%20Dataset.zip?download=1"
MD5 = "4fcecde6bfa4dc47daec83b1f7856c7f"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/DenPAR")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    z = os.path.join(a.out, "denpar.zip")
    if not os.path.exists(z):
        print("downloading DenPAR (141 MB) ...")
        urllib.request.urlretrieve(URL, z)
    if md5(z) != MD5:
        raise SystemExit(f"MD5 mismatch for {z}: delete it and download again")
    with zipfile.ZipFile(z) as f:
        f.extractall(a.out)
    print(f"ok: {os.path.join(a.out, 'Dataset')}")


if __name__ == "__main__":
    main()
