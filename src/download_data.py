"""Tải dữ liệu Oxford-IIIT Pet cần cho bảng chia, không ghi đè tệp có sẵn."""
import csv
import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

from src.common import ROOT, load_config

# Nguồn URL: https://www.robots.ox.ac.uk/~vgg/data/pets/
# Đối chiếu checksum: https://github.com/pytorch/vision/blob/main/torchvision/datasets/oxford_iiit_pet.py
BASE_URL = "https://thor.robots.ox.ac.uk/~vgg/data/pets/"
ARCHIVES = {
    "annotations": "95a8c909bbe2e81eed6a22bccdf3f68f",
    "images": "5c4f3ee8e5d25df40f4fd59a7f44e54c",
}


def download(name, target):
    print(f"Downloading {name}.tar.gz ...", flush=True)
    digest = hashlib.md5(usedforsecurity=False)
    with urlopen(BASE_URL + name + ".tar.gz", timeout=90) as stream, target.open("wb") as out:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            out.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVES[name]:
        raise ValueError(f"Incomplete or invalid Oxford archive: {name}.tar.gz")


def extract_selected(archive, root, paths):
    """Chỉ chép tệp thường khớp chính xác danh sách cho phép, bỏ qua liên kết."""
    pending = set(paths)
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or member.name not in pending:
                continue
            dest = root / member.name
            if not dest.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Invalid destination: {member.name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
            pending.remove(member.name)
    if pending:
        raise ValueError(f"{len(pending)} files missing, e.g. {min(pending)}")


def main():
    manifest = ROOT / load_config()["data"]["csv"]
    root = manifest.parent
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        ids = {r["image_id"] for r in csv.DictReader(f)}
    if len(ids) != 4300 or any(not i.replace("_", "").isalnum() for i in ids):
        raise ValueError("Expected 4300 Oxford image IDs")
    wanted = {
        "annotations": {f"annotations/trimaps/{i}.png" for i in ids}
        | {"annotations/trainval.txt", "annotations/test.txt"},
        "images": {f"images/{i}.jpg" for i in ids},
    }
    for name, paths in wanted.items():
        missing = {p for p in paths if not (root / p).is_file()}
        if missing:
            with tempfile.TemporaryDirectory(dir=root) as temp:
                archive = Path(temp) / (name + ".tar.gz")
                download(name, archive)
                extract_selected(archive, root, missing)
        print(f"{name}: {len(paths)} files present ({len(missing)} added)", flush=True)


if __name__ == "__main__":
    main()
