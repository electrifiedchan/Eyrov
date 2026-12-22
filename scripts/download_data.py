"""Download the raw data: KTH Actions (3 classes) and 7 Wikimedia Commons test clips.

Usage:  python scripts/download_data.py
Skips files that already exist. Requires ffmpeg on PATH to trim/crop the stock clips.

Sources and licences
--------------------
KTH Actions: https://www.csc.kth.se/cvap/actions/ (non-commercial use).
    C. Schuldt, I. Laptev, B. Caputo. "Recognizing Human Actions: A Local SVM Approach", ICPR 2004.
Stock clips: Wikimedia Commons, licences listed per clip in STOCK below (attribution required;
    clips marked with trim/crop are modified versions of the originals).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evora import ROOT  # noqa: E402

RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "Evora-student-project/0.1 (standing-vs-walking classifier)"}

KTH_URL = "https://www.csc.kth.se/cvap/actions/"
KTH_CLASSES = ["walking", "handwaving", "handclapping"]

C = "https://upload.wikimedia.org/wikipedia/commons/transcoded/"
STOCK = [
    # name, label, group (for splitting), url, licence, author, source page, trim (start, end) or None, crop "w:h:x:y" or None
    ("commons_Walking_in_the_sands.webm", "walking", "sands",
     C + "3/30/Walking_in_the_sands.webm/Walking_in_the_sands.webm.480p.vp9.webm",
     "CC BY 3.0", "sgu18ify", "https://commons.wikimedia.org/wiki/File:Walking_in_the_sands.webm", None, None),
    ("commons_Kobuleti2025ispani-walking_t9-33.mp4", "walking", "kobuleti",
     C + "c/c4/Kobuleti2025ispani-walking.webm/Kobuleti2025ispani-walking.webm.1080p.vp9.webm",
     "CC BY 4.0", "Vitaly Zdanevich", "https://commons.wikimedia.org/wiki/File:Kobuleti2025ispani-walking.webm", (9, 33), None),
    ("commons_Pasejo_en_Hong_Kong_Island_2014.webm", "walking", "hongkong",
     C + "3/3b/Pasejo_en_Hong_Kong_Island_%282014%29.webm/Pasejo_en_Hong_Kong_Island_%282014%29.webm.480p.vp9.webm",
     "CC BY-SA 4.0", "RG72", "https://commons.wikimedia.org/wiki/File:Pasejo_en_Hong_Kong_Island_(2014).webm", None, None),
    ("commons_Bagrati-Cathedral-walking-man_t0-7.5.mp4", "walking", "bagrati",
     C + "2/23/Bagrati-Cathedral2026september-cross-ans-walking-man.webm/Bagrati-Cathedral2026september-cross-ans-walking-man.webm.1080p.vp9.webm",
     "CC BY 4.0", "see source page", "https://commons.wikimedia.org/wiki/File:Bagrati-Cathedral2026september-cross-ans-walking-man.webm", (0, 7.5), None),
    ("commons_Bagrati-Cathedral-walking-man_t12.5-18.mp4", "standing", "bagrati",
     C + "2/23/Bagrati-Cathedral2026september-cross-ans-walking-man.webm/Bagrati-Cathedral2026september-cross-ans-walking-man.webm.1080p.vp9.webm",
     "CC BY 4.0", "see source page", "https://commons.wikimedia.org/wiki/File:Bagrati-Cathedral2026september-cross-ans-walking-man.webm", (12.5, 18), None),
    ("commons_People_waiting_to_cross_the_street_crop_t0-8.mp4", "standing", "crossing",
     C + "d/d2/People_waiting_to_cross_the_street.webm/People_waiting_to_cross_the_street.webm.480p.vp9.webm",
     "CC BY-SA 3.0", "Amada44", "https://commons.wikimedia.org/wiki/File:People_waiting_to_cross_the_street.webm", (0, 8), "280:480:420:0"),
    ("commons_Monahejo_Geghard_04_t14-19.8.mp4", "standing", "geghard",
     C + "6/6d/Mona%C4%A5ejo_Geghard_04.webm/Mona%C4%A5ejo_Geghard_04.webm.480p.vp9.webm",
     "CC BY-SA 4.0", "RG72", "https://commons.wikimedia.org/wiki/File:Mona%C4%A5ejo_Geghard_04.webm", (14, 19.8), None),
]


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  exists  {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  fetch   {url}")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.replace(dest)


def download_kth() -> None:
    print("KTH Actions")
    kth = RAW / "kth"
    fetch(KTH_URL + "00sequences.txt", kth / "00sequences.txt")
    for c in KTH_CLASSES:
        z = kth / "zips" / f"{c}.zip"
        fetch(KTH_URL + f"{c}.zip", z)
        out = kth / "videos" / c
        if out.exists() and any(out.glob("*.avi")):
            continue
        with open(z, "rb") as f:
            if f.read(2) != b"PK":
                raise RuntimeError(f"{z} is not a zip file (server returned an error page?)")
        with zipfile.ZipFile(z) as zf:
            bad = zf.testzip()
            if bad:
                raise RuntimeError(f"Corrupt member {bad} in {z}")
            out.mkdir(parents=True, exist_ok=True)
            zf.extractall(out)


def download_stock() -> None:
    print("Wikimedia Commons test clips")
    stock = RAW / "stock"
    for name, label, _group, url, *_rest, trim, crop in STOCK:
        dest = stock / label / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  exists  {dest.relative_to(ROOT)}")
            continue
        if trim is None and crop is None:
            fetch(url, dest)
            continue
        original = stock / "_originals" / url.rsplit("/", 1)[-1]
        fetch(url, original)
        cmd = ["ffmpeg", "-v", "error", "-y"]
        if trim:
            cmd += ["-ss", str(trim[0]), "-to", str(trim[1])]
        cmd += ["-i", str(original)]
        if crop:
            cmd += ["-vf", f"crop={crop}"]
        cmd += ["-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(dest)]
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True)
        print(f"  made    {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    download_kth()
    download_stock()
    print("Done.")
