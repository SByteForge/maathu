"""Download a few native-speaker Kannada clips from Google's FLEURS dataset.

FLEURS (CC-BY-4.0) has the same sentences read aloud in 100+ languages, so for
each Kannada clip we also get the matching English sentence as the reference.

Usage:  uv run python fetch_fleurs.py 5      (5 clips, default)
"""
import csv
import sys
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "google/fleurs"
SPLIT = "dev"  # the smallest split (~200 MB of audio for Kannada)
OUT = Path("samples/fleurs")


def read_tsv(lang: str) -> dict[str, list[str]]:
    path = hf_hub_download(REPO, f"data/{lang}/{SPLIT}.tsv", repo_type="dataset")
    rows = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            # columns: id, file_name, raw_transcription, transcription, ..., num_samples, gender
            rows.setdefault(row[0], row)  # keep first reading of each sentence
    return rows


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    kannada = read_tsv("kn_in")
    english = read_tsv("en_us")

    # Sentences that exist in both languages, shortest audio first (< 15 s)
    shared = [sid for sid in kannada if sid in english]
    shared.sort(key=lambda sid: int(kannada[sid][5]))
    picked = [sid for sid in shared if int(kannada[sid][5]) < 15 * 16000][:n]
    wanted = {kannada[sid][1]: sid for sid in picked}

    print(f"Downloading Kannada {SPLIT} audio (one time, ~200 MB)...")
    tar_path = hf_hub_download(REPO, f"data/kn_in/audio/{SPLIT}.tar.gz", repo_type="dataset")

    OUT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tar:
        for member in tar:
            name = Path(member.name).name
            if name in wanted:
                member.name = name
                tar.extract(member, OUT)

    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "kannada", "english_reference"])
        for fname, sid in wanted.items():
            w.writerow([str(OUT / fname), kannada[sid][2], english[sid][2]])

    print(f"Saved {len(wanted)} clips + manifest.csv in {OUT}/")


if __name__ == "__main__":
    main()
