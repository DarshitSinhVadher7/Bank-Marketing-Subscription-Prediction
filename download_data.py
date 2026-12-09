"""Put data/bank-additional.csv in place.

Order of attempts:
  1. already there                          -> nothing to do
  2. --local-dir <folder> (or the sibling ../BankDataset folder if it exists)
                                            -> copy bank-additional.csv from it
  3. download the UCI zip and extract the NESTED zip
        bank+marketing.zip  ->  bank-additional.zip  ->  bank-additional/bank-additional.csv
  4. offline / failed                       -> print clear manual instructions

Only bank-additional.csv (4,119 rows) is used. bank-additional-full.csv is never copied.
"""
import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from src.config import DATA_DIR, EXPECTED_ROWS, RAW_CSV

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
TARGET_NAME = "bank-additional.csv"

MANUAL = f"""
MANUAL STEPS
  1. Open https://archive.ics.uci.edu/dataset/222/bank+marketing and click "Download".
  2. Unzip the download. Inside it is a SECOND zip called bank-additional.zip - unzip that too.
  3. Copy  bank-additional/bank-additional.csv  to:
         {RAW_CSV}
     (use the 4,119-row bank-additional.csv, NOT bank-additional-full.csv)
  4. Re-run:  python download_data.py   (it will verify the file)
"""


def verify() -> bool:
    """Cheap sanity check: semicolon file with 4,119 data rows."""
    n_lines = sum(1 for _ in open(RAW_CSV, encoding="utf-8"))
    ok = (n_lines - 1) == EXPECTED_ROWS
    print(f"{RAW_CSV.name}: {n_lines - 1} data rows -> {'OK' if ok else 'WRONG FILE (expected %d)' % EXPECTED_ROWS}")
    return ok


def extract_from_zip_bytes(blob: bytes) -> bool:
    """Find bank-additional.csv inside a zip, descending into nested zips."""
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for name in zf.namelist():
            base = Path(name).name
            if base == TARGET_NAME and "__MACOSX" not in name:
                RAW_CSV.write_bytes(zf.read(name))
                return True
        for name in zf.namelist():
            if name.endswith("bank-additional.zip") and "__MACOSX" not in name:
                return extract_from_zip_bytes(zf.read(name))
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--local-dir", help="folder that already contains bank-additional.csv (searched recursively)")
    args = parser.parse_args()
    DATA_DIR.mkdir(exist_ok=True)

    if RAW_CSV.exists():
        print("Data already present.")
        return 0 if verify() else 1

    # --- local copy (explicit flag, or the BankDataset folder next to this project)
    candidates = [Path(args.local_dir)] if args.local_dir else [DATA_DIR.parent.parent / "BankDataset"]
    for folder in candidates:
        if folder.exists():
            hits = [p for p in folder.rglob(TARGET_NAME) if "__MACOSX" not in str(p)]
            if hits:
                shutil.copyfile(hits[0], RAW_CSV)
                print(f"Copied {hits[0]} -> {RAW_CSV}")
                return 0 if verify() else 1

    # --- download from UCI
    print(f"Downloading {UCI_ZIP_URL} ...")
    try:
        with urllib.request.urlopen(UCI_ZIP_URL, timeout=30) as resp:
            blob = resp.read()
        if extract_from_zip_bytes(blob):
            return 0 if verify() else 1
        print("Downloaded the zip but could not find bank-additional.csv inside it.")
    except Exception as exc:   # offline, DNS, 403, ...
        print(f"Download failed: {exc}")
    print(MANUAL)
    return 1


if __name__ == "__main__":
    sys.exit(main())
