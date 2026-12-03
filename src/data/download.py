"""Download and extract NASA C-MAPSS dataset files into data/raw/."""

from __future__ import annotations

import argparse
import io
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from src.data.validate import DEFAULT_CONFIG_PATH, load_data_config

DEFAULT_DOWNLOAD_URLS = [
    "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1",
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
]


def expected_subset_files(subset: str) -> tuple[str, str, str]:
    """Return expected (train, test, RUL) filenames for a C-MAPSS subset."""
    return (f"train_{subset}.txt", f"test_{subset}.txt", f"RUL_{subset}.txt")


def _extract_matching_files(
    zip_source: Path | io.BytesIO,
    target_names: set[str],
    dest_dir: Path,
) -> set[str]:
    """Extract target filenames from a zip archive, including one level of nested zip."""
    extracted: set[str] = set()
    with zipfile.ZipFile(zip_source, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            member_name = Path(member.filename).name
            if member_name in target_names:
                out_path = dest_dir / member_name
                with zf.open(member, "r") as src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.add(member_name)
            elif member_name.lower().endswith(".zip") and extracted != target_names:
                nested_bytes = io.BytesIO(zf.read(member))
                extracted.update(
                    _extract_matching_files(nested_bytes, target_names - extracted, dest_dir)
                )
    return extracted


def download_cmapss(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    force: bool = False,
    timeout: int = 15,
) -> list[Path]:
    """Download and extract configured C-MAPSS subset files into raw_dir.

    Skips downloading when all expected files already exist and are non-empty,
    unless ``force=True``. Raises ``RuntimeError`` with details if all mirrors fail
    or expected files cannot be extracted.
    """
    config = load_data_config(config_path)
    subsets: list[str] = list(config["dataset"]["subsets"])
    raw_dir = Path(config["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    target_filenames = [name for subset in subsets for name in expected_subset_files(subset)]
    target_paths = [raw_dir / name for name in target_filenames]

    if not force and all(p.exists() and p.stat().st_size > 0 for p in target_paths):
        print(f"All expected C-MAPSS files already exist in {raw_dir}. Skipping download.")
        return target_paths

    urls: list[str] = list(config["dataset"].get("download_urls") or DEFAULT_DOWNLOAD_URLS)
    errors: list[str] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        archive_path = Path(tmp_dir) / "CMAPSSData.zip"
        downloaded = False

        for url in urls:
            print(f"Attempting download from {url} ...")
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "cmapss-rul-mlops/0.1"},
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if getattr(resp, "status", 200) >= 400:
                        raise RuntimeError(f"HTTP status {resp.status}")
                    expected_len = resp.headers.get("Content-Length")
                    with archive_path.open("wb") as out:
                        shutil.copyfileobj(resp, out)
                if expected_len is not None and archive_path.stat().st_size != int(expected_len):
                    raise RuntimeError(
                        f"Incomplete download ({archive_path.stat().st_size}/{expected_len} bytes)"
                    )
                if not zipfile.is_zipfile(archive_path):
                    raise RuntimeError("Downloaded response is not a valid zip archive")
                downloaded = True
                break
            except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
                print(f"Download failed from {url}: {exc}")
                errors.append(f"{url} -> {exc}")

        if not downloaded:
            error_details = "\n  - ".join(errors)
            raise RuntimeError(
                "Failed to download NASA C-MAPSS dataset from all configured URLs:\n"
                f"  - {error_details}\n"
                f"Please place {', '.join(target_filenames)} manually into {raw_dir}."
            )

        try:
            extracted = _extract_matching_files(archive_path, set(target_filenames), raw_dir)
        except zipfile.BadZipFile as exc:
            raise RuntimeError(
                f"Downloaded archive is corrupted or not a valid zip file: {exc}"
            ) from exc

    missing = [name for name in target_filenames if name not in extracted]
    if missing:
        raise RuntimeError(
            f"Archive extracted, but expected files were missing: {', '.join(missing)}"
        )

    empty = [p.name for p in target_paths if not p.exists() or p.stat().st_size == 0]
    if empty:
        raise RuntimeError(f"Extracted files are missing or empty: {', '.join(empty)}")

    print(f"Downloaded and extracted {len(target_paths)} C-MAPSS files to {raw_dir}.")
    return target_paths


def main() -> None:
    """CLI entrypoint for downloading the NASA C-MAPSS dataset."""
    parser = argparse.ArgumentParser(description="Download NASA C-MAPSS dataset files.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to data configuration YAML.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if raw files already exist.",
    )
    args = parser.parse_args()
    download_cmapss(config_path=args.config, force=args.force)


if __name__ == "__main__":
    main()
