"""Reproducible commercial bundle packager and archive safety verifier.

Creates dist/yt_shorts_agent_commercial.zip containing source code, example configs,
THIRD_PARTY_NOTICES.md, SETUP_GUIDE.md, and LICENSE-COMMERCIAL.md copied as LICENSE.md,
while strictly excluding secrets, OAuth tokens, databases, caches, and model weights.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

FIXED_ZIP_DATE_TIME = (2026, 1, 1, 0, 0, 0)

FORBIDDEN_DIRS = {
    ".git",
    ".github",
    ".venv",
    "venv",
    "env",
    "secrets",
    "data",
    "inbox",
    "outputs",
    "rendered_shorts",
    "quarantine",
    "tools",
    "models",
    "assets",
    "dist",
    "build",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
    "hf_cache",
    "huggingface",
    "node_modules",
    ".idea",
    ".vscode",
}

FORBIDDEN_EXACT_NAMES = {
    ".env",
    "config.json",
    "autopilot_config.json",
    "license",
    "license-commercial.md",
    ".ds_store",
    "thumbs.db",
}

ALLOWED_ENV_EXAMPLES = {".env.example", "config.example.json"}

FORBIDDEN_FILE_GLOBS = (
    ".env.*",
    "token*.json",
    "client_secret*.json",
    "client_secrets*.json",
    "oauth*.json",
    "credentials*.json",
    "*.db",
    "*.db-wal",
    "*.db-shm",
    "*.sqlite",
    "*.sqlite3",
    "*.log",
    "*.pyc",
    "*.pyo",
    "*.pyd",
    "*.onnx",
    "*.onnx.json",
    "*.safetensors",
    "*.gguf",
    "*.ckpt",
    "*.pt",
    "*.pth",
    "*.bin",
    "*.h5",
    "*.pb",
    "*.tflite",
    "*.mlmodel",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.exe",
    "*.dll",
    "*.so",
    "*.dylib",
    "*.mp4",
    "*.mov",
    "*.mkv",
    "*.webm",
    "*.wav",
    "*.mp3",
    "*.m4a",
    "*.ogg",
    "*.aac",
    "*.part",
    "*.ytdl",
    "*.zip",
    "*.tar",
    "*.tar.gz",
    "*.7z",
)

REQUIRED_ARCHIVE_FILES = (
    "LICENSE.md",
    "THIRD_PARTY_NOTICES.md",
    "SETUP_GUIDE.md",
    "requirements.txt",
    "pyproject.toml",
    ".env.example",
    "config.example.json",
    "main.py",
)

SECRET_CONTENT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z\-_]{20,}")),
    ("google_oauth_secret", re.compile(r"GOCSPX-[0-9A-Za-z\-_]{16,}")),
    ("google_oauth_token", re.compile(r"ya29\.[0-9A-Za-z\-_]{20,}")),
    ("api_sk_token", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9\-_]{20,}\b")),
    (
        "github_pat",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    ),
    ("oauth_client_json", re.compile(r'"installed"\s*:\s*\{[^}]*"client_id"', re.DOTALL)),
    (
        "secret_json_field",
        re.compile(
            r'"(?:client_secret|refresh_token|access_token|private_key)"\s*:\s*"(?!\s*"|<|YOUR_|PLACEHOLDER|example)[^"]{8,}"',
            re.IGNORECASE,
        ),
    ),
)


@dataclass
class ManifestEntry:
    arcname: str
    size_bytes: int


def is_forbidden_dir_name(name: str) -> bool:
    low = name.lower()
    return low in FORBIDDEN_DIRS or low.endswith(".egg-info")


def is_forbidden_archive_path(rel_posix: str, allow_commercial_license_md: bool = True) -> bool:
    """Returns True if a relative archive path violates exclusion rules."""
    parts = [p for p in rel_posix.replace("\\", "/").split("/") if p]
    if not parts:
        return True
    for parent in parts[:-1]:
        if is_forbidden_dir_name(parent):
            return True

    filename = parts[-1]
    low = filename.lower()
    if low in ALLOWED_ENV_EXAMPLES:
        return False
    if allow_commercial_license_md and rel_posix == "LICENSE.md":
        return False
    if low in FORBIDDEN_EXACT_NAMES or is_forbidden_dir_name(low):
        return True
    return any(fnmatch.fnmatch(low, pattern) for pattern in FORBIDDEN_FILE_GLOBS)


def collect_bundle_sources(repo_root: Path) -> List[Tuple[Path, str]]:
    """Collects deterministic (source_path, archive_posix_path) pairs from repo_root."""
    root = repo_root.resolve()
    collected: List[Tuple[Path, str]] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not is_forbidden_dir_name(d))
        cur_dir = Path(dirpath)
        for fname in sorted(filenames):
            src = cur_dir / fname
            rel_posix = src.relative_to(root).as_posix()
            if is_forbidden_archive_path(rel_posix, allow_commercial_license_md=False):
                continue
            collected.append((src, rel_posix))

    commercial_license = root / "LICENSE-COMMERCIAL.md"
    if not commercial_license.is_file():
        raise FileNotFoundError(
            f"Missing commercial license template: {commercial_license}"
        )
    collected.append((commercial_license, "LICENSE.md"))
    collected.sort(key=lambda item: item[1])
    return collected


def scan_bytes_for_secrets(raw_bytes: bytes) -> List[str]:
    """Returns matched secret pattern rule names without exposing secret values."""
    text = raw_bytes.decode("utf-8", errors="ignore")
    if not text:
        return []
    hits: List[str] = []
    for rule_name, pattern in SECRET_CONTENT_PATTERNS:
        if pattern.search(text):
            hits.append(rule_name)
    return hits


def verify_commercial_archive(
    zip_path: Path,
    required_files: Sequence[str] = REQUIRED_ARCHIVE_FILES,
) -> List[ManifestEntry]:
    """Audits every archive entry and aborts with ValueError on any forbidden file or secret."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Archive not found: {zip_path}")

    errors: List[str] = []
    manifest: List[ManifestEntry] = []
    seen_names: set[str] = set()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir():
                continue
            arcname = info.filename.replace("\\", "/")
            seen_names.add(arcname)

            if is_forbidden_archive_path(arcname, allow_commercial_license_md=True):
                errors.append(f"Forbidden archive entry detected: {arcname}")
                continue

            data = zf.read(info.filename)
            if arcname == "LICENSE.md":
                license_text = data.decode("utf-8", errors="ignore")
                if "PolyForm Noncommercial License" in license_text:
                    errors.append("LICENSE.md contains PolyForm Noncommercial text instead of Commercial EULA")

            secret_hits = scan_bytes_for_secrets(data)
            if secret_hits:
                errors.append(
                    f"Potential secret pattern(s) {secret_hits} detected in archive entry: {arcname}"
                )

            manifest.append(ManifestEntry(arcname=arcname, size_bytes=len(data)))

    for req in required_files:
        if req not in seen_names:
            errors.append(f"Missing required root file in archive: {req}")

    if errors:
        raise ValueError("Commercial bundle safety check failed:\n- " + "\n- ".join(errors))
    return manifest


def build_commercial_bundle(
    repo_root: Path,
    output_zip: Path,
) -> List[ManifestEntry]:
    """Builds and verifies a reproducible commercial zip archive."""
    root = repo_root.resolve()
    out = output_zip.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out.with_suffix(".zip.tmp")

    sources = collect_bundle_sources(root)
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for src_path, arcname in sources:
                data = src_path.read_bytes()
                zinfo = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_DATE_TIME)
                zinfo.compress_type = zipfile.ZIP_DEFLATED
                zinfo.external_attr = 0o644 << 16
                zf.writestr(zinfo, data)

        manifest = verify_commercial_archive(tmp_zip)
        if out.exists():
            out.unlink()
        tmp_zip.replace(out)
        return manifest
    except Exception:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass
        raise


def print_manifest(manifest: Iterable[ManifestEntry], output_zip: Path) -> None:
    entries = list(manifest)
    total_raw = sum(e.size_bytes for e in entries)
    zip_size = output_zip.stat().st_size if output_zip.exists() else 0
    print(f"=== Commercial Bundle Manifest ({output_zip}) ===")
    for entry in entries:
        print(f"  {entry.size_bytes:>8} B  {entry.arcname}")
    print(
        f"[OK] Verified {len(entries)} file(s) "
        f"({total_raw:,} bytes uncompressed, {zip_size:,} bytes compressed) with 0 policy/secret violations."
    )


def main(argv: Sequence[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build reproducible commercial distributable zip for yt_shorts_agent."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help="Repository root directory (default: parent of scripts/)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output zip path (default: <root>/dist/yt_shorts_agent_commercial.zip)",
    )
    args = parser.parse_args(argv)

    repo_root = args.root.resolve()
    output_zip = (
        args.output
        if args.output is not None
        else repo_root / "dist" / "yt_shorts_agent_commercial.zip"
    )
    try:
        manifest = build_commercial_bundle(repo_root=repo_root, output_zip=output_zip)
        print_manifest(manifest, output_zip)
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
