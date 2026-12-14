#!/usr/bin/env python3
"""Pull AmpereXceed quantized models and DMTP drafters from Hugging Face.

Zero third-party dependencies (Python 3.8+ stdlib only). Supports curated presets
(`vx pull --list`), arbitrary `owner/repo` Hugging Face repositories, parallel
resumable downloads with atomic `.part` promotion, LFS OID & `SHA256SUMS.txt`
SHA-256 verification, and strict credential/redirect/symlink hygiene.
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_BASE_URL = "https://huggingface.co"
DEFAULT_REV = "main"

PRESETS: Dict[str, Tuple[str, str]] = {
    "qwen4-4.2bpw": (
        "karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw",
        "Qwen4-35B-A3B KO-tuned FITQ 4.2bpw (recommended 12-40GB Ampere / multi-GPU)",
    ),
    "qwen4-4.5bpw": (
        "karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw",
        "Qwen4-35B-A3B KO-tuned FITQ 4.5bpw (balanced 24-40GB / multi-GPU)",
    ),
    "qwen4-5.1bpw": (
        "karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw",
        "Qwen4-35B-A3B KO-tuned FITQ 5.1bpw (high precision 40-80GB A100 / multi-GPU)",
    ),
    "qwen4-3.4bpw": (
        "karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw",
        "Qwen4-35B-A3B KO-tuned FITQ 3.4bpw (fast 1x24GB / 2x12-16GB)",
    ),
    "qwen4-2.2bpw": (
        "karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw",
        "Qwen4-35B-A3B KO-tuned FITQ 2.2bpw (fits single 16GB GPU or 8-12GB offload)",
    ),
    "qwen4-q8": (
        "karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0",
        "Qwen4-35B-A3B KO-tuned Q8_0 (reference precision)",
    ),
    "qwen4-dflash2-b16": (
        "karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16",
        "Qwen4-35B-A3B distilled Block-16 DFlash2 drafter (790 MB, KO+EN, recommended)",
    ),
    "qwen4-dmtp-b16": (
        "karwin7664/Qwen4-35B-A3B-KO-DMTP-B16",
        "Qwen4-35B-A3B distilled Block-16 T1-conditioned DMTP drafter (807 MB, best T=0.7)",
    ),
    "qwen4-dmtp-v4": (
        "karwin7664/Qwen4-35B-A3B-KO-DMTP-v4",
        "Qwen4-35B-A3B KO-tuned Block-8 DMTP-v4 speculative drafter (807 MB)",
    ),
    "flash-3.4bpw": (
        "karwin7664/VX-P6-Uncensored-FITQ-3.4bpw",
        "Qwen3.8-Flash-Next FITQ 3.4bpw (recommended 64GB CMP 170HX / 3x24GB)",
    ),
    "flash-4.2bpw": (
        "karwin7664/VX-P6-Uncensored-FITQ-4.2bpw",
        "Qwen3.8-Flash-Next FITQ 4.2bpw (80GB A100 / CMP 170HX flagship)",
    ),
    "flash-4.5bpw": (
        "karwin7664/VX-P6-Uncensored-FITQ-4.5bpw",
        "Qwen3.8-Flash-Next FITQ 4.5bpw (high precision 80-96GB)",
    ),
    "flash-5.1bpw": (
        "karwin7664/VX-P6-Uncensored-FITQ-5.1bpw",
        "Qwen3.8-Flash-Next FITQ 5.1bpw (flagship precision 2x80GB / 2x64GB)",
    ),
    "flash-nl3": (
        "karwin7664/VX-P6-Uncensored-NL3-CNY256",
        "Qwen3.8-Flash-Next NL3-CNY256 compact non-linear quant",
    ),
    "flash-dflash2": (
        "karwin7664/vx-p6-ko-dflash2-gen3",
        "Qwen3.8-Flash-Next Block-16 KO+EN DFlash2 drafter (1.20 GB, recommended)",
    ),
    "flash-dmtp-b16": (
        "karwin7664/vx-p6-ko-dmtp-b16",
        "Qwen3.8-Flash-Next distilled Block-16 T1-conditioned DMTP drafter (1.23 GB)",
    ),
    "flash-dmtp": (
        "karwin7664/vx-p6-ko-dmtp",
        "Qwen3.8-Flash-Next Block-8 T1-conditioned DMTP drafter (1.23 GB)",
    ),
}

REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
REV_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
MODEL_EXTS = (".gguf", ".vxd", ".safetensors", ".bin", ".json", ".txt", ".jinja")
MODEL_EXACT_NAMES = ("LICENSE", "SHA256SUMS", "SHA256SUMS.txt")


class NonRetryablePullError(RuntimeError):
    """Fatal HTTP, validation, or integrity error."""


def _validated_port(parsed: urllib.parse.SplitResult, url: str, label: str) -> Optional[int]:
    try:
        port = parsed.port
    except ValueError as e:
        raise NonRetryablePullError(f"invalid port in {label}: {url!r}: {e}") from e
    if port is not None and not (1 <= port <= 65535):
        raise NonRetryablePullError(f"out-of-range port in {label}: {url!r}")
    return port


def is_official_hf_origin(url: str) -> bool:
    if not url:
        return False
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except Exception:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if port is not None and port != 443:
        return False
    return (parsed.hostname or "").lower() == "huggingface.co"


def is_loopback_base_url(base_url: str) -> bool:
    if not base_url:
        return False
    try:
        parsed = urllib.parse.urlsplit(base_url)
        port = parsed.port
    except Exception:
        return False
    if parsed.scheme.lower() != "http":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if port is not None and not (1 <= port <= 65535):
        return False
    return (parsed.hostname or "").lower() in ("127.0.0.1", "::1", "localhost")


def validate_url(url: str, label: str = "URL") -> None:
    try:
        parsed = urllib.parse.urlsplit(url)
    except Exception as e:
        raise NonRetryablePullError(f"invalid {label}: {url!r}: {e}") from e
    if parsed.username is not None or parsed.password is not None:
        raise NonRetryablePullError(f"refusing {label} with embedded userinfo credentials: {url!r}")
    scheme = parsed.scheme.lower()
    if scheme == "https":
        if not parsed.hostname:
            raise NonRetryablePullError(f"missing hostname in {label}: {url!r}")
        _validated_port(parsed, url, label)
        return
    if scheme == "http" and is_loopback_base_url(url):
        return
    raise NonRetryablePullError(
        f"refusing unsupported or insecure {label} {url!r} (only https:// or loopback http:// allowed)"
    )


def validate_repo_id(repo: str) -> str:
    if not isinstance(repo, str) or not REPO_RE.fullmatch(repo):
        raise NonRetryablePullError(f"invalid Hugging Face repository id: {repo!r} (expected owner/repo)")
    for seg in repo.split("/"):
        if seg in (".", "..") or ".." in seg:
            raise NonRetryablePullError(f"unsafe repository id: {repo!r}")
    return repo


def validate_rev(rev: str) -> str:
    if not isinstance(rev, str) or not REV_RE.fullmatch(rev):
        raise NonRetryablePullError(f"invalid revision: {rev!r}")
    if rev.endswith("/") or "//" in rev or any(seg in ("", ".", "..") for seg in rev.split("/")):
        raise NonRetryablePullError(f"unsafe revision path: {rev!r}")
    return rev


def validate_rel_path(rel: object) -> str:
    if not isinstance(rel, str) or not rel:
        raise NonRetryablePullError(f"invalid relative path: {rel!r}")
    if rel.startswith("/") or any(ch in rel for ch in ("\\", "?", "#", "\0")) or any(ord(ch) < 32 for ch in rel):
        raise NonRetryablePullError(f"unsafe file path in repository: {rel!r}")
    segs = rel.split("/")
    if any(seg in ("", ".", "..") for seg in segs):
        raise NonRetryablePullError(f"path traversal rejected: {rel!r}")
    return rel


def confined_dest(out_dir: Path, rel: str) -> Path:
    """Resolve `out_dir / rel` while rejecting symlinks on any path component and enforcing confinement."""
    validate_rel_path(rel)
    root = out_dir.resolve()
    cur = root
    for seg in rel.split("/"):
        cur = cur / seg
        if cur.is_symlink():
            raise NonRetryablePullError(f"refusing symlink path inside output directory: {cur}")
    resolved = cur.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as e:
        raise NonRetryablePullError(f"path escapes output directory: {rel!r}") from e
    return resolved


def confined_part(out_dir: Path, dest: Path) -> Path:
    root = out_dir.resolve()
    part = dest.with_name(dest.name + ".part")
    if part.is_symlink():
        raise NonRetryablePullError(f"refusing symlink staging file: {part}")
    resolved = part.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as e:
        raise NonRetryablePullError(f"staging path escapes output directory: {part}") from e
    return part


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization on cross-origin redirects and block HTTPS downgrades or unsafe schemes."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            orig = urllib.parse.urlsplit(req.full_url)
            raw_dest = urllib.parse.urlsplit(newurl)
            if raw_dest.scheme and not raw_dest.hostname:
                raise NonRetryablePullError(f"refusing redirect without hostname: {newurl!r}")
            resolved = urllib.parse.urljoin(req.full_url, newurl)
            dest = urllib.parse.urlsplit(resolved)
        except ValueError as e:
            raise NonRetryablePullError(f"malformed redirect URL {newurl!r}: {e}") from e
        orig_scheme = orig.scheme.lower()
        dest_scheme = dest.scheme.lower()
        if dest_scheme not in ("https", "http"):
            raise NonRetryablePullError(f"refusing redirect to unsupported scheme {dest_scheme!r}")
        if orig_scheme == "https" and dest_scheme != "https":
            raise NonRetryablePullError(f"refusing insecure HTTPS->{dest_scheme!r} redirect")
        if dest.username is not None or dest.password is not None:
            raise NonRetryablePullError(f"refusing redirect with embedded credentials: {resolved!r}")
        if not dest.hostname:
            raise NonRetryablePullError(f"refusing redirect without hostname: {resolved!r}")
        orig_port = _validated_port(orig, req.full_url, "origin URL") or (443 if orig_scheme == "https" else 80)
        dest_port = _validated_port(dest, resolved, "redirect URL") or (443 if dest_scheme == "https" else 80)
        if dest_scheme == "http" and not is_loopback_base_url(resolved):
            raise NonRetryablePullError(f"refusing redirect to non-loopback plaintext HTTP host {dest.hostname!r}")
        new_req = super().redirect_request(req, fp, code, msg, headers, resolved)
        if new_req is not None:
            same_origin = (
                orig_scheme == dest_scheme
                and (orig.hostname or "").lower() == (dest.hostname or "").lower()
                and orig_port == dest_port
            )
            if not same_origin:
                for k in [k for k in list(new_req.headers) if k.lower() == "authorization"]:
                    del new_req.headers[k]
                for k in [k for k in list(new_req.unredirected_hdrs) if k.lower() == "authorization"]:
                    del new_req.unredirected_hdrs[k]
        return new_req


def _build_safe_opener() -> urllib.request.OpenerDirector:
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
        _SafeRedirectHandler(),
    ):
        opener.add_handler(handler)
    return opener


_HTTP_OPENER = _build_safe_opener()


def resolve_token(base_url: str, no_hf_token: bool) -> Tuple[Optional[str], bool]:
    if no_hf_token or os.environ.get("VX_NO_HF_TOKEN") == "1":
        return None, False
    if is_official_hf_origin(base_url):
        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        return (tok.strip() if tok and tok.strip() else None), False
    mtok = os.environ.get("VX_PULL_MIRROR_TOKEN")
    return (mtok.strip() if mtok and mtok.strip() else None), True


def http_open(url: str, token: Optional[str], allow_mirror_token: bool,
              start_byte: Optional[int] = None, retries: int = 6):
    validate_url(url, "request URL")
    headers = {"User-Agent": "amperexceed-pull/1.0"}
    if token and (is_official_hf_origin(url) or allow_mirror_token):
        headers["Authorization"] = f"Bearer {token}"
    if start_byte is not None and start_byte > 0:
        headers["Range"] = f"bytes={start_byte}-"
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            return _HTTP_OPENER.open(req, timeout=60)
        except NonRetryablePullError:
            raise
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404, 410, 416):
                raise NonRetryablePullError(f"HTTP {e.code} on {url}: {e}") from e
            last_err = e
        except Exception as e:
            last_err = e
        if attempt + 1 >= retries:
            break
        wait = min(16, 2 ** attempt)
        print(f"  [retry {attempt + 1}/{retries}] {last_err} -> sleep {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"request failed after {retries} retries for {url}: {last_err}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(text: str, prefix_dir: str = "") -> Dict[str, str]:
    out: Dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if not m:
            continue
        digest = m.group(1).lower()
        rel = m.group(2).strip()
        if rel.startswith("./"):
            rel = rel[2:]
        validate_rel_path(rel)
        full_rel = f"{prefix_dir}/{rel}" if prefix_dir else rel
        validate_rel_path(full_rel)
        out[full_rel] = digest
    return out


def should_pull_file(rel: str, include_all: bool) -> bool:
    name = rel.rsplit("/", 1)[-1]
    if name.startswith("."):
        return False
    if include_all:
        return True
    if name in MODEL_EXACT_NAMES:
        return True
    low = name.lower()
    if low == "readme.md":
        return False
    return low.endswith(MODEL_EXTS)


def list_repo_files(base_url: str, repo: str, rev: str,
                    token: Optional[str], allow_mirror_token: bool) -> List[Dict]:
    root = base_url.rstrip("/")
    validate_url(root, "base URL")
    validate_repo_id(repo)
    validate_rev(rev)
    url = (
        f"{root}/api/models/{urllib.parse.quote(repo, safe='/')}/tree/"
        f"{urllib.parse.quote(rev, safe='/')}?recursive=1"
    )
    with http_open(url, token, allow_mirror_token) as r:
        data = json.loads(r.read().decode("utf-8"))
    if not isinstance(data, list):
        raise NonRetryablePullError(f"unexpected tree response from {url}")
    files: List[Dict] = []
    for entry in data:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        rel = validate_rel_path(entry.get("path"))
        size = entry.get("size")
        lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else None
        oid = None
        if lfs:
            if isinstance(lfs.get("size"), int):
                size = lfs["size"]
            raw_oid = lfs.get("oid")
            if isinstance(raw_oid, str) and SHA256_RE.fullmatch(raw_oid):
                oid = raw_oid.lower()
        files.append({"path": rel, "size": size if isinstance(size, int) else None, "sha256": oid})
    return files


def resolve_file_url(base_url: str, repo: str, rev: str, rel: str) -> str:
    root = base_url.rstrip("/")
    validate_url(root, "base URL")
    validate_repo_id(repo)
    validate_rev(rev)
    validate_rel_path(rel)
    return (
        f"{root}/{urllib.parse.quote(repo, safe='/')}/resolve/"
        f"{urllib.parse.quote(rev, safe='/')}/{urllib.parse.quote(rel, safe='/')}"
    )


def _parse_int_header(headers, name: str) -> Optional[int]:
    if not headers:
        return None
    raw = headers.get(name)
    if raw is None:
        return None
    try:
        v = int(raw.strip())
        return v if v >= 0 else None
    except ValueError:
        return None


def download_one(base_url: str, repo: str, rev: str, rel: str,
                 out_dir: Path, expected_size: Optional[int], expected_sha: Optional[str],
                 token: Optional[str], allow_mirror_token: bool,
                 print_lock: threading.Lock, retries: int = 6) -> Tuple[str, int, str]:
    dest = confined_dest(out_dir, rel)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.is_symlink() or not dest.is_file():
            raise NonRetryablePullError(f"refusing non-regular or symlink destination: {dest}")
        sz = dest.stat().st_size
        size_ok = expected_size is None or sz == expected_size
        if size_ok:
            if expected_sha:
                got = sha256_file(dest)
                if got == expected_sha:
                    with print_lock:
                        print(f"  [cached] {rel} ({sz / 1e6:.2f} MB, sha256 ok)", flush=True)
                    return rel, sz, "cached"
                with print_lock:
                    print(f"  [redownload] {rel}: existing file failed sha256 check", flush=True)
            else:
                with print_lock:
                    print(f"  [cached] {rel} ({sz / 1e6:.2f} MB)", flush=True)
                return rel, sz, "cached"

    part = confined_part(out_dir, dest)
    url = resolve_file_url(base_url, repo, rev, rel)
    written = 0
    last_err: Optional[Exception] = None

    for attempt in range(retries):
        part = confined_part(out_dir, dest)
        part_exists = part.exists() and part.is_file()
        resume_from = part.stat().st_size if part_exists else 0
        if expected_size is not None and resume_from > expected_size:
            part.unlink(missing_ok=True)
            part_exists = False
            resume_from = 0

        # If a previous run finished writing .part right before atomic promotion, verify and promote directly.
        if expected_size is not None and part_exists and resume_from == expected_size:
            written = resume_from
            if expected_sha:
                got = sha256_file(part)
                if got == expected_sha:
                    break
                part.unlink(missing_ok=True)
                part_exists = False
                resume_from = 0
            else:
                break

        try:
            if resume_from > 0:
                try:
                    resp = http_open(url, token, allow_mirror_token, start_byte=resume_from, retries=2)
                except NonRetryablePullError as e:
                    if "HTTP 416" in str(e):
                        part.unlink(missing_ok=True)
                        resume_from = 0
                        resp = http_open(url, token, allow_mirror_token, start_byte=None, retries=2)
                    else:
                        raise
            else:
                resp = http_open(url, token, allow_mirror_token, start_byte=None, retries=2)

            with resp:
                status = getattr(resp, "status", 200)
                cl = _parse_int_header(resp.headers, "Content-Length")
                total_from_header: Optional[int] = None
                mode = "wb"
                if resume_from > 0:
                    cr = resp.headers.get("Content-Range", "")
                    m = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", cr.strip())
                    if status == 206 and m and int(m.group(1)) == resume_from:
                        mode = "ab"
                        if m.group(3) != "*":
                            total_from_header = int(m.group(3))
                        elif cl is not None:
                            total_from_header = resume_from + cl
                    else:
                        resume_from = 0
                        mode = "wb"
                        total_from_header = cl
                else:
                    total_from_header = cl

                effective_expected = expected_size if expected_size is not None else total_from_header
                written = resume_from
                body_bytes = 0
                with part.open(mode) as f:
                    while True:
                        buf = resp.read(1 << 20)
                        if not buf:
                            break
                        f.write(buf)
                        written += len(buf)
                        body_bytes += len(buf)

                if cl is not None and body_bytes != cl:
                    raise OSError(f"truncated body for {rel}: read {body_bytes} bytes, Content-Length {cl}")
                if effective_expected is not None and written != effective_expected:
                    raise OSError(f"short download for {rel}: got {written} bytes, expected {effective_expected}")
                break
        except NonRetryablePullError:
            raise
        except (OSError, http.client.HTTPException, RuntimeError) as e:
            last_err = e
            if attempt + 1 >= retries:
                raise NonRetryablePullError(
                    f"download failed for {rel} after {retries} attempts: {last_err}"
                ) from e
            wait = min(16, 2 ** attempt)
            with print_lock:
                print(f"  [retry {attempt + 1}/{retries}] {rel}: {e} -> sleep {wait}s", flush=True)
            time.sleep(wait)

    if expected_size is not None and written != expected_size:
        raise NonRetryablePullError(f"size mismatch for {rel}: got {written} bytes, expected {expected_size}")
    if expected_sha:
        got = sha256_file(part)
        if got != expected_sha:
            part.unlink(missing_ok=True)
            raise NonRetryablePullError(f"SHA-256 mismatch for {rel}: got {got}, expected {expected_sha}")
    # Re-verify confinement right before atomic promote.
    dest = confined_dest(out_dir, rel)
    os.replace(part, dest)
    with print_lock:
        tag = "sha256 ok" if expected_sha else "ok"
        print(f"  [done]   {rel} ({written / 1e6:.2f} MB, {tag})", flush=True)
    return rel, written, "downloaded"


def verify_local_dir(out_dir: Path) -> int:
    sums_name: Optional[str] = None
    for cand in ("SHA256SUMS.txt", "SHA256SUMS"):
        p = out_dir / cand
        if p.exists() or p.is_symlink():
            sums_name = cand
            break
    if not sums_name:
        print(f"vx pull --check: no SHA256SUMS.txt found in {out_dir}", file=sys.stderr)
        return 1
    sums_path = confined_dest(out_dir, sums_name)
    if not sums_path.is_file():
        print(f"vx pull --check: {sums_path} is not a regular file", file=sys.stderr)
        return 1
    expected = parse_sha256sums(sums_path.read_text(encoding="utf-8"))
    if not expected:
        print(f"vx pull --check: {sums_path} lists 0 files", file=sys.stderr)
        return 1
    ok = 0
    bad = 0
    for rel, want in expected.items():
        p = confined_dest(out_dir, rel)
        if not p.is_file():
            print(f"  [missing]  {rel}")
            bad += 1
            continue
        got = sha256_file(p)
        if got == want:
            print(f"  [ok]       {rel}")
            ok += 1
        else:
            print(f"  [mismatch] {rel}: got {got}, expected {want}")
            bad += 1
    print(f"SHA-256 check in {out_dir}: {ok} ok, {bad} bad")
    return 0 if bad == 0 else 1


def print_presets() -> None:
    print("Curated AmpereXceed presets (use `vx pull <preset>` or `vx pull <owner/repo>`):")
    for key, (repo, desc) in PRESETS.items():
        print(f"  {key:<16} -> {repo:<45}  {desc}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pull AmpereXceed GGUF models and DMTP drafters from Hugging Face.")
    ap.add_argument("target", nargs="?", help="Preset name (see --list) or Hugging Face owner/repo")
    ap.add_argument("--list", action="store_true", help="List curated model and drafter presets")
    ap.add_argument("--dir", dest="out_dir", default=None, help="Output directory (default: ./models/<repo-name>)")
    ap.add_argument("--rev", default=DEFAULT_REV, help="Hugging Face revision/branch (default: main)")
    ap.add_argument("--conns", type=int, default=4, help="Parallel file downloads (default: 4)")
    ap.add_argument("--all", dest="include_all", action="store_true", help="Download all non-hidden files")
    ap.add_argument("--check", action="store_true", help="Verify SHA256SUMS.txt in --dir offline")
    ap.add_argument("--yes", action="store_true", help="Skip confirmation prompt")
    ap.add_argument("--no-hf-token", action="store_true", help="Do not send HF_TOKEN / HUGGING_FACE_HUB_TOKEN")
    args = ap.parse_args(argv)

    if args.list:
        print_presets()
        return 0
    if args.check:
        if not args.out_dir and not args.target:
            ap.error("--check requires --dir DIR or a target directory")
        return verify_local_dir(Path(args.out_dir or args.target))
    if not args.target:
        print_presets()
        return 0
    if args.conns < 1:
        ap.error("--conns must be >= 1")

    repo = PRESETS[args.target][0] if args.target in PRESETS else args.target
    validate_repo_id(repo)
    validate_rev(args.rev)
    repo_leaf = repo.split("/", 1)[1]
    out_dir = Path(args.out_dir) if args.out_dir else (Path("models") / repo_leaf)
    base_url = (os.environ.get("VX_PULL_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    validate_url(base_url, "VX_PULL_BASE_URL")
    token, allow_mirror_token = resolve_token(base_url, args.no_hf_token)

    print(f"Inspecting {base_url}/{repo} (rev {args.rev}) ...", flush=True)
    all_files = list_repo_files(base_url, repo, args.rev, token, allow_mirror_token)
    selected = [f for f in all_files if should_pull_file(f["path"], args.include_all)]
    if not selected:
        raise NonRetryablePullError(f"no downloadable model files found in {repo}")

    total_bytes = sum(f["size"] or 0 for f in selected)
    print(f"Target directory: {out_dir}")
    print(f"Files to pull   : {len(selected)} ({total_bytes / 1e9:.2f} GB)")
    if not args.yes and sys.stdin.isatty():
        ans = input("Download now? [y/N] ").strip().lower()
        if ans not in ("y", "yes"):
            print("Cancelled.")
            return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    print_lock = threading.Lock()
    sha_map: Dict[str, str] = {}

    # Download SHA256SUMS files first so every artifact is verified before atomic promotion.
    sums_entries = [f for f in selected if f["path"].rsplit("/", 1)[-1] in ("SHA256SUMS.txt", "SHA256SUMS")]
    other_entries = [f for f in selected if f not in sums_entries]
    for sf in sums_entries:
        download_one(
            base_url, repo, args.rev, sf["path"], out_dir,
            sf["size"], sf["sha256"], token, allow_mirror_token, print_lock
        )
        p = confined_dest(out_dir, sf["path"])
        prefix_dir = sf["path"].rsplit("/", 1)[0] if "/" in sf["path"] else ""
        sha_map.update(parse_sha256sums(p.read_text(encoding="utf-8"), prefix_dir=prefix_dir))

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.conns, max(1, len(other_entries)))) as ex:
        futs = []
        for entry in other_entries:
            rel = entry["path"]
            want_sha = sha_map.get(rel) or entry["sha256"]
            futs.append(ex.submit(
                download_one, base_url, repo, args.rev, rel, out_dir,
                entry["size"], want_sha, token, allow_mirror_token, print_lock
            ))
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    ggufs = sorted(p for p in out_dir.glob("*.gguf"))
    print(f"\nPulled {repo} into {out_dir}")
    if ggufs:
        print(f"Next: vx serve {ggufs[0]}")
    elif (out_dir / "config.json").is_file():
        print(f"Next: VX_DFLASH2_MODEL={out_dir} vx serve <model.gguf>")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (NonRetryablePullError, RuntimeError, OSError) as e:
        print(f"vx pull: error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nvx pull: interrupted (re-run the same command to resume)", file=sys.stderr)
        sys.exit(130)
