#!/usr/bin/env python3
"""Offline tests for scripts/vx_pull.py and `vx pull`."""
import argparse
import hashlib
import http.server
import json
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeHFState:
    def __init__(self, files, redirect_port=None, bad_tree=False):
        self.files = files
        self.redirect_port = redirect_port
        self.bad_tree = bad_tree
        self.seen_auth = []
        self.redirect_seen_auth = []


def start_server(handler_cls):
    class ReusableTCPServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True

    srv = ReusableTCPServer(("127.0.0.1", 0), handler_cls)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, srv.server_address[1]


def run_cmd(cmd, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vx", required=True)
    ap.add_argument("--script", required=True)
    args = ap.parse_args()

    # 1) CLI preset list works offline via both script and `vx pull --list`
    r = run_cmd([args.vx, "pull", "--list", "--tool", args.script, "--python", sys.executable])
    assert r.returncode == 0, f"vx pull --list failed: {r.stderr}"
    for key in (
        "qwen4-4.5bpw",
        "qwen4-dflash2-b16",
        "qwen4-dmtp-b16",
        "qwen4-dmtp-v4",
        "flash-3.4bpw",
        "flash-4.2bpw",
        "flash-5.1bpw",
        "flash-dflash2",
        "flash-dmtp-b16",
    ):
        assert key in r.stdout, f"missing preset {key!r} in:\n{r.stdout}"

    model_blob = b"GGUF" + b"VoltaXceed-test-shard-" * 200
    cfg_blob = b'{"model_type":"qwen4_dmtp"}\n'
    empty_blob = b""
    sums_blob = (
        f"{sha256_bytes(model_blob)}  test-00001-of-00001.gguf\n"
        f"{sha256_bytes(cfg_blob)}  config.json\n"
        f"{sha256_bytes(empty_blob)}  empty.txt\n"
    ).encode("utf-8")
    files = {
        "test-00001-of-00001.gguf": model_blob,
        "config.json": cfg_blob,
        "empty.txt": empty_blob,
        "SHA256SUMS.txt": sums_blob,
        "README.md": b"# ignored by default\n",
    }

    state = FakeHFState(files)

    # Secondary loopback server to test cross-origin Authorization stripping on redirects.
    class RedirectTargetHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            state.redirect_seen_auth.append(self.headers.get("Authorization"))
            data = files["config.json"]
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    red_srv, red_port = start_server(RedirectTargetHandler)
    state.redirect_port = red_port

    class PrimaryHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            state.seen_auth.append(self.headers.get("Authorization"))
            if self.path.startswith("/api/models/karwin7664/test-repo/tree/"):
                if state.bad_tree:
                    payload = [{"type": "file", "path": "../escape.gguf", "size": 4}]
                else:
                    payload = [
                        {
                            "type": "file",
                            "path": name,
                            "size": len(blob),
                            "lfs": {"oid": sha256_bytes(blob), "size": len(blob)} if name.endswith(".gguf") else None,
                        }
                        for name, blob in state.files.items()
                    ]
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            prefix = "/karwin7664/test-repo/resolve/main/"
            if self.path.startswith(prefix):
                rel = self.path[len(prefix):]
                if rel == "config.json" and state.redirect_port:
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{state.redirect_port}/blob")
                    self.end_headers()
                    return
                if rel in state.files:
                    data = state.files[rel]
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        start = int(rng.split("=", 1)[1].split("-", 1)[0])
                        part = data[start:]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                        self.send_header("Content-Length", str(len(part)))
                        self.end_headers()
                        self.wfile.write(part)
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.send_response(404)
            self.end_headers()

    srv, port = start_server(PrimaryHandler)
    try:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "pulled"
            out_dir.mkdir()
            # Pre-seed a partial .part file to test HTTP 206 resume
            (out_dir / "test-00001-of-00001.gguf.part").write_bytes(model_blob[:500])

            env = os.environ.copy()
            env["VX_PULL_BASE_URL"] = f"http://127.0.0.1:{port}"
            env["HF_TOKEN"] = "hf_must_not_leak_to_mirror"
            env["VX_PULL_MIRROR_TOKEN"] = "mirror_secret_token"

            r = run_cmd(
                [args.vx, "pull", "karwin7664/test-repo", "--dir", str(out_dir), "--yes", "--conns", "2",
                 "--tool", args.script, "--python", sys.executable],
                env=env,
            )
            assert r.returncode == 0, f"pull failed: stdout={r.stdout}\nstderr={r.stderr}"
            assert (out_dir / "test-00001-of-00001.gguf").read_bytes() == model_blob
            assert (out_dir / "config.json").read_bytes() == cfg_blob
            assert not (out_dir / "README.md").exists(), "README.md should be skipped by default"
            assert not (out_dir / "test-00001-of-00001.gguf.part").exists(), ".part should be atomically promoted"

            # Verify HF_TOKEN was never sent to mirror, mirror token was sent to primary, and stripped on cross-origin redirect
            assert all(a != "Bearer hf_must_not_leak_to_mirror" for a in state.seen_auth), state.seen_auth
            assert any(a == "Bearer mirror_secret_token" for a in state.seen_auth), state.seen_auth
            assert state.redirect_seen_auth == [None], f"Auth leaked on cross-origin redirect: {state.redirect_seen_auth}"

            # Offline --check passes
            rc = run_cmd(
                [args.vx, "pull", "--check", "--dir", str(out_dir), "--tool", args.script, "--python", sys.executable],
                env=env,
            )
            assert rc.returncode == 0, f"--check failed: {rc.stdout} {rc.stderr}"

            # Tampering fails --check
            (out_dir / "config.json").write_bytes(b"corrupted")
            rc_bad = run_cmd(
                [args.vx, "pull", "--check", "--dir", str(out_dir), "--tool", args.script, "--python", sys.executable],
                env=env,
            )
            assert rc_bad.returncode != 0, "tampered file should fail --check"

            # Path traversal entry in tree API is rejected
            state.bad_tree = True
            out_dir2 = Path(td) / "pulled2"
            r_trav = run_cmd(
                [args.vx, "pull", "karwin7664/test-repo", "--dir", str(out_dir2), "--yes",
                 "--tool", args.script, "--python", sys.executable],
                env=env,
            )
            assert r_trav.returncode != 0, "path traversal should be rejected"
            assert not (Path(td) / "escape.gguf").exists()
            state.bad_tree = False

            # Unsafe --rev traversal is rejected
            r_rev = run_cmd(
                [args.vx, "pull", "karwin7664/test-repo", "--rev", "../evil", "--dir", str(out_dir2), "--yes",
                 "--tool", args.script, "--python", sys.executable],
                env=env,
            )
            assert r_rev.returncode != 0, "traversal --rev should be rejected"

            # Symlink .part attack is rejected without overwriting target outside out_dir
            if os.name != "nt":
                out_dir3 = Path(td) / "pulled3"
                out_dir3.mkdir()
                victim = Path(td) / "victim.txt"
                victim.write_bytes(b"KEEP_ME_SAFE")
                (out_dir3 / "config.json.part").symlink_to(victim)
                r_sym = run_cmd(
                    [args.vx, "pull", "karwin7664/test-repo", "--dir", str(out_dir3), "--yes",
                     "--tool", args.script, "--python", sys.executable],
                    env=env,
                )
                assert r_sym.returncode != 0, "symlink .part should be rejected"
                assert victim.read_bytes() == b"KEEP_ME_SAFE", "symlink victim must remain untouched"
    finally:
        srv.shutdown()
        red_srv.shutdown()

    print("test_vx_pull_offline: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
