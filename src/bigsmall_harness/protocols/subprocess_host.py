"""Zero-Docker process-isolated benchmark host launching any venv/profile worker."""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from bigsmall_harness.protocols.http_service import HttpBenchmarkClient


class SubprocessBenchmarkHost:
    """Spawn an EnvAdapter in an isolated OS process group and return an HttpBenchmarkClient."""

    def __init__(
        self,
        adapter_factory: str,
        *,
        adapter_kwargs: dict[str, Any] | None = None,
        python_executable: str | Path | None = None,
        extra_env: dict[str, str] | None = None,
        startup_timeout_s: float = 30.0,
        cwd: Path | None = None,
    ) -> None:
        self._adapter_factory = adapter_factory
        self._adapter_kwargs = adapter_kwargs or {}
        self._python = str(python_executable or sys.executable)
        self._extra_env = extra_env or {}
        self._startup_timeout_s = startup_timeout_s
        self._cwd = cwd
        self._proc: subprocess.Popen[str] | None = None
        self._ready_dir: tempfile.TemporaryDirectory[str] | None = None
        self._token = secrets.token_hex(16)
        self._base_url: str | None = None

    def start(self) -> HttpBenchmarkClient:
        if self._proc is not None and self._proc.poll() is None and self._base_url:
            return HttpBenchmarkClient(self._base_url, auth_token=self._token)

        self._ready_dir = tempfile.TemporaryDirectory(prefix="bigsmall-bench-host-")
        ready_file = Path(self._ready_dir.name) / "ready.json"
        env = os.environ.copy()
        env.update(self._extra_env)
        src_root = str(Path(__file__).resolve().parents[2])
        existing_pp = env.get("PYTHONPATH", "")
        if src_root not in existing_pp.split(":"):
            env["PYTHONPATH"] = f"{src_root}:{existing_pp}".rstrip(":")
        env["BIGSMALL_BENCH_TOKEN"] = self._token

        cmd = [
            self._python,
            "-m",
            "bigsmall_harness.protocols.worker_entry",
            "--adapter",
            self._adapter_factory,
            "--adapter-kwargs-json",
            json.dumps(self._adapter_kwargs),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--token-env",
            "BIGSMALL_BENCH_TOKEN",
            "--ready-file",
            str(ready_file),
        ]
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self._cwd) if self._cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

        deadline = time.monotonic() + self._startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                stderr = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(
                    f"benchmark worker exited early (code={self._proc.returncode}): {stderr}"
                )
            if ready_file.is_file():
                try:
                    info = json.loads(ready_file.read_text(encoding="utf-8"))
                    url = str(info["url"])
                    client = HttpBenchmarkClient(url, auth_token=self._token, timeout_s=60.0)
                    client.health()
                    self._base_url = url
                    return client
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(0.05)

        self.close()
        raise TimeoutError(
            f"benchmark worker {self._adapter_factory!r} failed to start within "
            f"{self._startup_timeout_s}s"
        )

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            self._proc = None
        if self._ready_dir is not None:
            self._ready_dir.cleanup()
            self._ready_dir = None
        self._base_url = None

    def __enter__(self) -> HttpBenchmarkClient:
        return self.start()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        self.close()
