"""Subprocess worker entrypoint that hosts an EnvAdapter behind BenchmarkHttpServer."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import signal
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bigsmall_harness.envs.base import EnvAdapter
from bigsmall_harness.protocols.http_service import BenchmarkHttpServer


def load_adapter_factory(factory_spec: str, kwargs: dict[str, Any]) -> EnvAdapter:
    if ":" not in factory_spec:
        raise ValueError("adapter factory must be in 'module.path:callable_name' format")
    module_name, attr_name = factory_spec.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, attr_name)
    adapter = factory(**kwargs)
    if not isinstance(adapter, EnvAdapter):
        raise TypeError(f"{factory_spec} did not return an EnvAdapter instance")
    return adapter


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Host a BIGsmall-Harness EnvAdapter over HTTP.")
    parser.add_argument("--adapter", required=True, help="module:callable returning EnvAdapter")
    parser.add_argument("--adapter-kwargs-json", default="{}")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--token-env", default="")
    parser.add_argument("--ready-file", type=Path, default=None)
    args = parser.parse_args(argv)

    kwargs = json.loads(args.adapter_kwargs_json)
    if not isinstance(kwargs, dict):
        raise ValueError("--adapter-kwargs-json must decode to a JSON object")
    token = os.environ.get(args.token_env) if args.token_env else None
    adapter = load_adapter_factory(args.adapter, kwargs)
    server = BenchmarkHttpServer(adapter, host=args.host, port=args.port, auth_token=token)

    def _stop_handler(signum: int, frame: object) -> None:
        del signum, frame
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop_handler)
    signal.signal(signal.SIGINT, _stop_handler)

    ready_payload = {"url": server.base_url, "port": server.port, "pid": os.getpid()}
    if args.ready_file is not None:
        args.ready_file.parent.mkdir(parents=True, exist_ok=True)
        args.ready_file.write_text(json.dumps(ready_payload), encoding="utf-8")
    print(json.dumps(ready_payload), flush=True)

    try:
        server.serve_forever()
    except SystemExit:
        pass
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
