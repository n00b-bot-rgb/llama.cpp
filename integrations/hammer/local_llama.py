#!/usr/bin/env python3
"""Launch an explicit local GGUF or check an authenticated loopback server."""

import argparse
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from urllib.parse import urlsplit, urlunsplit

ALIAS = "hammer-local"
EMBED_ALIAS = "hammer-embed"
MAX_RESPONSE = 2 * 1024 * 1024


def model_alias(mode):
    if mode not in ("chat", "embeddings"):
        raise ValueError("mode must be chat or embeddings")
    return ALIAS if mode == "chat" else EMBED_ALIAS


def loopback(value):
    try:
        address = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValueError("host must be a numeric loopback address") from exc
    if not address.is_loopback or "%" in value:
        raise ValueError("host must be a numeric loopback address")
    return str(address)


def base_url(value):
    parsed = urlsplit(value)
    if (parsed.scheme != "http" or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.path.rstrip("/") != "/v1"):
        raise ValueError("use an HTTP numeric loopback URL ending in /v1")
    host = loopback(parsed.hostname or "")
    port = parsed.port
    if port is None or not 1 <= port <= 65535:
        raise ValueError("endpoint requires an explicit valid port")
    authority = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    return urlunsplit(("http", authority, "/v1", "", ""))


def trusted_parent(path):
    path = Path(path).absolute()
    if ".." in path.parts or any(parent.is_symlink() for parent in path.parents):
        raise ValueError("path must not contain symlinked parents or traversal")
    info = path.parent.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o022:
        raise ValueError("parent must be a trusted directory without group or public write access")
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        raise ValueError("parent directory must belong to the current user")
    return path


def read_key(path):
    path = trusted_parent(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if path.is_symlink():
        raise ValueError("API key file must not be a symlink")
    with os.fdopen(os.open(path, flags), "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise ValueError("API key file must be regular and private (0600 or 0400)")
        if hasattr(os, "getuid") and info.st_uid != os.getuid():
            raise ValueError("API key file must belong to the current user")
        raw = handle.read(16385)
    if len(raw) > 16384:
        raise ValueError("API key file is too large")
    token = raw[:-1] if raw.endswith(b"\n") else raw
    if len(token) < 16 or token.startswith(b"#") or any(c <= 32 or c >= 127 for c in token):
        raise ValueError("API key file must contain one ASCII token of at least 16 characters")
    return token.decode("ascii")


def server_command(args):
    mode = getattr(args, "mode", "chat")
    alias = model_alias(mode)
    host = loopback(args.host)
    if not 1 <= args.port <= 65535 or not 128 <= args.ctx_size <= 131072:
        raise ValueError("invalid port or context size")
    if not 1 <= args.threads <= 256 or not 0 <= args.gpu_layers <= 999:
        raise ValueError("invalid thread or GPU layer count")
    binary = Path(args.server).resolve(strict=True)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError("server must be an existing executable")
    model = Path(args.model).resolve(strict=True)
    if not model.is_file():
        raise ValueError("model must be an existing regular GGUF file")
    with model.open("rb") as handle:
        if handle.read(4) != b"GGUF":
            raise ValueError("model does not have a GGUF header")
        expected = args.model_sha256
        if expected:
            if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
                raise ValueError("expected model SHA-256 must be 64 lowercase hexadecimal characters")
            handle.seek(0)
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError("model SHA-256 mismatch")
    read_key(args.api_key_file)
    command = [str(binary), "--model", str(model), "--host", host, "--port", str(args.port),
               "--api-key-file", str(Path(args.api_key_file).absolute()), "--alias", alias,
               "--offline", "--no-webui", "--no-ui-mcp-proxy", "--no-agent", "--jinja",
               "--cors-origins", "localhost", "--parallel", "1",
               "--ctx-size", str(args.ctx_size), "--threads", str(args.threads),
               "--gpu-layers", str(args.gpu_layers)]
    if mode == "embeddings":
        pooling = getattr(args, "pooling", "mean")
        if pooling not in ("mean", "cls", "last") or args.chat_template:
            raise ValueError("embedding mode requires supported pooling and no chat template")
        command.extend(["--embedding", "--pooling", pooling,
                        "--batch-size", str(args.ctx_size), "--ubatch-size", str(args.ctx_size)])
    if args.chat_template:
        if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.chat_template):
            raise ValueError("chat template must be a built-in template name")
        command.extend(["--chat-template", args.chat_template])
    return command


def server_environment():
    # Do not let inherited model/router settings add remote or secondary models.
    return {name: value for name, value in os.environ.items()
            if not name.startswith(("LLAMA_", "HF_", "HUGGING_FACE_", "AIP_"))}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("model endpoint redirects are prohibited")


def request_json(url, key, payload=None, timeout=120):
    headers = {"Accept": "application/json"}
    if key is not None:
        headers["Authorization"] = "Bearer " + key
    raw = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        raw = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=raw, headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(request, timeout=timeout) as response:
        if response.status != 200:
            raise ValueError("unexpected HTTP response status")
        raw = response.read(MAX_RESPONSE + 1)
    if len(raw) > MAX_RESPONSE:
        raise ValueError("model response exceeds size limit")
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("error") is not None:
        raise ValueError("invalid JSON response")
    return data


def synthetic_payload(mode):
    alias = model_alias(mode)
    if mode == "embeddings":
        return {
            "model": alias,
            "input": [
                "search_document: Synthetic local validation document.",
                "search_query: Synthetic local validation query.",
            ],
            "encoding_format": "float",
        }
    return {"model": alias, "messages": [{"role": "user", "content": "Return exactly OK."}],
            "stream": False, "temperature": 0, "max_tokens": 64}


def unauthorized_rejected(url, key, timeout, *, mode="chat"):
    payload = synthetic_payload(mode)
    if mode == "chat":
        payload["max_tokens"] = 1
    try:
        request_json(url, key, payload, timeout=timeout)
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        if code == 401:
            return True
        raise ValueError("unauthorized request did not return HTTP 401") from None
    raise ValueError("model API accepted an unauthorized request")


def embedding_dimensions(response, expected=None):
    records = response.get("data")
    if (not isinstance(records, list) or len(records) != 2
            or any(not isinstance(record, dict) or type(record.get("index")) is not int for record in records)
            or sorted(record["index"] for record in records) != [0, 1]):
        raise ValueError("expected two uniquely indexed embedding vectors")
    dimensions = None
    for record in records:
        vector = record.get("embedding")
        if not isinstance(vector, list) or not 1 <= len(vector) <= 65536:
            raise ValueError("embedding vector is empty or too large")
        try:
            valid = all(type(value) in (int, float) and math.isfinite(value) for value in vector)
        except OverflowError:
            valid = False
        if not valid or not any(value != 0 for value in vector):
            raise ValueError("embedding vector must contain finite numbers and be nonzero")
        if dimensions is not None and len(vector) != dimensions:
            raise ValueError("embedding vectors have different dimensions")
        dimensions = len(vector)
    if expected is not None and dimensions != expected:
        raise ValueError("embedding dimensions do not match the selected model")
    return dimensions


def smoke(url, key_file, timeout=120, *, mode="chat", dimensions=None):
    alias = model_alias(mode)
    url = base_url(url)
    if not 1 <= timeout <= 300:
        raise ValueError("timeout must be between 1 and 300 seconds")
    if dimensions is not None and (mode != "embeddings" or type(dimensions) is not int or not 1 <= dimensions <= 65536):
        raise ValueError("dimensions must be an embedding dimension count from 1 to 65536")
    key = read_key(key_file)
    health = request_json(url[:-3] + "/health", key, timeout=timeout)
    if health.get("status") != "ok":
        raise ValueError("model server is not healthy")
    models = request_json(url + "/models", key, timeout=timeout).get("data")
    if not isinstance(models, list) or not any(isinstance(m, dict) and m.get("id") == alias for m in models):
        raise ValueError("expected model alias is not available")
    route = url + ("/chat/completions" if mode == "chat" else "/embeddings")
    unauthorized_rejected(route, None, timeout, mode=mode)
    unauthorized_rejected(route, key + "-invalid", timeout, mode=mode)
    completion = request_json(route, key, synthetic_payload(mode), timeout=timeout)
    receipt = {"schema_version": 1, "checked_at": datetime.now(timezone.utc).isoformat(),
               "endpoint": url, "model_alias": alias, "mode": mode, "health": "ok", "model_list": "passed",
               "unauthorized_rejected": True, "wrong_token_rejected": True,
               "synthetic_only": True, "model_quality_verified": False}
    if mode == "embeddings":
        size = embedding_dimensions(completion, dimensions)
        receipt.update(authenticated_embeddings="passed", vectors=2, dimensions=size,
                       finite_vectors=True, nonzero_vectors=True)
        return receipt
    choices = completion.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("expected one completion choice")
    choice = choices[0]
    message = choice.get("message")
    if choice.get("finish_reason") != "stop" or not isinstance(message, dict):
        raise ValueError("completion is incomplete")
    if (message.get("role") != "assistant" or message.get("tool_calls") not in (None, [])
            or message.get("function_call") is not None or message.get("refusal") not in (None, "")):
        raise ValueError("completion is not a plain assistant reply")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("completion has no text")
    receipt.update(authenticated_chat="passed", finish_reason="stop",
                   reply_matches_expected=content.strip() == "OK", response_characters=len(content))
    return receipt


def publish_receipt(path, encoded):
    path = trusted_parent(path)
    fd, temporary = tempfile.mkstemp(prefix=".llama-receipt-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path, follow_symlinks=False)
    finally:
        os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="run llama-server in the foreground")
    serve.add_argument("--mode", choices=("chat", "embeddings"), default="chat")
    serve.add_argument("--pooling", choices=("mean", "cls", "last"), default="mean", help="pooling for embedding mode")
    serve.add_argument("--server", required=True, type=Path)
    serve.add_argument("--model", required=True, type=Path)
    serve.add_argument("--model-sha256", help="verify the complete GGUF against this reviewed SHA-256 before launch")
    serve.add_argument("--api-key-file", required=True, type=Path)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", default=8091, type=int)
    serve.add_argument("--ctx-size", default=2048, type=int)
    serve.add_argument("--threads", default=min(4, os.cpu_count() or 1), type=int)
    serve.add_argument("--gpu-layers", default=0, type=int)
    serve.add_argument("--chat-template")
    check = commands.add_parser("smoke", help="check health, authentication and synthetic inference")
    check.add_argument("--mode", choices=("chat", "embeddings"), default="chat")
    check.add_argument("--dimensions", type=int, help="expected native embedding dimensions; does not resize vectors")
    check.add_argument("--base-url", default="http://127.0.0.1:8091/v1")
    check.add_argument("--api-key-file", required=True, type=Path)
    check.add_argument("--timeout", default=120, type=int)
    check.add_argument("--receipt", type=Path, help="create a new private JSON receipt")
    args = parser.parse_args()
    try:
        if args.command == "serve":
            return subprocess.call(server_command(args), env=server_environment())
        result = smoke(args.base_url, args.api_key_file, args.timeout, mode=args.mode, dimensions=args.dimensions)
        encoded = json.dumps(result, indent=2) + "\n"
        if args.receipt:
            publish_receipt(args.receipt, encoded)
        sys.stdout.write(encoded)
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, urllib.error.URLError) as exc:
        # Do not print URLs, response bodies, filesystem paths or credentials.
        sys.stderr.write(f"Local model operation failed ({type(exc).__name__}).\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
