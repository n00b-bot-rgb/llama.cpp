import argparse
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("local_llama", Path(__file__).with_name("local_llama.py"))
assert SPEC is not None and SPEC.loader is not None
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)
TOKEN = "synthetic-test-key-0123456789"


@contextmanager
def server(mode="ok", protocol="chat"):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            self.handle_json()

        def do_POST(self):
            self.handle_json()

        def handle_json(self):
            received.append((self.path, self.headers.get("Authorization")))
            if mode != "open" and self.headers.get("Authorization") != "Bearer " + TOKEN:
                self.send_response(401)
                self.end_headers()
                return
            if mode == "redirect":
                self.send_response(307)
                self.send_header("Location", "https://example.com/never-contact")
                self.end_headers()
                return
            if self.command == "POST":
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if protocol == "embeddings":
                    if (self.path != "/v1/embeddings" or payload["model"] != "hammer-embed"
                            or payload["encoding_format"] != "float" or len(payload["input"]) != 2
                            or not payload["input"][0].startswith("search_document: ")
                            or not payload["input"][1].startswith("search_query: ")):
                        raise AssertionError("unexpected embedding request")
                    vectors: list[list[float]] = [[0.6, 0.8, 0.0], [0.0, 0.8, 0.6]]
                    if mode == "nan":
                        vectors[0][0] = float("nan")
                    elif mode == "bool":
                        vectors[0][0] = True
                    elif mode == "empty":
                        vectors[0] = []
                    elif mode == "zero":
                        vectors[0] = [0.0, 0.0, 0.0]
                    elif mode == "dimensions":
                        vectors[0].append(1.0)
                    data = {"data": [{"index": i, "embedding": vector} for i, vector in enumerate(vectors)]}
                    if mode == "indices":
                        data["data"][1]["index"] = 0
                else:
                    if payload["model"] != "hammer-local" or payload["max_tokens"] not in (1, 64):
                        raise AssertionError("unexpected synthetic request")
                    message = {"role": "assistant", "content": "OK"}
                    if mode == "tools":
                        message["tool_calls"] = [{"id": "not-executed"}]
                    data = {"choices": [{"finish_reason": "length" if mode == "truncated" else "stop", "message": message}]}
            elif self.path == "/health":
                data = {"status": "ok"}
            else:
                alias = "hammer-embed" if protocol == "embeddings" else "hammer-local"
                data = {"data": [{"id": "other" if mode == "wrong-model" else alias}]}
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/v1", received
    finally:
        httpd.shutdown()
        thread.join()
        httpd.server_close()


class LocalLlamaTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name).resolve()
        self.key = self.root / "key.txt"
        self.key.write_text(TOKEN + "\n")
        self.key.chmod(0o600)

    def tearDown(self):
        self.directory.cleanup()

    def test_endpoint_rejects_remote_credentials_queries_and_ambiguous_hosts(self):
        for endpoint in ["http://example.com:8091/v1", "http://localhost:8091/v1", "http://0.0.0.0:8091/v1",
                         "http://127.0.0.1/v1", "http://user@127.0.0.1:8091/v1", "http://127.0.0.1:8091/v1?key=secret",
                         "http://127.0.0.1:8091/v1#fragment", "http://[::]:8091/v1", "https://127.0.0.1:8091/v1"]:
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                helper.base_url(endpoint)
        self.assertEqual(helper.base_url("http://[::1]:8091/v1/"), "http://[::1]:8091/v1")

    def test_key_rejects_public_permissions_and_symlink(self):
        self.key.chmod(0o644)
        with self.assertRaises(ValueError):
            helper.read_key(self.key)
        self.key.chmod(0o600)
        link = self.root / "link"
        link.symlink_to(self.key)
        with self.assertRaises(ValueError):
            helper.read_key(link)
        directory_link = self.root / "directory-link"
        directory_link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            helper.read_key(directory_link / "key.txt")
        self.key.write_text(TOKEN + "\nsecond-key-0123456789\n")
        with self.assertRaises(ValueError):
            helper.read_key(self.key)

    def test_key_preserves_cpp_line_semantics(self):
        for suffix in (b"\r\n", b"\r", b"\v", b"\f", b"\n\n"):
            with self.subTest(suffix=suffix):
                self.key.write_bytes(TOKEN.encode() + suffix)
                with self.assertRaises(ValueError):
                    helper.read_key(self.key)
        for suffix in (b"", b"\n"):
            self.key.write_bytes(TOKEN.encode() + suffix)
            self.assertEqual(helper.read_key(self.key), TOKEN)

    def test_serve_requires_existing_gguf_and_has_no_remote_features(self):
        binary = self.root / "llama-server"
        binary.write_text("#!/bin/sh\nexit 0\n")
        binary.chmod(0o700)
        model = self.root / "model.gguf"
        model.write_bytes(b"GGUFsynthetic-header-only")
        args = argparse.Namespace(server=binary, model=model, api_key_file=self.key, host="127.0.0.1", port=8091,
                                  ctx_size=2048, threads=2, gpu_layers=0, chat_template=None,
                                  model_sha256=hashlib.sha256(model.read_bytes()).hexdigest())
        command = helper.server_command(args)
        self.assertIn("--offline", command)
        self.assertIn("--no-ui-mcp-proxy", command)
        self.assertIn("--no-webui", command)
        self.assertIn("--no-agent", command)
        self.assertNotIn("--batch-size", command)
        self.assertNotIn("--ubatch-size", command)
        self.assertEqual(command[command.index("--cors-origins") + 1], "localhost")
        self.assertNotIn(TOKEN, command)
        args.mode, args.pooling = "embeddings", "mean"
        embedding_command = helper.server_command(args)
        self.assertIn("--embedding", embedding_command)
        self.assertEqual(embedding_command[embedding_command.index("--alias") + 1], "hammer-embed")
        self.assertEqual(embedding_command[embedding_command.index("--pooling") + 1], "mean")
        self.assertEqual(embedding_command[embedding_command.index("--batch-size") + 1], str(args.ctx_size))
        self.assertEqual(embedding_command[embedding_command.index("--ubatch-size") + 1], str(args.ctx_size))
        args.mode = "chat"
        args.host = "0.0.0.0"
        with self.assertRaises(ValueError):
            helper.server_command(args)
        args.host = "127.0.0.1"
        model.write_bytes(b"GGUFchanged-weights")
        with self.assertRaises(ValueError):
            helper.server_command(args)
        model.write_bytes(b"not-a-GGUF")
        with self.assertRaises(ValueError):
            helper.server_command(args)

    def test_inherited_router_and_download_configuration_removed(self):
        with patch.dict(os.environ, {"LLAMA_ARG_MODEL_URL": "https://example.com/model", "LLAMA_ARG_RPC": "remote:1234",
                                     "HF_TOKEN": "never-inherit", "PATH": "/synthetic",
                                     "AIP_MODE": "PREDICTION", "AIP_HTTP_PORT": "9999"}):
            environment = helper.server_environment()
        self.assertNotIn("LLAMA_ARG_MODEL_URL", environment)
        self.assertNotIn("LLAMA_ARG_RPC", environment)
        self.assertNotIn("HF_TOKEN", environment)
        self.assertNotIn("AIP_MODE", environment)
        self.assertNotIn("AIP_HTTP_PORT", environment)
        self.assertEqual(environment["PATH"], "/synthetic")

    def test_authenticated_smoke_bypasses_proxies_and_omits_content(self):
        with server() as (url, requests), patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:1", "NO_PROXY": ""}):
            receipt = helper.smoke(url, self.key)
        self.assertEqual(
            [path for path, token in requests],
            ["/health", "/v1/models", "/v1/chat/completions", "/v1/chat/completions", "/v1/chat/completions"],
        )
        self.assertEqual(
            [token for path, token in requests],
            ["Bearer " + TOKEN, "Bearer " + TOKEN, None, "Bearer " + TOKEN + "-invalid", "Bearer " + TOKEN],
        )
        self.assertTrue(receipt["unauthorized_rejected"])
        self.assertTrue(receipt["wrong_token_rejected"])
        self.assertTrue(receipt["reply_matches_expected"])
        self.assertFalse(receipt["model_quality_verified"])
        self.assertNotIn(TOKEN, json.dumps(receipt))
        self.assertNotIn("Return exactly", json.dumps(receipt))
        self.assertNotIn("content", receipt)

    def test_redirect_rejected_without_following(self):
        with server("redirect") as (url, requests):
            with self.assertRaises(ValueError):
                helper.smoke(url, self.key)
        self.assertEqual(len(requests), 1)

    def test_authenticated_embedding_smoke_has_no_text_or_vectors_in_receipt(self):
        with server(protocol="embeddings") as (url, requests):
            receipt = helper.smoke(url, self.key, mode="embeddings", dimensions=3)
        self.assertEqual(receipt["authenticated_embeddings"], "passed")
        self.assertEqual(receipt["model_alias"], "hammer-embed")
        self.assertEqual(receipt["dimensions"], 3)
        self.assertEqual(receipt["vectors"], 2)
        self.assertTrue(receipt["unauthorized_rejected"] and receipt["wrong_token_rejected"])
        self.assertTrue(receipt["finite_vectors"] and receipt["nonzero_vectors"])
        self.assertEqual([path for path, token in requests][-3:], ["/v1/embeddings"] * 3)
        encoded = json.dumps(receipt)
        self.assertNotIn(TOKEN, encoded)
        self.assertNotIn("search_document", encoded)
        self.assertNotIn("0.8", encoded)
        self.assertNotIn("embedding", receipt)

    def test_embedding_smoke_rejects_invalid_vectors_and_unprotected_endpoint(self):
        for mode in ("nan", "bool", "empty", "zero", "dimensions", "indices", "open"):
            with self.subTest(mode=mode), server(mode, protocol="embeddings") as (url, requests):
                with self.assertRaises(ValueError):
                    helper.smoke(url, self.key, mode="embeddings", dimensions=3)

    def test_embedding_smoke_checks_requested_native_dimensions(self):
        with server(protocol="embeddings") as (url, requests):
            with self.assertRaises(ValueError):
                helper.smoke(url, self.key, mode="embeddings", dimensions=768)
        with self.assertRaises(ValueError):
            helper.smoke("http://127.0.0.1:8091/v1", self.key, mode="chat", dimensions=768)

    def test_incomplete_tools_and_wrong_model_rejected(self):
        for mode in ("truncated", "tools", "wrong-model", "open"):
            with self.subTest(mode=mode), server(mode) as (url, requests):
                with self.assertRaises(ValueError):
                    helper.smoke(url, self.key)

    def test_receipt_publication_is_private_and_preserves_existing_files(self):
        target = self.root / "receipt.json"
        helper.publish_receipt(target, '{"synthetic_only": true}\n')
        self.assertEqual(target.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            helper.publish_receipt(target, "replacement")
        self.assertEqual(target.read_text(), '{"synthetic_only": true}\n')
        self.assertEqual(list(self.root.glob(".llama-receipt-*")), [])

    def test_failed_receipt_flush_leaves_no_final_or_temporary_artifact(self):
        target = self.root / "receipt.json"
        with patch.object(helper.os, "fsync", side_effect=OSError("synthetic disk failure")):
            with self.assertRaises(OSError):
                helper.publish_receipt(target, "synthetic")
        self.assertFalse(target.exists())
        self.assertEqual(list(self.root.glob(".llama-receipt-*")), [])


if __name__ == "__main__":
    unittest.main()
