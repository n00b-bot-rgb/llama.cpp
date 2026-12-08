# Hammer local llama.cpp integration

This optional companion starts a foreground llama.cpp chat or embedding server from an explicit, existing GGUF and checks its HTTP interface with synthetic text. Python 3.11+ and the built `llama-server` binary are sufficient. It does not install models, configure background services, run tools from model output, or connect ChatGPT apps to a local runtime.

## Build and install

From this repository root, choose a private installation prefix outside the checkout. The Linux CPU profile uses static internal libraries and disables subprocess routing, RPC and the web UI:

```bash
cmake -S . -B build-hammer -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=ON -DGGML_RPC=OFF \
  -DLLAMA_SUBPROCESS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_TESTS_INSTALL=OFF -DLLAMA_OPENSSL=ON
cmake --build build-hammer --parallel 4
cmake --install build-hammer --prefix /ABSOLUTE/PRIVATE/llama-install
```

Use the installation prefix selected for your host in the commands below. Native CPU optimization targets the build host; use `-DGGML_NATIVE=OFF` in a separate build directory when a portable binary is needed. The unified application retains its default build setting. A native Apple Silicon build can use a separate `build-metal` directory and `-DGGML_METAL=ON`, then launch with `--gpu-layers 99`. Metal and physical Mac acceptance need testing on that Mac; Linux CPU results do not establish them.

## Explicit foreground server

Use an existing compatible GGUF whose provenance and license you have reviewed. Create the key in a trusted private directory outside the repository. This example creates a new file without overwriting an existing key:

```bash
python3 - <<'PY'
import os, secrets
path = '/ABSOLUTE/PRIVATE/llama-api.key'
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, 'w') as handle:
    handle.write(secrets.token_urlsafe(32) + '\n')
PY

python3 integrations/hammer/local_llama.py serve \
  --server /ABSOLUTE/PRIVATE/llama-install/bin/llama-server \
  --model /ABSOLUTE/PRIVATE/models/selected-model.gguf \
  --model-sha256 SHA256_FROM_VERIFIED_MANIFEST \
  --api-key-file /ABSOLUTE/PRIVATE/llama-api.key \
  --host 127.0.0.1 --port 8091 --ctx-size 2048 --threads 4
```

The helper requires a private key file owned by the current user, in a trusted parent directory without symlinked parents. Use one ASCII token, optionally followed by one LF newline; CRLF, other controls, comment lines and multiple keys are refused so the helper and C++ server use identical bytes. The optional `--model-sha256` checks the complete model against a reviewed 64-character lowercase SHA-256 before launch. The path and digest must come from the selected model's verification record.

Chat is the default mode, with model alias `hammer-local`. The helper binds numeric loopback, uses `--offline`, `--jinja` and same-origin CORS, and disables the UI, agent tools and MCP proxy. It removes inherited `LLAMA_*`, Hugging Face and `AIP_*` overrides. The server stays in the foreground; Ctrl-C stops it. It uses the GGUF's chat template by default. An explicitly reviewed built-in template can be selected with `--chat-template chatml` when a model lacks one; this does not make a base model instruction-tuned.

These controls do not sandbox an arbitrary server executable or certify disk encryption. Real case evidence stays outside repository worktrees, on the approved encrypted local volume. The server can log operational details; keep its terminal and any captured logs private and avoid verbose prompt logging.

## Synthetic smoke check

In a second terminal, run:

```bash
python3 integrations/hammer/local_llama.py smoke \
  --base-url http://127.0.0.1:8091/v1 \
  --api-key-file /ABSOLUTE/PRIVATE/llama-api.key \
  --receipt /ABSOLUTE/PRIVATE/new-llama-smoke.json
python3 -m unittest discover -s integrations/hammer -p 'test_*.py' -v
```

The check requests `/health`, `/v1/models` and `/v1/chat/completions`, ignores proxy settings and refuses redirects. Health is a public server endpoint. The check verifies HTTP 401 for chat requests with no token and with a wrong token, then requires an authenticated response from the selected alias with a normal stop and a nonempty assistant reply. The receipt contains endpoint, timestamp and check outcomes; it contains no key, prompt or returned text. A new receipt is flushed to a temporary file and published atomically without replacing an existing file. `reply_matches_expected` reports whether the tiny instruction was followed. A successful protocol check does not establish model quality, evidence accuracy, embeddings, function calling or vision support. Tests use a synthetic loopback server and do not establish real model availability.

## Separate embedding server

Choose a reviewed, dedicated embedding model and the pooling method from its documentation. Start it in a second terminal on a different loopback port:

```bash
python3 integrations/hammer/local_llama.py serve --mode embeddings \
  --server /ABSOLUTE/PRIVATE/llama-install/bin/llama-server \
  --model /ABSOLUTE/PRIVATE/models/selected-embedding-model.gguf \
  --model-sha256 SHA256_FROM_VERIFIED_MANIFEST \
  --api-key-file /ABSOLUTE/PRIVATE/llama-api.key \
  --host 127.0.0.1 --port 8092 --pooling mean --ctx-size 2048 --threads 4

python3 integrations/hammer/local_llama.py smoke --mode embeddings \
  --base-url http://127.0.0.1:8092/v1 \
  --api-key-file /ABSOLUTE/PRIVATE/llama-api.key \
  --dimensions 768 --receipt /ABSOLUTE/PRIVATE/new-embedding-smoke.json
```

Embedding mode uses alias `hammer-embed`, adds `--embedding`, and supports `mean`, `cls` or `last` pooling. It sets both `--batch-size` and `--ubatch-size` to the selected context size (2048 in the example). Noncausal embedding models require each complete input to fit the microbatch; retaining a smaller default microbatch can reject inputs that fit the context window. Choose a context size supported by the selected model and available memory. Chat mode retains the server's batching defaults.

The example dimension count of 768 applies only to a model documented to produce 768-dimensional vectors; select the actual native dimension count. `--dimensions` validates the result and never asks the server to resize vectors.

The embedding smoke check exercises `/v1/embeddings` with two synthetic texts, including `search_document:` and `search_query:` prefixes. It checks both HTTP 401 rejection cases, unique response indices and finite, nonempty, nonzero vectors of matching dimensions. Its receipt contains counts and dimensions, with no texts or vector values. Real retrieval clients must use the selected model's required query/document prefixes and preserve those settings with their index. Embedding shape checks do not establish retrieval relevance or source accuracy. Chat and embedding servers have independent model files, endpoints and acceptance results.

## Generic client configuration

Use `http://127.0.0.1:8091/v1` and model `hammer-local` for chat. The separate embedding example uses `http://127.0.0.1:8092/v1` and model `hammer-embed`. Send the local token in `Authorization: Bearer ...`, loaded from the private file or an explicitly scoped environment variable. Do not reuse a cloud provider key or put the token in a URL, command argument, source file, browser bundle or receipt. Clients must bypass proxies, refuse redirects, bound input/output, and reject unfinished responses. Reuse an existing reviewed client where possible. A client without token support needs that capability before it can use this authenticated profile.

Start with synthetic text. Select real inputs explicitly and keep review outputs separate from source evidence. Record the model's digest and runtime version in the private acceptance record. A suggested answer or generated code is an item for human review, and is not an instruction to execute tools.

## Compatibility boundaries

| Integration | Practical boundary |
| --- | --- |
| Python and Node applications | Use a configurable HTTP client against `/v1/chat/completions`; use the `hammer-local` alias and a local token. SDK compatibility is specific to tested endpoints. |
| Retrieval applications | Verify token support, embedding dimensions, model aliases and both chat/embedding endpoints. A dedicated embedding model and routing strategy may be needed; chat success does not establish retrieval compatibility. |
| Docker and Airflow | A container's loopback is its own network namespace. This host-only profile does not automatically serve containers. Use a separate reviewed private network arrangement and authentication; do not publish the server on all host interfaces. |
| Hammer portal and local research workflows | Use an explicit application adapter with selected context, current authorization and separate review outputs. Installing llama.cpp does not configure a portal or data pipeline. |
| Maltego, OCR, Dropbox and Drive evidence | Only explicitly selected, provenance-preserving local text enters the research assistant. Model output remains advice; it must not create automatic identity matches, location assertions or graph links. |
| Vercel and hosted apps/plugins | A hosted service cannot reach the workstation's loopback address. Installing this runtime does not redirect their models or authenticate their services. |
| Skills and MCP tools | Skills are workflows, not native llama.cpp plugins. Tool calling needs a separately implemented, reviewed executor and a capable model. This profile has no tool executor or MCP proxy. |

See the repository's [server interface](../../tools/server/README.md) and [build guide](../../docs/build.md) for the underlying contracts. No collector, production deployment or customer portal is enabled by these commands.
