# Zero-Cost 256K Coding Agent: OpenCode + Qwen4-35B-A3B on Dual T4 GPUs

A zero-cost, cloud-bridged agentic coding pipeline that connects **OpenCode** on a local Windows workstation to a self-hosted **`llama.cpp` (`llama-server`)** backend running **Unsloth's `Qwen4-35B-A3B-GGUF` (`UD-Q3_K_XL`)** across dual NVIDIA T4 GPUs (30 GB VRAM) via an **ngrok** tunnel.

---

## Why I Built This

Frontier coding agents rely on recurring commercial API subscriptions, while running large open-weight Mixture-of-Experts (MoE) models locally or on free cloud instances typically hits three bottlenecks:
1. **Single-GPU VRAM limits** (~15–16 GB per GPU cannot hold a 35B model plus a long context cache).
2. **Disk quotas** (`/kaggle/working` caps out quickly on multi-shard GGUF weights).
3. **Short context windows** that truncate multi-file codebases and long tool-call chains.

This pipeline solves all three constraints at **\$0 API cost**, sustaining **35–55 tokens/sec** with a full **262,144-token (256K)** context window.

---

## Architecture

```text
+-----------------------------------+          +---------------------------------------------+
|        Local Windows PC           |          |         Kaggle Dual-T4 Runtime              |
|                                   |          |                                             |
|  OpenCode CLI / Desktop           |          |  llama.cpp (llama-server :11434)            |
|  (@ai-sdk/openai-compatible)      |          |  ├── Model: Qwen4-35B-A3B (UD-Q3_K_XL)      |
|  ├── Context: 262,144 tokens      |  HTTPS   |  ├── GPU 0 & 1: Active MoE + Attention      |
|  ├── Max Output: 65,536 tokens    | <======> |  ├── System RAM: Engram N-Gram Table        |
|  └── Header: ngrok-skip-browser   |  ngrok   |  └── KV Cache: q8_0 + Flash Attention       |
+-----------------------------------+          +---------------------------------------------+
```

### Key Memory & Latency Optimizations

* **Ephemeral `/tmp` Model Staging:** Downloads GGUF shards into `/tmp/qwen4` instead of `/kaggle/working` to bypass persistent disk quota limits.
* **Hybrid RAM + Dual-GPU Split (`-ot per_layer_token_embd=CPU`):** Pins the ~11.5 GB Engram n-gram lookup table to system RAM while layer-splitting (`--split-mode layer`) all active MoE experts and Gated DeltaNet/QSA attention layers across both T4 GPUs.
* **256K Context with Quantized KV Cache:** Combines `--ctx-size 262144`, `--flash-attn on`, and `q8_0` key/value cache quantization so long agentic sessions fit comfortably inside 30 GB of combined VRAM.
* **Built-In Speculative Decoding (`--spec-type draft-mtp`):** Uses Multi-Token Prediction (`--spec-draft-n-max 2`) to accelerate token generation during large file writes.

---

## Performance & Capabilities

| Metric | Result |
| :--- | :--- |
| **Model** | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q3_K_XL`) |
| **Hardware** | 2× NVIDIA T4 (30 GB total VRAM) + Kaggle System RAM |
| **Generation Speed** | ~35–55 tokens/sec |
| **Context Window** | 262,144 tokens (256K) |
| **Operating Cost** | \$0 (Kaggle free GPU quota + ngrok free tier) |

**Verified Autonomous Workflows:**
* Scaffolding and `pytest`-verifying full-stack **FastAPI + SQLite** applications end-to-end.
* Generating single-file interactive **Three.js WebGL** scenes with post-processing bloom, procedural textures, and HUD controls.

---

## Repository Structure

```text
kaggle-qwen4-opencode/
├── README.md                      # Architecture, optimizations, and setup guide
├── notebook/
│   └── qwen4_llama_server.ipynb   # Kaggle launcher for llama-server + ngrok tunnel
├── config/
│   └── opencode.example.json      # OpenCode provider config template
└── .gitignore                     # Excludes local secrets and active config URLs
```

---

## Quick Start

### 1. Launch the Inference Server on Kaggle
1. Import `notebook/qwen4_llama_server.ipynb` into a Kaggle Notebook with **Accelerator: GPU T4 x2** and **Internet: On**.
2. Add your ngrok token as a Kaggle Secret named `NGROK_AUTHTOKEN` (or paste it into the notebook cell).
3. Run the notebook and copy the printed `https://<id>.ngrok-free.dev` URL once `llama-server is ready with 256K context!` appears.

### 2. Configure OpenCode Locally
1. Copy `config/opencode.example.json` to your OpenCode config path (`~/.config/opencode/opencode.json` or `C:\Users\<USER>\.config\opencode\opencode.json`).
2. Replace `YOUR-NGROK-URL` in `baseURL` with the active ngrok subdomain from Step 1 (keep the trailing `/v1`).
3. Start OpenCode and select **`Kaggle Llama.cpp / Qwen 4 35B-A3B`**.

> **Tip for Large Single-File Writes:** Keep `"reasoning_effort": "low"` (or `Low` effort in the UI) alongside `"output": 65536` when generating large single-file codebases so reasoning tokens do not exhaust the output budget before the file write finishes.
