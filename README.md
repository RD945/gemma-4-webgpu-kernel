# Gemma 4 WebGPU Kernels

Run **Gemma 4 E2B (QAT Mobile)** fully in the browser with WebGPU — no server, no API calls. Weights download once from Hugging Face, cache in IndexedDB, and every token is produced on your GPU.

This repo is a fork of the [webml-community Space](https://huggingface.co/spaces/webml-community/gemma-4-webgpu-kernels) with a **runtime fix for NVIDIA/Windows gibberish output** (see [NVIDIA-WINDOWS-GIBBERISH-FIX.md](NVIDIA-WINDOWS-GIBBERISH-FIX.md)).

| | |
|---|---|
| Model | [`google/gemma-4-E2B-it-qat-mobile-transformers`](https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers) |
| Effective size | ~2.3B params (QAT mobile) |
| Context | up to 128K (engine / memory dependent) |
| Runtime | WebGPU compute (WGSL kernels) |
| Privacy | On-device — prompts never leave the machine |

Upstream kernels are AI-assisted and evolutionarily optimized, tuned heavily for Apple M4 Max. This fork keeps that engine and makes Windows/NVIDIA usable.

---

## Quick start

**Requirements**

- Chrome or Edge with WebGPU enabled (recent builds)
- A GPU that exposes WebGPU (discrete NVIDIA/AMD or Apple Silicon; integrated may work but slower)
- Localhost or HTTPS (browsers require a secure context for WebGPU)

**Run locally**

```bash
# from the repo root
python -m http.server 8080
```

Open [http://localhost:8080](http://localhost:8080) → **Load model** → chat.

First load downloads the QAT weights (cached afterward). Hard-refresh after pulling updates so the subgroup guard is picked up.

---

## How it works

```text
Browser page (index.html)
        │
        ├─ landing.js          Three.js hero (WebGL); pauses when chat is active
        │
        └─ load model
               │
               ├─ gemma4-sg-guard.js     self-test + patch bare subgroupAdd (or disable subgroups)
               │
               └─ gemma-4-e2b.js         Gemma4Mobile runtime
                      │
                      ├─ request WebGPU device
                      ├─ fetch tokenizer + chat template from HF Hub
                      ├─ fetch / cache safetensors weights (IndexedDB)
                      ├─ compile device-selected WGSL kernels
                      └─ generate() streams tokens on-GPU
```

### 1. UI shell (`index.html`)

Vanilla HTML/CSS/JS — no bundler. The chat page:

1. Checks `navigator.gpu`
2. Runs the NVIDIA subgroup guard
3. Calls `Gemma4Mobile.load(...)` with progress callbacks
4. Warms pipelines, then streams `model.generate(messages, { maxNewTokens: 4096 })`
5. Optionally shows the **actually compiled** WGSL via “View Kernels”

Conversation history is only `user` / `assistant` turns. There is **no app-level system prompt**; formatting comes from the model’s Hugging Face chat template loaded with the tokenizer.

### 2. Inference engine (`gemma-4-e2b.js`)

A self-contained ES module (~557 KB) that wraps:

- **Tokenizer + Jinja chat template** from the model repo
- **Weight I/O** — Hub download with IndexedDB cache
- **WebGPU op package** — manifests, variant selection (`when` / `priority` / required features), and fused WGSL templates for Gemma 4 decode/prefill

Notable op families include QAT matmul, fused decode norms/projections, PLE (per-layer embedding) paths, RMSNorm, RoPE, and flash-style attention. The runtime picks variants based on device features such as `shader-f16`, `subgroups`, and (where available) Chromium subgroup-matrix.

Public surface used by the UI:

```js
import { Gemma4Mobile } from "./gemma-4-e2b.js";

const model = await Gemma4Mobile.load(null, { onProgress });
await model.warmup();

for await (const { text } of model.generate(messages, { maxNewTokens: 4096, signal })) {
  // stream assistant text
}
```

`null` model id → default  
`google/gemma-4-E2B-it-qat-mobile-transformers`.

### 3. NVIDIA / Windows guard (`gemma4-sg-guard.js`)

On some Windows + NVIDIA (D3D12) stacks, a bare WGSL `subgroupAdd` after lane-divergent stores returns **wrong sums** inside QatMatMul. The model still runs fast and reports no errors, but tokens become gibberish / repetition loops (`Aula?`, looping sentences, etc.).

Before load, this fork:

1. Forces an on-device self-test (`force: true`), and never takes the Apple-style “exact 32/32 → do nothing” shortcut on Windows
2. If a portable butterfly reduce passes → wraps `createShaderModule` and rewrites bare reduces to `subgroupShuffleXor` butterflies (`patched-sg`)
3. If that still fails → disables `subgroups` for the engine (`nosubgroups-fallback`, slightly slower but correct)

Details, console expectations, and upstream links:  
**[NVIDIA-WINDOWS-GIBBERISH-FIX.md](NVIDIA-WINDOWS-GIBBERISH-FIX.md)**

### 4. Landing visual (`landing.js`)

Decorative Three.js raymarch / CRT hero. It **pauses when the chat section is on screen** so WebGL does not fight WebGPU for the GPU during inference. Cosmetic WebGL warnings (e.g. missing `EXT_color_buffer_float`) do not affect generation.

---

## Project layout

```text
.
├── index.html                      Chat UI + load / generate orchestration
├── gemma-4-e2b.js                  WebGPU inference engine + embedded WGSL
├── gemma4-sg-guard.js              NVIDIA/Windows subgroup correctness guard
├── landing.js                      Three.js landing scene
├── NVIDIA-WINDOWS-GIBBERISH-FIX.md Deep dive on the Windows gibberish bug
└── README.md                       This file
```

No `package.json`, build step, or tests — open the static files with any local server.

---

## Browser console checklist

After **Load model**, you should see something like:

```text
[gemma4-sg-guard] patched-sg { …adapter… } { bare: "FAIL(…)", butterfly: "PASS" }
```

or `nosubgroups-fallback`. On Windows you should **not** see `exact32-stock {}` (that path left the broken kernels unpatched).

---

## Credits

- **Xenova / [webml-community](https://huggingface.co/webml-community)** — original Space and Gemma 4 WebGPU engine
- **Ar5en1c** — root-cause analysis and [`gemma4-sg-guard.js`](https://github.com/Ar5en1c/gemma4-webgpu-nvidia-subgroup-fix)
- **Google** — Gemma 4 E2B QAT Mobile weights
- This fork — forced guard + Windows early-exit bypass so NVIDIA/D3D12 stays coherent

Upstream Space: https://huggingface.co/spaces/webml-community/gemma-4-webgpu-kernels  
This repo: https://github.com/RD945/gemma-4-webgpu-kernels
