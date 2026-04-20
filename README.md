# NeuroViz 🧠
### Real-time LLM Neural Activation Visualizer

Watch a language model think — neuron by neuron, layer by layer, token by token.

---

## What it does

NeuroViz intercepts every forward pass of a local open-source LLM and streams
six live visualization panels to a React dashboard:

| Panel | What it shows |
|---|---|
| **Activation heatmap** | Layer × neuron grid — color = firing intensity |
| **Attention arcs** | Token-to-token attention weights as arc width |
| **Logit lens** | What each layer would predict as the next token |
| **Token confidence** | Top-5 next token candidates + live probability bars |
| **Timing profiler** | Per-layer attention + MLP compute time in ms |
| **Neuron cluster space** | 2D projection of layer activation character |

All panels update after every generated token, in real time.

---

## Supported models

| Model ID | HuggingFace ID | Auth needed |
|---|---|---|
| `llama-3.2-1b` | meta-llama/Llama-3.2-1B | Yes |
| `llama-3.1-8b` | meta-llama/Llama-3.1-8B | Yes |
| `deepseek-r1-1.5b` | deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | No |
| `deepseek-r1-7b` | deepseek-ai/DeepSeek-R1-Distill-Qwen-7B | No |
| `mistral-7b` | mistralai/Mistral-7B-v0.3 | No |
| `phi-3-mini` | microsoft/Phi-3-mini-4k-instruct | No |
| `gemma-2-2b` | google/gemma-2-2b | Yes |
| `qwen2.5-1.5b` | Qwen/Qwen2.5-1.5B-Instruct | No |
| `qwen2.5-7b` | Qwen/Qwen2.5-7B-Instruct | No |

**Adding a new model** — edit `backend/core/model_registry.py`, add one entry to `REGISTRY`. That's it.

---

## Requirements

### Backend
- Python 3.10+
- 8 GB RAM minimum (16 GB recommended for 7B models)
- CUDA GPU optional but recommended for speed
- For 4-bit quantization: `bitsandbytes` (CUDA only)

### Frontend
- Node.js 18+
- npm 9+

---

## Quick start

### 1. Clone & start backend
```bash
git clone <your-repo>
cd neuroviz
chmod +x start_backend.sh
./start_backend.sh
```

Backend starts at **http://localhost:8000**
Interactive API docs at **http://localhost:8000/docs**

### 2. Start frontend (new terminal)
```bash
chmod +x start_frontend.sh
./start_frontend.sh
```

Frontend starts at **http://localhost:3000**

### 3. Use it
1. Open http://localhost:3000
2. Select a model from the sidebar
3. Paste your HuggingFace token if required (gated models like Llama)
4. Click **Load model** — first run downloads weights
5. Type a prompt and click **Run**
6. Watch all six panels light up live

---

## Architecture

```
neuroviz/
├── backend/
│   ├── core/
│   │   ├── model_registry.py   # Model ID → HuggingFace ID map
│   │   ├── model_loader.py     # Loads model onto CPU/CUDA/MPS
│   │   ├── capture_engine.py   # PyTorch hook system — THE CORE
│   │   └── serializer.py       # ActivationSnapshot → JSON
│   ├── api/
│   │   └── server.py           # FastAPI + WebSocket server
│   └── main.py                 # Entry point
│
└── frontend/
    └── src/
        ├── types/              # TypeScript interfaces
        ├── store/              # Zustand global state
        ├── hooks/
        │   └── useWebSocket.ts # WebSocket lifecycle
        └── components/
            ├── layout/
            │   ├── Sidebar.tsx         # Model loader + prompt input
            │   └── LayerInspector.tsx  # Selected layer detail strip
            └── panels/
                ├── ActivationHeatmap.tsx
                ├── AttentionArc.tsx
                ├── LogitLens.tsx
                ├── TokenConfidence.tsx
                ├── TimingProfiler.tsx
                └── NeuronClusters.tsx
```

### Data flow
```
User prompt
    ↓
FastAPI WebSocket /ws/generate
    ↓
CaptureEngine.generate()          ← PyTorch hooks fire here
    ├── forward hook (layer)       → hidden state, timing
    ├── forward hook (attention)   → Q/K/V attention weights
    └── forward hook (mlp)         → neuron activation values
    ↓
Serializer → JSON packet
    ↓
WebSocket stream → browser
    ↓
Zustand store → React panels (D3 re-renders)
```

### WebSocket protocol

**Client → Server** (once after connect):
```json
{ "prompt": "...", "max_new_tokens": 100, "temperature": 0.7, "top_p": 0.9 }
```

**Server → Client** (one message per token):
```json
{
  "type": "snapshot",
  "step": 3,
  "token_str": " blue",
  "top_logits": [["blue", 0.42], ["sky", 0.18], ...],
  "logit_lens": [[0, "the", 0.12], [16, "blue", 0.38], ...],
  "layers": [
    {
      "layer_idx": 0,
      "mlp_top_k_indices": [142, 891, 23, ...],
      "mlp_top_k_values": [2.31, 1.87, 1.42, ...],
      "attn_weights_mean": [0.04, 0.22, 0.61, ...],
      "attn_weights_per_head": [[...], [...], ...],
      "attn_time_ms": 1.2,
      "mlp_time_ms": 0.8,
      "total_time_ms": 2.1
    },
    ...
  ]
}
```

---

## How to add a new model

Edit `backend/core/model_registry.py`:

```python
"my-new-model": ModelConfig(
    hf_id="org/my-new-model-7b",
    family="llama",                 # or qwen2, mistral, phi3, gemma2
    description="My new model",
    requires_auth=False,
    dtype="float16",
),
```

Restart the backend. The new model appears in the frontend dropdown immediately.

---

## Extending the visualizer

### Add a new panel
1. Create `frontend/src/components/panels/YourPanel.tsx`
2. Subscribe to `useStore()` — `currentSnapshot`, `selectedLayer`, etc.
3. Render with D3 or plain React
4. Add to the grid in `App.tsx`

### Capture more data
1. Add fields to `LayerSnapshot` in `capture_engine.py`
2. Add corresponding hook logic in `CaptureEngine._make_*_hook()`
3. Serialize in `serializer.py`
4. Add TypeScript field in `types/index.ts`

---

## Environment variables

**Frontend** (`.env`):
```
VITE_API_URL=http://localhost:8000
VITE_WS_URL=ws://localhost:8000/ws/generate
```

**Backend** (shell env):
```
HF_TOKEN=hf_...     # HuggingFace token for gated models
```

---

## Roadmap

- [ ] Step replay scrubber — scrub back through generation history
- [ ] Activation steering — modify neuron values mid-generation
- [ ] Attention head labeling — auto-label heads by function (induction, copy, etc.)
- [ ] Export — save full session as JSON for offline analysis
- [ ] Multi-model comparison — run two models on same prompt side by side
- [ ] UMAP proper — replace PCA-lite with real dimensionality reduction
- [ ] Ollama bridge — proxy Ollama models through the hook system
# neuroviz
