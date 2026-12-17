# Ideogram Library

One node, **Ideogram 4.6 Dev**: text-to-image and instruction editing with Ideogram 4.6 dev.
Split out of a general-purpose node library because its pins can't live there: the MLX runtime (an mflux fork)
needs numpy 2, and diffusers' `Ideogram46Pipeline` needs transformers >= 5.18 and diffusers main.

## How it runs

Everything heavy is in `pip_dependencies_exec`, so the engine builds a separate `.venv-exec` for this
library and runs the node in its own worker process. None of these pins reach the orchestrator or
any other library. Needs engine >= 0.105 (worker execution); the manifest says 0.116.

The model stays loaded in the worker between runs (`keep_model_loaded`), so a For loop of edits only
pays the load once.

## Models (pick in the node's dropdown, download from there)

| Model | Runtime | Download | Peak RAM |
|---|---|---|---|
| `VisualInference/Ideogram-4.6-dev-MLX-5bit` | MLX (Apple Silicon) | 15.3 GiB | 16.5 GiB |
| `VisualInference/Ideogram-4.6-dev-MLX-6bit` | MLX (Apple Silicon) | 16.5 GiB | 17.8 GiB |
| `VisualInference/Ideogram-4.6-dev-MLX-8bit` | MLX (Apple Silicon) | 24.1 GiB | 24.2 GiB |
| `ideogram-ai/Ideogram-4.6-dev` | diffusers (CUDA / MPS) | 38 GB | not published |

The MLX builds are quantized conversions, not finetunes. The official repo is gated: accept the
licence on Hugging Face first.

## Known issues

- **MLX runtime is a fork.** `felix-ab/mflux@ideogram-4.6`, pinned to one commit, until upstream mflux merges it.
- **Cancel on MLX** only takes effect after the current image finishes; mflux has no step callback.
  diffusers stops at the next step.
- **Snapback** (on by default) restores unchanged pixels from the reference. It can partly undo
  full-frame restyles; turn it off for those.
- **Licence:** Ideogram 4.6 Non-Commercial. Commercial use only under US$1M annual revenue
  (incl. affiliates). Check before using on anything for Foundry.
