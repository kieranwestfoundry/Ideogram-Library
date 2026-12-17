"""Model loading, caching and size rules for the Ideogram 4.6 dev node.

The node runs in this library's own worker process (the manifest declares pip_dependencies_exec),
with mflux / diffusers / numpy 2 from .venv-exec on sys.path. Every heavy import here is lazy so the
node module still imports in the orchestrator, which only has the edit-time packages.
"""

from __future__ import annotations

import asyncio
import functools
import gc
import logging
import os
import platform
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

logger = logging.getLogger("ideogram46")

BASE_REPO = "ideogram-ai/Ideogram-4.6-dev"
# repo -> (runtime, peak memory in GiB or None). MLX peaks are VisualInference's own 1024x1024 figures
# (M5 Max, low_memory=True). They're quantized conversions, not retrained weights.
MODELS: dict[str, tuple[str, float | None]] = {
    BASE_REPO: ("diffusers", None),
    "VisualInference/Ideogram-4.6-dev-MLX-6bit": ("mlx", 17.8),
    "VisualInference/Ideogram-4.6-dev-MLX-5bit": ("mlx", 16.5),
    "VisualInference/Ideogram-4.6-dev-MLX-8bit": ("mlx", 24.2),
}

MIN_SIDE, MAX_SIDE = 256, 8192
MAX_PIXELS = 4096 * 4096
MAX_ASPECT = 6
GRID = 16


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def physical_ram_gib() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


def snap(value: int) -> int:
    return max(GRID, round(value / GRID) * GRID)


def size_error(label: str, width: int, height: int) -> str | None:
    if (
        min(width, height) < MIN_SIDE
        or max(width, height) > MAX_SIDE
        or max(width, height) > MAX_ASPECT * min(width, height)
    ):
        return (
            f"{label} is {width}x{height}. Ideogram 4.6 needs each side between {MIN_SIDE} and {MAX_SIDE} px "
            f"and an aspect ratio of at most {MAX_ASPECT}:1."
        )
    return None


# ---- One worker thread for all model work ----
# MLX streams are thread-local: a model loaded on one thread and used from another fails with
# "There is no Stream(gpu, 0) in current thread". Loads and generations all go through this thread.
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ideogram46")


async def run_on_model_thread(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_EXECUTOR, functools.partial(fn, *args, **kwargs))


# ---- Model cache: one model resident at a time ----
# Kept loaded between runs so a For loop doesn't reload ~16 GB per iteration.
_CACHE: dict[tuple, Any] = {}
_LOCK = threading.Lock()


def _diffusers_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load(runtime: str, model_path: str, low_memory: bool, log: Callable[[str], None]) -> Any:
    if runtime == "mlx":
        from mflux.models.ideogram4_6 import Ideogram46

        log(f"Loading MLX model from {model_path} (low_memory={low_memory})...\n")
        return Ideogram46(model_path, low_memory=low_memory)

    import torch
    from diffusers import Ideogram46Pipeline

    device = _diffusers_device()
    log(f"Loading Ideogram46Pipeline (bf16, {device}) from {model_path}...\n")
    pipe = Ideogram46Pipeline.from_pretrained(model_path, dtype=torch.bfloat16, local_files_only=True)
    if device == "cuda" and low_memory:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe


def get_model(runtime: str, model_path: str, low_memory: bool, log: Callable[[str], None]) -> Any:
    """Return the cached model for this key, loading it (and dropping any other) if needed. Model thread only."""
    key = (runtime, model_path, low_memory)
    with _LOCK:
        if key in _CACHE:
            log("Using the already-loaded model.\n")
            return _CACHE[key]
        _clear_locked()
        model = _load(runtime, model_path, low_memory, log)
        _CACHE[key] = model
        return model


def release_all() -> None:
    with _LOCK:
        _clear_locked()


def _clear_locked() -> None:
    if not _CACHE:
        return
    _CACHE.clear()
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def generate(
    model: Any,
    runtime: str,
    *,
    prompt: str,
    references: list,
    width: int | None,
    height: int | None,
    steps: int,
    seed: int,
    snapback: bool,
    should_cancel: Callable[[], bool],
) -> Any:
    """One generation on the model thread. width/height None = match the first reference."""
    size = {} if width is None else {"width": width, "height": height}
    if runtime == "mlx":
        try:
            return model.generate_image(
                prompt,
                seed=seed,
                reference_images=references or None,
                num_steps=steps,
                snapback=snapback,
                **size,
            )
        finally:
            # mflux caches each prompt's text features (hundreds of MB each); a loop with a new prompt
            # per iteration would otherwise grow without bound.
            getattr(model, "prompt_cache", {}).clear()

    import torch

    def _on_step(pipe: Any, _step: int, _t: Any, kwargs: dict) -> dict:
        if should_cancel():
            pipe._interrupt = True  # noqa: SLF001
        return kwargs

    extra = {"reference_images": [references]} if references else {}
    return model(
        prompt,
        num_inference_steps=steps,
        generator=torch.Generator("cpu").manual_seed(seed),
        snapback=snapback,
        callback_on_step_end=_on_step,
        **extra,
        **size,
    ).images[0]
