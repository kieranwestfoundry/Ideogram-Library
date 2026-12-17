"""Ideogram 4.6 dev: text-to-image and instruction editing, via diffusers or MLX.

The model dropdown picks the runtime: ideogram-ai/Ideogram-4.6-dev runs on diffusers (CUDA/MPS),
the VisualInference/*-MLX-* quantized conversions run on MLX (Apple Silicon, mflux fork).

Runs in this library's worker process, so its numpy 2 / transformers / diffusers-main pins never
meet other libraries' pins. The model stays loaded between runs (keep_model_loaded).

LICENCE: Ideogram 4.6 Non-Commercial. Commercial use only under US$1M annual revenue (incl. affiliates).
"""

from __future__ import annotations

import logging
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any

from griptape.artifacts import ImageArtifact, ImageUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterList, ParameterMode
from griptape_nodes.exe_types.node_types import SuccessFailureNode
from griptape_nodes.exe_types.param_components.huggingface.huggingface_repo_parameter import HuggingFaceRepoParameter
from griptape_nodes.exe_types.param_components.log_parameter import LogParameter
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_components.seed_parameter import SeedParameter
from griptape_nodes.files.file import File
from griptape_nodes.traits.slider import Slider

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import ideogram46_common as common  # noqa: E402

logger = logging.getLogger("ideogram46")


class Ideogram46Dev(SuccessFailureNode):
    """Generate or edit an image with Ideogram 4.6 dev (diffusers or MLX)."""

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)

        self._seed = SeedParameter(self)  # before any parameter is set: after_value_set uses it
        self._model = HuggingFaceRepoParameter(self, repo_ids=list(common.MODELS), parameter_name="model")
        self._model.add_input_parameters()

        self.add_parameter(
            Parameter(
                name="prompt",
                input_types=["str"],
                type="str",
                default_value="",
                tooltip=(
                    "Editing: one change at a time, say what to keep, refer to 'image 1', 'image 2'. "
                    "Text-to-image: plain text works, Ideogram's structured JSON caption works best."
                ),
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                ui_options={"multiline": True},
            )
        )
        self.add_parameter(
            ParameterList(
                name="reference_images",
                input_types=["ImageArtifact", "ImageUrlArtifact", "list[ImageArtifact]", "list[ImageUrlArtifact]"],
                type="ImageUrlArtifact",
                default_value=[],
                tooltip="Optional. Connect one or more images to edit; leave empty for text-to-image.",
                allowed_modes={ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="match_reference_size",
                type="bool",
                default_value=True,
                tooltip="Editing only: output at the first reference's size and ignore width / height.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        for side in ("width", "height"):
            self.add_parameter(
                Parameter(
                    name=side,
                    type="int",
                    default_value=1024,
                    tooltip=f"Output {side}, snapped to a multiple of {common.GRID}. 256-8192, max 4096x4096 total.",
                    allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                )
            )
        self.add_parameter(
            Parameter(
                name="steps",
                type="int",
                default_value=12,
                tooltip="The model is built for 12 steps, no guidance.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                traits={Slider(min_val=1, max_val=30)},
            )
        )
        self._seed.add_input_parameters()
        self.add_parameter(
            Parameter(
                name="snapback",
                type="bool",
                default_value=True,
                tooltip=(
                    "Editing only: restore pixels the edit didn't change from the reference. "
                    "Turn off for subtle full-frame changes (grades, restyles), which it can partly revert."
                ),
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="low_memory",
                type="bool",
                default_value=True,
                tooltip="MLX: free the text encoder before sampling. CUDA: model CPU offload. No effect on MPS.",
                allowed_modes={ParameterMode.PROPERTY},
            )
        )
        self.add_parameter(
            Parameter(
                name="keep_model_loaded",
                type="bool",
                default_value=True,
                tooltip="Keep the model in memory between runs (no reload per loop iteration). Off frees it after each run.",
                allowed_modes={ParameterMode.PROPERTY},
            )
        )

        self.add_parameter(
            Parameter(
                name="output_image",
                output_type="ImageUrlArtifact",
                tooltip="Generated image.",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )
        self._logs = LogParameter(self)
        self._logs.add_output_parameters()
        self._create_status_parameters(
            result_details_tooltip="Details about the generation.",
            result_details_placeholder="Run details appear here after execution.",
        )
        self._output_file = ProjectFileParameter(node=self, name="output_file", default_filename="ideogram46.png")
        self._output_file.add_parameter()

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        self._seed.after_value_set(parameter, value)
        return super().after_value_set(parameter, value)

    def _selected_repo(self) -> tuple[str, str | None]:
        # "owner/repo" or "owner/repo (<hash>)" when several revisions are cached.
        repo, revision = HuggingFaceRepoParameter._key_to_repo_revision(str(self.get_parameter_value("model") or ""))  # noqa: SLF001
        return repo, revision or None

    def validate_before_node_run(self) -> list[Exception] | None:
        errors: list[Exception] = list(self._model.validate_before_node_run() or [])
        if not (self.get_parameter_value("prompt") or "").strip():
            errors.append(ValueError(f"{self.name}: prompt is empty."))
        entry = common.MODELS.get(self._selected_repo()[0])
        if entry and entry[0] == "mlx" and not common.is_apple_silicon():
            errors.append(RuntimeError(f"{self.name}: the MLX models need an Apple Silicon Mac."))
        return errors or None

    async def aprocess(self) -> None:
        self._clear_execution_status()
        self._logs.clear_logs()
        log = self._logs.append_to_logs
        keep = bool(self.get_parameter_value("keep_model_loaded"))
        try:
            self._seed.preprocess()
            job = self._build_job()
            log(f"{job['repo']} [{job['runtime']}] {job['mode']}, {job['size']}, {job['steps']} steps, seed {job['seed']}\n")

            def _run() -> Any:
                model = common.get_model(job["runtime"], job["model_path"], job["low_memory"], log)
                start = time.time()
                image = common.generate(
                    model,
                    job["runtime"],
                    prompt=job["prompt"],
                    references=job["references"],
                    width=job["width"],
                    height=job["height"],
                    steps=job["steps"],
                    seed=job["seed"],
                    snapback=job["snapback"],
                    should_cancel=self._cancel_requested,
                )
                log(f"Sampled {image.size[0]}x{image.size[1]} in {time.time() - start:.0f}s.\n")
                return image

            try:
                image = await common.run_on_model_thread(_run)
            finally:
                if not keep:
                    await common.run_on_model_thread(common.release_all)
            if self._cancel_requested():
                raise RuntimeError("Cancelled.")

            buffer = BytesIO()
            image.save(buffer, format="PNG")
            saved = self._output_file.build_file().write_bytes(buffer.getvalue())
            artifact = ImageUrlArtifact(value=saved.location)
            self.parameter_output_values["output_image"] = artifact
            self.publish_update_to_parameter("output_image", artifact)
            self._set_status_results(
                was_successful=True,
                result_details=f"SUCCESS: {job['mode']} with {job['repo']}, seed {job['seed']}, {job['steps']} steps.",
            )
        except Exception as e:
            logger.exception("%s: Ideogram 4.6 generation failed", self.name)
            self._set_status_results(was_successful=False, result_details=f"FAILURE: {type(e).__name__}: {e}")
            self._handle_failure_exception(e)

    def _cancel_requested(self) -> bool:
        return bool(getattr(self, "is_cancellation_requested", False))

    def _build_job(self) -> dict:
        from huggingface_hub import snapshot_download

        repo, revision = self._selected_repo()
        if repo not in common.MODELS:
            raise ValueError(f"Unknown model '{repo}'. Pick one from the dropdown and download it.")
        runtime, peak_gib = common.MODELS[repo]
        try:
            model_path = snapshot_download(repo, revision=revision, local_files_only=True)
        except Exception as e:
            raise FileNotFoundError(f"'{repo}' isn't in the Hugging Face cache. Download it from the model dropdown.") from e

        ram = common.physical_ram_gib()
        if peak_gib and ram and ram < peak_gib:
            self._logs.append_to_logs(
                f"WARNING: {repo} peaks at about {peak_gib} GiB; this machine has {ram:.0f} GiB. Expect heavy swapping.\n"
            )

        references = [self._to_pil(a) for a in self._flatten(self.get_parameter_value("reference_images"))]
        for i, image in enumerate(references, start=1):
            error = common.size_error(f"Reference image {i}", *image.size)
            if error:
                raise ValueError(error)

        width = height = None
        if not (references and self.get_parameter_value("match_reference_size")):
            width = common.snap(int(self.get_parameter_value("width")))
            height = common.snap(int(self.get_parameter_value("height")))
            error = common.size_error("Output", width, height)
            if not error and width * height > common.MAX_PIXELS:
                error = f"Output is {width}x{height}; Ideogram 4.6 tops out at 4096x4096 total pixels."
            if error:
                raise ValueError(error)

        n = len(references)
        return {
            "runtime": runtime,
            "repo": repo,
            "model_path": model_path,
            "mode": f"edit ({n} reference{'s' if n != 1 else ''})" if n else "text-to-image",
            "size": f"{width}x{height}" if width else f"{references[0].size[0]}x{references[0].size[1]} (from reference)",
            "prompt": self.get_parameter_value("prompt").strip(),
            "references": references,
            "width": width,
            "height": height,
            "steps": int(self.get_parameter_value("steps")),
            "seed": self._seed.get_seed(),
            "snapback": bool(self.get_parameter_value("snapback")),
            "low_memory": bool(self.get_parameter_value("low_memory")),
        }

    @classmethod
    def _flatten(cls, value: Any) -> list[Any]:
        if value is None or value == "":
            return []
        if isinstance(value, (list, tuple)):
            return [item for v in value for item in cls._flatten(v)]
        return [value]

    @staticmethod
    def _to_pil(artifact: Any) -> Any:
        from PIL import Image, ImageOps

        if isinstance(artifact, dict):
            value = artifact.get("value")
        elif isinstance(artifact, ImageArtifact):
            value = artifact.to_bytes()
        else:
            value = getattr(artifact, "value", artifact)
        if isinstance(value, str):
            value = File(value).read_bytes()
        if not isinstance(value, (bytes, bytearray)):
            raise ValueError(f"Unsupported reference image: {type(artifact).__name__}")
        return ImageOps.exif_transpose(Image.open(BytesIO(bytes(value)))).convert("RGB")
