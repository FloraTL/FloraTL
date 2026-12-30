from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import shutil
import subprocess
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import psutil

from app.core.languages import LANGUAGES
from app.core.warm_models import free_gpu_mib
from app.core.errors import OCRUnavailableError, ServiceError
from app.models.schemas import OCRModelInfo
from app.ocr import speech_reader
from app.ocr.model_registry import MODELS


logger = logging.getLogger(__name__)
# OCR keeps about 0.5 GB of weights beside a 4.8 GB translation model and needs
# over 3 GB more while it runs. Smaller cards use the models one after another.
WARM_GPU_BYTES = int(7.5 * 1024**3)
# Reading without the GPU uses the same models in ONNX Runtime, which takes a
# quarter of Paddle's time on a CPU. Only the detector of missed dialogue is a
# lighter one, on a larger page.
CPU_READING_VERSION = "cpu-onnx-1"
CPU_SUPPLEMENTARY_DETECTOR = "PP-OCRv6_small_det"
CPU_DETECTOR_PIXELS = 2_280_000


@dataclass
class LoadedModel:
    engine: object
    last_used: float
    references: int = 0
    supplementary: object | None = None


class OCRModelManager:
    """Lazy, duplicate-safe OCR model loader with reference-aware LRU eviction."""

    def __init__(
        self,
        max_loaded: int = 2,
        idle_seconds: int = 900,
        model_root: Path | None = None,
        detection_model_name: str = "PP-OCRv5_mobile_det",
        recognition_model_name: str | None = None,
        recognition_batch_size: int = 8,
        cpu_threads: int | None = None,
        use_textline_orientation: bool = False,
        device: str | None = None,
        supplementary_detection_model_name: str | None = "PP-OCRv5_server_det",
    ):
        self.max_loaded = max_loaded
        self.idle_seconds = idle_seconds
        self.model_root = model_root or Path.home() / ".paddlex"
        self.detection_model_name = detection_model_name
        self.recognition_model_name = recognition_model_name
        self.recognition_batch_size = recognition_batch_size
        self.cpu_threads = cpu_threads or min(4, os.cpu_count() or 1)
        self.use_textline_orientation = use_textline_orientation
        self.device = device
        self._wants_cpu = device == "cpu"
        self.supplementary_detection_model_name = supplementary_detection_model_name
        self._loaded: OrderedDict[str, LoadedModel] = OrderedDict()
        self._locks = {model_id: asyncio.Lock() for model_id in MODELS}
        self._opening: dict[str, asyncio.Task[object | None]] = {}
        self._errors: dict[str, str] = {}
        self.auto_update_enabled = False
        self.mode = "auto"
        self._gpu_total_bytes: int | None = None

    def recognition_model_for(self, model_id: str) -> str:
        if self.recognition_model_name:
            return self.recognition_model_name
        # V6 medium recovers substantially more small Japanese manga text on
        # an 8 GB card, while the existing V5 mobile model remains the
        # lightweight default for the other language packs.
        return "PP-OCRv6_medium_rec" if model_id == "japanese" else "PP-OCRv5_mobile_rec"

    @property
    def uses_gpu(self) -> bool:
        return self.device != "cpu"

    def _has_onnx(self, name: str) -> bool:
        return (self.model_root / "official_models" / f"{name}_onnx" / "inference.onnx").is_file()

    def reads_with_onnx(self, model_id: str) -> bool:
        """Whether the CPU was chosen and the fast models for it are installed; Paddle reads the rest."""
        return self._wants_cpu and self._has_onnx(self.detection_model_name) and self._has_onnx(self.recognition_model_for(model_id))

    @staticmethod
    def _onnx_options() -> dict[str, object]:
        cores = psutil.cpu_count(logical=False) or 2
        # Without the arena reading takes 1.6 instead of 2.7 GB of memory, in the same time.
        return {"engine": "onnxruntime", "engine_config": {"intra_op_num_threads": min(8, max(2, cores)), "enable_cpu_mem_arena": False}}

    @property
    def _version_state_path(self) -> Path:
        return self.model_root / "wit-model-versions.json"

    def configure_auto_updates(self, enabled: bool) -> None:
        self.auto_update_enabled = enabled

    def _read_versions(self) -> dict[str, str]:
        try:
            value = json.loads(self._version_state_path.read_text(encoding="utf-8"))
            return {str(key): str(version) for key, version in value.items()} if isinstance(value, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_versions(self, versions: dict[str, str]) -> None:
        self.model_root.mkdir(parents=True, exist_ok=True)
        temporary = self._version_state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self._version_state_path)

    def _model_directories(self, model_id: str) -> list[Path]:
        tokens = {
            "english": ("en_pp-ocr",),
            "korean": ("korean_pp-ocr",),
            "japanese": ("japan_pp-ocr", "japanese_pp-ocr"),
            "chinese": (),
            "chinese-traditional": ("chinese_cht_pp-ocr",),
            "latin": ("latin_pp-ocr",),
            "cyrillic": ("cyrillic_pp-ocr",),
            "arabic": ("arabic_pp-ocr",),
            "thai": ("th_pp-ocr", "thai_pp-ocr"),
            "devanagari": ("devanagari_pp-ocr",),
        }[model_id]
        if self.reads_with_onnx(model_id):
            return [self.model_root / "official_models" / f"{self.recognition_model_for(model_id)}_onnx"]
        candidates = [p for p in (self.model_root / "official_models").glob("*") if p.is_dir()]
        if model_id == "japanese":
            selected = self.recognition_model_for(model_id).lower()
            return [p for p in candidates if p.name.lower() == selected]
        if model_id == "chinese":
            return [p for p in candidates if p.name.lower() in {"pp-ocrv5_mobile_rec", "pp-ocrv5_server_rec"}]
        return [p for p in candidates if any(token in p.name.lower() for token in tokens)]

    def _prepare_model_version(self, model_id: str) -> None:
        """Refresh stale model files on next use while preserving unversioned installs as a baseline."""
        if self.reads_with_onnx(model_id):
            return  # Only the app replaces these files.
        versions = self._read_versions()
        expected = MODELS[model_id].version
        installed = self._model_directories(model_id)
        previous = versions.get(model_id)
        if self.auto_update_enabled and previous and previous != expected:
            root = self.model_root.resolve()
            for directory in installed:
                target = directory.resolve()
                if target.parent.parent != root:
                    raise ServiceError("unsafe_model_path", "The folder of the model is not safe", 500)
                shutil.rmtree(target)
            versions[model_id] = expected
        elif previous is None:
            versions[model_id] = expected
        if versions.get(model_id) != previous:
            self._write_versions(versions)

    def configure_mode(self, mode: str, custom_limit: int | None = None) -> None:
        self.mode = mode
        limits = {"low": 1, "balanced": 2, "fast": 4, "auto": 2}
        self.max_loaded = custom_limit if mode == "custom" and custom_limit else limits.get(mode, 2)

    async def _create_engine(self, model_id: str):
        definition = MODELS[model_id]
        recognition_model_name = self.recognition_model_for(model_id)
        ocr_version = "PP-OCRv6" if recognition_model_name.lower().startswith("pp-ocrv6") else "PP-OCRv5"
        self.model_root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(self.model_root))
        try:
            # Takes seconds the first time, in which the translation model can start.
            await asyncio.to_thread(self._import_paddle)
        except ImportError as exc:
            raise OCRUnavailableError("not_installed", "PaddleOCR is not installed. Run setup-windows.ps1 -WithOCR", 503) from exc
        try:
            from paddleocr import PaddleOCR

            import paddle

            if self.device is None:
                self.device = (
                    "gpu:0"
                    if paddle.device.is_compiled_with_cuda()
                    and paddle.device.cuda.device_count() > 0
                    else "cpu"
                )
            if self.device.startswith("gpu"):
                # Both take a while, but hardly longer together.
                self._opening[model_id] = asyncio.create_task(self._create_supplementary(model_id))
            runtime = self._onnx_options() if self.reads_with_onnx(model_id) else {
                "enable_mkldnn": False, "cpu_threads": self.cpu_threads}
            return await asyncio.to_thread(
                PaddleOCR,
                lang=definition.paddle_lang,
                ocr_version=ocr_version,
                text_detection_model_name=self.detection_model_name,
                text_recognition_model_name=recognition_model_name,
                text_det_limit_type="max",
                text_det_limit_side_len=2048,
                text_recognition_batch_size=self.recognition_batch_size,
                textline_orientation_batch_size=self.recognition_batch_size,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=self.use_textline_orientation,
                device=self.device,
                **runtime,
            )
        except Exception as exc:
            self._errors[model_id] = str(exc)
            message = str(exc).lower()
            code = "out_of_memory" if "memory" in message or "alloc" in message else "unavailable"
            raise OCRUnavailableError(code, "api.readerFailed", 503, model=definition.display_name) from exc

    @staticmethod
    def _import_paddle() -> None:
        import paddle  # noqa: F401
        import paddleocr  # noqa: F401

    async def load(self, model_id: str) -> object:
        if model_id not in MODELS:
            raise ServiceError("model_not_found", "No such model", 404)
        async with self._locks[model_id]:
            if model_id not in self._loaded:
                await self._evict_if_needed()
                await asyncio.to_thread(self._prepare_model_version, model_id)
                try:
                    engine = await self._create_engine(model_id)
                finally:
                    opening = self._opening.pop(model_id, None)
                    supplementary = await opening if opening else None
                self._loaded[model_id] = LoadedModel(engine=engine, last_used=time.time(), supplementary=supplementary)
                self._errors.pop(model_id, None)
            record = self._loaded[model_id]
            record.last_used = time.time()
            self._loaded.move_to_end(model_id)
            return record.engine

    async def supplementary_detector(self, model_id: str) -> object | None:
        """Precise second detector for missed Japanese dialogue.

        It is far slower on a CPU, which uses a lighter one, and is optional,
        so use it only when its files are already installed. It lives and is
        released together with the page OCR engine.
        """
        record = self._loaded.get(model_id)
        if record is None:
            return None
        async with self._locks[model_id]:
            if record.supplementary is None:
                record.supplementary = await self._create_supplementary(model_id)
        return record.supplementary

    async def _create_supplementary(self, model_id: str) -> object | None:
        name = self.supplementary_detection_model_name
        if model_id != "japanese" or not name:
            return None
        runtime: dict[str, object] = {}
        if self.reads_with_onnx(model_id):
            name, runtime = CPU_SUPPLEMENTARY_DETECTOR, self._onnx_options()
            if not self._has_onnx(name):
                return None
        elif not (
            (self.device or "").startswith("gpu")
            and (self.model_root / "official_models" / name / "inference.pdiparams").is_file()
        ):
            return None
        try:
            from paddleocr import TextDetection

            return await asyncio.to_thread(
                TextDetection, model_name=name, device=self.device,
                limit_side_len=2048, limit_type="max", thresh=0.3, box_thresh=0.6, unclip_ratio=1.5, **runtime,
            )
        except Exception:
            logger.exception("Could not load the supplementary text detector")
            return None

    def has_speech_reader(self, model_id: str) -> bool:
        return model_id == "japanese" and speech_reader.installed()

    async def speech_reader(self, model_id: str) -> object:
        """Reader of whole balloons. It runs on the CPU, apart from the page OCR engine."""
        return await asyncio.to_thread(speech_reader.shared_reader)

    @asynccontextmanager
    async def acquire(self, model_id: str):
        engine = await self.load(model_id)
        record = self._loaded[model_id]
        record.references += 1
        try:
            yield engine
        finally:
            record.references = max(0, record.references - 1)
            record.last_used = time.time()
            if not record.references and (self.device or "").startswith("gpu"):
                # Paddle would keep about 1.7 GB of scratch memory between pages,
                # whichever way they are translated. The weights stay for the next one.
                await self.release_gpu_cache()

    async def _evict_if_needed(self) -> None:
        await self.unload_idle()
        while len(self._loaded) >= self.max_loaded:
            victim = next((key for key, value in self._loaded.items() if value.references == 0), None)
            if victim is None:
                raise OCRUnavailableError("out_of_memory", "api.readersBusy", 409)
            await self.unload(victim)

    async def unload_idle(self) -> None:
        now = time.time()
        for model_id, record in list(self._loaded.items()):
            if record.references == 0 and now - record.last_used > self.idle_seconds:
                await self.unload(model_id)

    async def unload(self, model_id: str) -> None:
        record = self._loaded.get(model_id)
        if not record:
            return
        if record.references:
            raise ServiceError("model_in_use", "The model is in use", 409)
        started = time.perf_counter()
        del self._loaded[model_id]
        record.supplementary = None
        del record.engine
        destroyed_ms = (time.perf_counter() - started) * 1000
        stage_started = time.perf_counter()
        gc.collect()
        collected_ms = (time.perf_counter() - stage_started) * 1000
        cuda_cleanup_ms = 0.0
        if self.device and self.device.startswith("gpu"):
            stage_started = time.perf_counter()
            try:
                import paddle

                paddle.device.synchronize()
                paddle.device.cuda.empty_cache()
            except Exception:
                pass
            cuda_cleanup_ms = (time.perf_counter() - stage_started) * 1000
        logger.info(
            "OCR model unload metrics: %s",
            {
                "model": model_id,
                "destroy_ms": round(destroyed_ms, 1),
                "gc_ms": round(collected_ms, 1),
                "cuda_cleanup_ms": round(cuda_cleanup_ms, 1),
                "total_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._loaded

    def can_stay_warm(self) -> bool:
        """Whether idle OCR weights fit on the GPU beside the translation model, or need no GPU at all."""
        if self.mode == "low":
            return False
        if self._wants_cpu:
            return True
        if self.device == "cpu":
            return False
        if self._gpu_total_bytes is None:
            # Asked before the first OCR too, when Paddle is not imported yet.
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self._gpu_total_bytes = int(float(result.stdout.splitlines()[0])) * 1024**2
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                self._gpu_total_bytes = 0
        return self._gpu_total_bytes >= WARM_GPU_BYTES

    async def available_gpu_mib(self) -> int | None:
        """Free GPU memory after returning what finished OCR steps left over."""
        if not self.uses_gpu:
            return None
        await self.release_gpu_cache()
        return await free_gpu_mib()

    async def release_gpu_cache(self) -> None:
        """Return scratch memory to other programs while keeping model weights."""
        if not self.uses_gpu:
            return
        def release() -> None:
            import paddle

            paddle.device.synchronize()
            paddle.device.cuda.empty_cache()
        try:
            await asyncio.to_thread(release)
        except Exception:
            logger.exception("Could not release the OCR GPU cache")

    async def close(self) -> None:
        for model_id in list(self._loaded):
            if self._loaded[model_id].references == 0:
                await self.unload(model_id)

    async def unload_all(self) -> int:
        unloaded = 0
        for model_id in list(self._loaded):
            if self._loaded[model_id].references == 0:
                await self.unload(model_id)
                unloaded += 1
        return unloaded

    def _disk_usage(self, model_id: str) -> int | None:
        if not self.model_root.exists():
            return None
        model_dirs = self._model_directories(model_id)
        matching = [file for directory in model_dirs for file in directory.rglob("*") if file.is_file()]
        return sum(p.stat().st_size for p in matching) or None

    def list_models(self) -> list[OCRModelInfo]:
        result = []
        for model_id, definition in MODELS.items():
            disk = self._disk_usage(model_id)
            record = self._loaded.get(model_id)
            result.append(OCRModelInfo(
                id=model_id, display_name=definition.display_name, languages=[code for code, language in LANGUAGES.items() if language.reader == model_id], group=definition.group,
                version=definition.version, supported=True, installed=bool(disk) or record is not None, loaded=record is not None,
                disk_usage=disk, last_used_at=record.last_used if record else None, error=self._errors.get(model_id),
            ))
        return result
