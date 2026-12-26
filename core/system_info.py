"""Detección de hardware y servicios locales para diagnóstico y UI."""
from __future__ import annotations

import logging
import platform
import shutil
import subprocess
from pathlib import Path

import httpx
import psutil
from pydantic import BaseModel, Field

from config import BASE_DIR, AppSettings

logger = logging.getLogger(__name__)


class HardwareInfo(BaseModel):
    os_name: str = ""
    kernel: str = ""
    cpu_name: str = ""
    cpu_cores_logical: int = 0
    cpu_cores_physical: int = 0
    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0
    disk_free_gb: float = 0.0
    gpu_name: str | None = None
    gpu_count: int = 0
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    driver_version: str | None = None
    cuda_available: bool = False
    cuda_device_count: int = 0
    ctranslate2_version: str = ""
    ffmpeg_version: str = ""
    ffmpeg_nvenc: bool = False
    ollama_connected: bool = False
    ollama_models: list[str] = Field(default_factory=list)
    ollama_endpoint: str = ""
    errors: list[str] = Field(default_factory=list)

    def recommended_device(self) -> str:
        return "GPU NVIDIA (CUDA)" if self.cuda_available and self.ollama_connected else ("GPU NVIDIA (CUDA)" if self.cuda_available else "CPU")

    def summary_line(self) -> str:
        gpu = self.gpu_name or "sin GPU NVIDIA"
        accel = "CUDA lista" if self.cuda_available else "CUDA no disponible"
        return f"{gpu} · {accel} · {self.cpu_name or 'CPU'}"


def _run_text(cmd: list[str], timeout: int = 8) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        return (proc.stdout or "").strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


def query_ollama_models(url: str, timeout: float = 2.5) -> tuple[bool, list[str], str]:
    try:
        response = httpx.get(url.rstrip("/") + "/api/tags", timeout=timeout, trust_env=False)
        response.raise_for_status()
        names = sorted({str(m.get("name")) for m in response.json().get("models", []) if m.get("name")})
        return True, names, "Conectado"
    except httpx.ConnectError:
        return False, [], "Sin conexión: inicia Ollama con `ollama serve`"
    except httpx.TimeoutException:
        return False, [], "Tiempo de espera agotado"
    except Exception as exc:
        return False, [], f"Error: {exc}"


def detect_hardware(settings: AppSettings) -> HardwareInfo:
    info = HardwareInfo()
    try:
        info.os_name = f"{platform.system()} {platform.release()}"
        if Path("/etc/os-release").exists():
            for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
                if line.startswith("PRETTY_NAME="):
                    info.os_name = line.split("=", 1)[1].strip().strip('"')
                    break
        info.kernel = platform.release()
        cpu_name = platform.processor() or ""
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    cpu_name = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        info.cpu_name = cpu_name or "CPU"
        info.cpu_cores_logical = psutil.cpu_count(logical=True) or 0
        info.cpu_cores_physical = psutil.cpu_count(logical=False) or info.cpu_cores_logical
        memory = psutil.virtual_memory()
        info.ram_total_gb = round(memory.total / 1024**3, 1)
        info.ram_available_gb = round(memory.available / 1024**3, 1)
        try:
            info.disk_free_gb = round(shutil.disk_usage(BASE_DIR).free / 1024**3, 1)
        except OSError:
            pass

        nvidia = shutil.which("nvidia-smi")
        if nvidia:
            output = _run_text(
                [nvidia, "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"]
            )
            if output:
                lines = [line.strip() for line in output.splitlines() if line.strip()]
                info.gpu_count = len(lines)
                first = [part.strip() for part in lines[0].split(",")]
                if len(first) >= 4:
                    info.gpu_name = first[0]
                    try:
                        info.vram_total_mb = int(float(first[1]))
                        info.vram_free_mb = int(float(first[2]))
                    except ValueError:
                        pass
                    info.driver_version = first[3]
            else:
                info.errors.append("nvidia-smi no devolvió información de GPU.")

        try:
            import ctranslate2

            info.ctranslate2_version = getattr(ctranslate2, "__version__", "")
            info.cuda_device_count = int(ctranslate2.get_cuda_device_count())
            try:
                ctranslate2.get_supported_compute_types("cuda")
                info.cuda_available = info.cuda_device_count > 0
            except Exception as exc:
                info.cuda_available = False
                info.errors.append(f"CTranslate2 no puede usar CUDA: {exc}")
        except Exception as exc:
            info.errors.append(f"CTranslate2 no disponible: {exc}")

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            version_text = _run_text([ffmpeg_bin, "-version"])
            info.ffmpeg_version = version_text.splitlines()[0].replace("ffmpeg version ", "").split(" ")[0] if version_text else ""
            try:
                from core.video_renderer import ffmpeg_has_encoder

                info.ffmpeg_nvenc = ffmpeg_has_encoder("h264_nvenc")
            except Exception:
                info.ffmpeg_nvenc = False
        else:
            info.errors.append("FFmpeg no está instalado o no está en el PATH.")

        info.ollama_endpoint = settings.ollama_url
        connected, models, _message = query_ollama_models(settings.ollama_url)
        info.ollama_connected = connected
        info.ollama_models = models
    except Exception as exc:  # pragma: no cover
        logger.exception("Fallo detectando hardware")
        info.errors.append(str(exc))
    return info


def effective_transcription_device(settings: AppSettings, hardware: HardwareInfo) -> tuple[str, str]:
    if not hardware.cuda_available:
        return "cpu", "int8"
    if settings.device == "cpu":
        return "cpu", "int8"
    compute = "int8" if (settings.whisper_compute_type == "int8" and False) else (
        "float16" if settings.whisper_compute_type == "auto" else settings.whisper_compute_type
    )
    return "cuda", compute
