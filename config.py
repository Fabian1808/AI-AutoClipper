"""Configuración central de AI AutoClipper.

Todo el comportamiento configurable del producto vive aquí: rutas, valores por
defecto, perfiles de calidad, presets de selección/edición y plantillas de
subtítulos. Los valores modificables por el usuario se persisten en SQLite.
"""
from __future__ import annotations

import logging
import logging.handlers
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

APP_NAME = "AI AutoClipper"
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
CLIPS_DIR = STORAGE_DIR / "clips"
THUMBNAILS_DIR = STORAGE_DIR / "thumbnails"
TEMP_DIR = STORAGE_DIR / "temp"
CACHE_DIR = STORAGE_DIR / "cache"
PREVIEWS_DIR = STORAGE_DIR / "previews"
MODELS_DIR = STORAGE_DIR / "models"
DB_PATH = STORAGE_DIR / "autoclipper.db"
LOGS_DIR = BASE_DIR / "logs"
LOG_PATH = LOGS_DIR / "app.log"

OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mts", ".mpg", ".mpeg", ".flv", ".wmv"}
WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]
LANGUAGES = {
    "auto": "Detección automática",
    "es": "Español",
    "en": "Inglés",
    "pt": "Portugués",
    "fr": "Francés",
    "it": "Italiano",
    "de": "Alemán",
}
OLLAMA_DEFAULT_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

# Colores disponibles para el título centrado en formato ASS (&HBBGGRR).
TITLE_COLORS: dict[str, tuple[str, str]] = {
    "blanco": ("Blanco", "&H00FFFFFF"),
    "amarillo": ("Amarillo", "&H0066D1FF"),
    "cian": ("Cian", "&H00F7D66E"),
    "menta": ("Verde menta", "&H00C4F77C"),
    "rosa": ("Rosa / neón", "&H00D84FFF"),
}

for _directory in (UPLOADS_DIR, CLIPS_DIR, THUMBNAILS_DIR, TEMP_DIR, CACHE_DIR, PREVIEWS_DIR, MODELS_DIR, LOGS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


class AppSettings(BaseModel):
    """Preferencias persistentes del usuario (tabla settings)."""

    ollama_url: str = OLLAMA_DEFAULT_URL
    ollama_model: str = "qwen2.5-coder:7b-32k"
    ollama_timeout: int = Field(default=600, ge=30, le=3600)
    ollama_temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    ollama_num_ctx: int = Field(default=16384, ge=4096, le=65536)
    metadata_language: Literal["auto", "es", "en", "pt", "fr", "it", "de"] = "es"

    device: Literal["auto", "cuda", "cpu"] = "auto"
    whisper_model: Literal["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"] = "small"
    whisper_compute_type: Literal["auto", "float16", "int8_float16", "int8", "float32"] = "auto"

    export_quality: Literal["rapida", "equilibrada", "alta"] = "equilibrada"
    export_encoder: Literal["auto", "libx264", "h264_nvenc"] = "auto"
    export_dir: str = str(CLIPS_DIR)
    default_preset: Literal["viral", "educativo", "profesional", "podcast", "gaming", "general"] = "general"

    progress_bar: bool = True
    title_fade: bool = True
    title_color: Literal["blanco", "amarillo", "cian", "menta", "rosa"] = "blanco"
    title_position: Literal["auto", "alto", "bajo"] = "auto"
    watermark_path: str = ""
    bg_music_path: str = ""
    bg_music_volume: float = Field(default=0.14, ge=0.0, le=0.6)

    scene_detection: bool = True
    allow_heuristic_fallback: bool = False
    face_sample_fps: float = Field(default=2.0, ge=0.5, le=6.0)
    silence_min_duration: float = Field(default=1.0, ge=0.4, le=3.0)
    max_upload_mb: int = Field(default=4096, ge=50, le=32768)

    @field_validator("export_dir")
    @classmethod
    def _valid_export_dir(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("El directorio de exportación no puede estar vacío")
        return str(Path(value).expanduser().resolve())

    def resolved_export_dir(self) -> Path:
        path = Path(self.export_dir).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path


class ScoreWeights(BaseModel):
    """Pesos de la puntuación compuesta (se normalizan al calcular)."""

    interes: float = 0.16
    claridad: float = 0.14
    coherencia: float = 0.14
    contexto: float = 0.13
    retencion: float = 0.18
    inicio: float = 0.13
    cierre: float = 0.12

    def normalized(self) -> "ScoreWeights":
        total = sum(self.model_dump().values())
        if total <= 0:
            return ScoreWeights()
        return ScoreWeights(**{k: v / total for k, v in self.model_dump().items()})


class Preset(BaseModel):
    """Predefinición funcional: cambia criterios de IA, ranking y edición."""

    key: str
    label: str
    description: str
    prompt_focus: str
    extra_instructions: str
    ideal_min: int
    ideal_max: int
    target_duration: int
    min_score: float
    weights: ScoreWeights
    template: str
    words_per_caption: int = Field(ge=2, le=8)
    framing: Literal["auto", "rostro", "blur", "centro"]
    zoom: bool
    remove_silences: bool
    lead_in: float = 0.12
    tail_out: float = 0.22
    extra_highlights: list[str] = Field(default_factory=list)


PRESETS: dict[str, Preset] = {
    "viral": Preset(
        key="viral",
        label="Viral / Entretenimiento",
        description="Prioriza gancho inicial, tensión, sorpresa y retención. Subtítulos grandes con palabras activas y zoom suave.",
        prompt_focus=(
            "Busca momentos con un gancho inmediato en los primeros segundos, una idea sorprendente, una historia "
            "con tensión, una opinión polémica o un remate claro. El fragmento debe entenderse sin contexto previo."
        ),
        extra_instructions="Evita introducciones lentas, saludos y rellenos. Prefiere inicio directo con afirmación o pregunta potente.",
        ideal_min=22, ideal_max=48, target_duration=32, min_score=6.0,
        weights=ScoreWeights(interes=0.18, claridad=0.10, coherencia=0.10, contexto=0.10, retencion=0.25, inicio=0.17, cierre=0.10),
        template="impacto", words_per_caption=4, framing="auto", zoom=True, remove_silences=True,
        extra_highlights=["increíble", "secreto", "nunca", "nadie", "error", "clave", "gratis", "mejor", "peor", "verdad"],
    ),
    "educativo": Preset(
        key="educativo",
        label="Educativo",
        description="Prefiere explicaciones completas y autónomas, con claridad y contexto. Subtítulos legibles y encuadre que conserva la pantalla.",
        prompt_focus=(
            "Selecciona explicaciones completas y autónomas: un concepto, un paso a paso, una causa y efecto o una "
            "lección práctica que empiece y termine con sentido. Prioriza utilidad real y claridad."
        ),
        extra_instructions="No cortes una explicación a la mitad. Incluye el planteamiento y la conclusión. Valora ejemplos concretos.",
        ideal_min=35, ideal_max=75, target_duration=50, min_score=5.8,
        weights=ScoreWeights(interes=0.12, claridad=0.20, coherencia=0.20, contexto=0.18, retencion=0.10, inicio=0.10, cierre=0.10),
        template="educativo", words_per_caption=5, framing="blur", zoom=False, remove_silences=True,
        extra_highlights=["importante", "ejemplo", "clave", "primero", "segundo", "resultado", "concepto", "paso"],
    ),
    "profesional": Preset(
        key="profesional",
        label="Profesional",
        description="Ideas concisas, consejos aplicables y conclusiones claras. Estética sobria y sin zoom.",
        prompt_focus=(
            "Busca consejos aplicables, conclusiones, aprendizajes de negocio o carrera, riesgos y oportunidades. "
            "Cada clip debe contener una idea completa con valor profesional y un cierre claro."
        ),
        extra_instructions="Evita anécdotas largas sin conclusión. Prefiere lenguaje concreto, cifras y recomendaciones accionables.",
        ideal_min=25, ideal_max=55, target_duration=40, min_score=6.0,
        weights=ScoreWeights(interes=0.14, claridad=0.18, coherencia=0.18, contexto=0.15, retencion=0.12, inicio=0.12, cierre=0.11),
        template="ejecutivo", words_per_caption=6, framing="auto", zoom=False, remove_silences=True,
        extra_highlights=["clave", "resultado", "recomiendo", "estrategia", "riesgo", "oportunidad", "nunca", "siempre"],
    ),
    "podcast": Preset(
        key="podcast",
        label="Podcast / Entrevista",
        description="Conversación con contexto, respuestas completas e historias. Encuadre centrado en rostros y subtítulos modernos.",
        prompt_focus=(
            "Selecciona respuestas completas, historias personales, opiniones fundamentadas, preguntas con su respuesta "
            "y reflexiones. Mantén el contexto de quién habla y de qué se está respondiendo."
        ),
        extra_instructions="Si la respuesta depende de la pregunta, incluye la pregunta al inicio. Evita cortar al entrevistado a mitad de idea.",
        ideal_min=28, ideal_max=65, target_duration=45, min_score=5.8,
        weights=ScoreWeights(interes=0.16, claridad=0.14, coherencia=0.16, contexto=0.18, retencion=0.14, inicio=0.10, cierre=0.12),
        template="moderno", words_per_caption=5, framing="rostro", zoom=False, remove_silences=True,
        extra_highlights=["historia", "verdad", "aprendí", "consejo", "error", "clave", "recuerdo", "importante"],
    ),
    "gaming": Preset(
        key="gaming",
        label="Gaming / Streams",
        description="Momentos de acción, reacciones, humor o explicaciones del juego. Conserva toda la pantalla sobre fondo desenfocado y corta pausas.",
        prompt_focus=(
            "Busca jugadas destacadas, reacciones genuinas, momentos de humor, explicaciones útiles del juego o "
            "anécdotas del stream que tengan un inicio y un remate claros, incluso para quien no conoce el juego."
        ),
        extra_instructions="Prioriza acción o remate rápido. No selecciones charla trivial sin gancho. Conserva el HUD visible.",
        ideal_min=18, ideal_max=45, target_duration=28, min_score=5.8,
        weights=ScoreWeights(interes=0.20, claridad=0.09, coherencia=0.11, contexto=0.10, retencion=0.24, inicio=0.15, cierre=0.11),
        template="impacto", words_per_caption=3, framing="blur", zoom=False, remove_silences=True,
        extra_highlights=["increíble", "no puede ser", "gg", "clutch", "jugar", "truco", "secreto", "gané", "perdí", "jaja"],
    ),
    "general": Preset(
        key="general",
        label="General",
        description="Equilibrio entre interés, claridad y contexto para cualquier temática. Encuadre automático según rostros.",
        prompt_focus=(
            "Selecciona los fragmentos más interesantes y autónomos del video: historias, consejos, explicaciones, "
            "opiniones, preguntas y respuestas, momentos sorprendentes o reflexiones. Deben entenderse por sí solos."
        ),
        extra_instructions="Variedad temática: evita clips repetidos. Cada clip debe tener inicio, desarrollo y cierre.",
        ideal_min=28, ideal_max=62, target_duration=42, min_score=5.5,
        weights=ScoreWeights(),
        template="moderno", words_per_caption=5, framing="auto", zoom=False, remove_silences=True,
        extra_highlights=["clave", "importante", "secreto", "increíble", "nunca", "siempre", "error", "consejo"],
    ),
}

DEFAULT_WEIGHTS = ScoreWeights()


class QualityProfile(BaseModel):
    label: str
    x264_preset: str
    x264_crf: int
    nvenc_preset: str
    nvenc_cq: int
    audio_bitrate: str
    preview_x264_preset: str = "ultrafast"
    preview_crf: int = 29
    preview_nvenc_preset: str = "p1"
    preview_nvenc_cq: int = 32


QUALITY_PROFILES: dict[str, QualityProfile] = {
    "rapida": QualityProfile(label="Rápida (menor peso, muy veloz)", x264_preset="veryfast", x264_crf=25, nvenc_preset="p2", nvenc_cq=27, audio_bitrate="128k"),
    "equilibrada": QualityProfile(label="Equilibrada (recomendada)", x264_preset="medium", x264_crf=22, nvenc_preset="p4", nvenc_cq=23, audio_bitrate="160k"),
    "alta": QualityProfile(label="Alta (mejor calidad, más lenta)", x264_preset="slow", x264_crf=19, nvenc_preset="p6", nvenc_cq=20, audio_bitrate="192k"),
}


class SubtitleTemplate(BaseModel):
    """Estilo visual de subtítulos. Colores en formato ASS (&HBBGGRR)."""

    key: str
    label: str
    description: str
    font_name: str = "DejaVu Sans"
    font_size: int
    primary: str = "&H00FFFFFF"
    secondary: str = "&H00FFFFFF"
    accent: str = "&H0066D1FF"  # #FFD166 en BGR
    outline_colour: str = "&H00000000"
    back_colour: str = "&H80000000"
    outline: float = 6
    shadow: float = 2
    border_style: int = 1
    uppercase: bool = False
    margin_v: int = 450
    margin_h: int = 70
    max_words: int = 4
    max_chars: int = 22
    letter_spacing: float = 0.0
    extra_highlight: bool = True


SUBTITLE_TEMPLATES: dict[str, SubtitleTemplate] = {
    "moderno": SubtitleTemplate(
        key="moderno", label="Moderno (caja oscura)", description="Texto blanco en caja oscura semitransparente, palabra activa y keywords en amarillo.",
        font_size=64, accent="&H0066D1FF", outline_colour="&HA0000000", outline=16, shadow=0, border_style=3,
        margin_v=450, max_words=4, max_chars=21,
    ),
    "impacto": SubtitleTemplate(
        key="impacto", label="Impacto (mayúsculas)", description="Mayúsculas grandes con borde negro y resaltado amarillo. Ideal para vertical viral.",
        font_size=76, accent="&H0000E5FF", outline_colour="&H00000000", outline=8, shadow=3, border_style=1,
        uppercase=True, margin_v=470, max_words=3, max_chars=17, letter_spacing=1.5,
    ),
    "minimal": SubtitleTemplate(
        key="minimal", label="Minimal", description="Tipografía limpia con borde fino y acento cian. Discreto y legible.",
        font_size=56, accent="&H00F7D66E", outline_colour="&H00000000", outline=4, shadow=1, border_style=1,
        margin_v=410, max_words=6, max_chars=27,
    ),
    "educativo": SubtitleTemplate(
        key="educativo", label="Educativo", description="Texto claro con acento verde menta, líneas más largas para explicaciones.",
        font_size=58, accent="&H00C4F77C", outline_colour="&H00000000", outline=5, shadow=1, border_style=1,
        margin_v=430, max_words=5, max_chars=26,
    ),
    "neon": SubtitleTemplate(
        key="neon", label="Neón", description="Trazo grueso oscuro con acento magenta para contenido de entretenimiento.",
        font_size=70, accent="&H00D84FFF", outline_colour="&H00201020", outline=8, shadow=2, border_style=1,
        margin_v=460, max_words=4, max_chars=19, letter_spacing=0.8,
    ),
    "ejecutivo": SubtitleTemplate(
        key="ejecutivo", label="Ejecutivo", description="Caja sobria azul oscuro con acento celeste. Apto para contenido profesional.",
        font_size=60, accent="&H00FCD37D", outline_colour="&HB0121824", outline=15, shadow=0, border_style=3,
        margin_v=440, max_words=6, max_chars=24,
    ),
}

# Stops adicionales para resaltar palabras relevantes si la IA no devuelve keywords.
STOPWORDS_ES = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con", "contra", "cual", "cuando", "de", "del",
    "desde", "donde", "durante", "e", "el", "ella", "ellas", "ellos", "en", "entre", "era", "erais", "eran", "eras",
    "eres", "es", "esa", "esas", "ese", "eso", "esos", "esta", "estaba", "estaban", "estado", "estamos", "estan",
    "estar", "estas", "este", "esto", "estos", "fue", "fueron", "fui", "ha", "haber", "habia", "han", "has", "hasta",
    "hay", "la", "las", "le", "les", "lo", "los", "mas", "me", "mi", "mis", "mucho", "muy", "nada", "ni", "no",
    "nos", "nosotros", "o", "os", "otra", "otro", "para", "pero", "poco", "por", "porque", "que", "quien", "se",
    "sea", "ser", "si", "sin", "sobre", "sois", "somos", "son", "soy", "su", "sus", "tambien", "te", "tiene",
    "tienen", "todo", "todos", "tu", "tus", "un", "una", "uno", "unos", "y", "ya", "yo", "the", "and", "that",
    "this", "with", "for", "you", "are", "was", "have", "but", "not", "they", "from", "what", "your", "como",
}


def get_preset(key: str | None) -> Preset:
    return PRESETS.get(key or "general", PRESETS["general"])


def deep_merge_settings(raw: dict | None) -> AppSettings:
    """Valida ajustes persistidos; si algo es inválido, cae a los valores por defecto."""
    defaults = AppSettings()
    if not raw:
        return defaults
    data = defaults.model_dump()
    for key, value in raw.items():
        if key in data:
            data[key] = value
    try:
        return AppSettings(**data)
    except Exception:  # pragma: no cover - config corrupta en disco
        logging.getLogger(__name__).warning("Ajustes inválidos en BD; usando valores por defecto", exc_info=True)
        return defaults


_LOGGING_READY = False


def setup_logging(level: int = logging.INFO) -> None:
    global _LOGGING_READY
    if _LOGGING_READY:
        return
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.handlers.RotatingFileHandler(LOG_PATH, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    root.handlers.clear()
    root.addHandler(file_handler)
    root.addHandler(stream_handler)
    for noisy in ("httpx", "httpcore", "faster_whisper", "gradio", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _LOGGING_READY = True
