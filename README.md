# AI AutoClipper

Generador **100 % local** de clips verticales (`1080×1920`, 9:16) con IA a partir de videos largos: **Faster-Whisper** + **Ollama** + **FFmpeg** + **Gradio**.

## Características principales
- **Pipeline local completo:** validación con FFprobe, detección de escenas (`PySceneDetect`), extracción de audio 16 kHz, transcripción con timestamps por palabra (`Faster-Whisper`, CUDA o CPU) y selección de momentos con `Ollama`.
- **Títulos centrados automáticos:** detecta o genera un título general del video original (`video_title`) y lo incrusta centrado en la zona segura superior (o en la banda desenfocada en modo `blur`). Editable por proyecto/clip (`video`, `clip`, `both` o desactivado).
- **Subtítulos animados y editables:** `.ass` (incrustados, palabra activa resaltada, caja uniforme y fade), `.srt` independientes, 6 plantillas, editor manual por segmento (`ID | texto`) y traducción local con Ollama.
- **Encuadre inteligente:** seguimiento facial automático (**YuNet** / OpenCV DNN con respaldo Haar frontal + perfil), recorte central o fondo desenfocado (`blur`), barra de progreso visual, marca de agua opcional, recorte de silencios con micro-fades y música de fondo con auto-ducking.
- **Presets editoriales y creación manual:** `viral`, `educativo`, `profesional`, `podcast`, `gaming`, `general`, además de clips manuales sin IA e importación directa por URL (`yt-dlp`).
- **Exportación verificada:** MP4 H.264 + AAC (`h264_nvenc` o `libx264`), SRT, miniatura, `.metadata.json`, `manifest.json`, sidecars de transcripción y descarga en paquete **ZIP**, con cola FIFO y limpieza de almacenamiento desde la UI.

## Requisitos del sistema
- Python 3.12+ (verificado con Python 3.14 en Ubuntu 26.04)
- `ffmpeg` y `ffprobe` (con `libx264`, `aac` y opcional `h264_nvenc`)
- `ollama` ejecutándose localmente (`http://127.0.0.1:11434`) con un modelo descargado (recomendado un modelo instructivo general, p. ej. `qwen2.5:7b-instruct` o `qwen3:8b`)
- Fuente `DejaVu Sans` (`fonts-dejavu-core` en Debian/Ubuntu)

## Instalación
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# Para ejecutar pruebas:
.venv/bin/pip install -r requirements-dev.txt
```

> Nota: `opencv-python` está fijado a `4.14.0.94` (requerido por `scenedetect 0.7.4`) porque la serie `5.1.0.95` omite `cv2.CascadeClassifier` y los haarcascades. Se omitió `opencv-python-headless` para evitar conflictos en `cv2/`.

## Uso

### Como aplicación de escritorio (Linux GTK3 + WebKit2)
```bash
./scripts/install_desktop.sh   # instala el ejecutable, menú de apps e icono en el escritorio
ai-autoclipper                 # o abre "AI AutoClipper" desde el menú de aplicaciones / Escritorio
```
También puedes ejecutarla directamente con `./AI-AutoClipper` sin instalar accesos directos. Para desinstalar los accesos directos (sin borrar tus videos ni tu base de datos), usa `./scripts/uninstall_desktop.sh`.

### Como servidor web local
```bash
.venv/bin/python app.py                 # abre el dashboard en http://127.0.0.1:7860
.venv/bin/python app.py --no-browser    # no intenta abrir el navegador
.venv/bin/python app.py --port 7861     # puerto alternativo
```

Flujo en la interfaz:
1. **Nuevo proyecto:** sube el video, indica (opcional) el **Título del video original**, elige preset y parámetros, y pulsa **Analizar y generar clips**.
2. **Análisis:** revisa el progreso en tiempo real, descarga la transcripción completa (`.srt`, `.txt`, `.json`) o cancela/reintenta/elimina el proyecto.
3. **Editor de clips:** ajusta título del clip, título del video original, visibilidad/origen del título, tiempos, plantilla, encuadre, zoom y silencios, y genera vistas previas rápidas (`540×960`).
4. **Exportaciones:** renderiza los clips seleccionados a `1080×1920` en `storage/clips/<job_id>/` (o la carpeta configurada).

## Estructura del proyecto
- `app.py` — punto de entrada CLI y arranque de Gradio.
- `config.py` — rutas, `AppSettings`, presets, perfiles de calidad y plantillas de subtítulos.
- `ai/` — cliente Ollama, prompts, validación Pydantic y ranking/deduplicación.
- `core/` — carga de video, audio, escenas, transcripción, análisis, encuadre, subtítulos y render FFmpeg.
- `database/` — modelos Pydantic y persistencia SQLite con migraciones automáticas.
- `services/` — cola FIFO, servicios de video, análisis, transcripción y exportación.
- `ui/` — interfaz Gradio, renderizadores HTML y tema oscuro.
- `tests/` — pruebas unitarias, de integración y humo HTTP real.

## Pruebas
```bash
.venv/bin/pytest -q
```
