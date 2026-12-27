# Pendientes de mejora — AI AutoClipper

Lista priorizada derivada de la auditoría del proyecto para futuras iteraciones.

## Prioridad alta (calidad de clips y edición)
- [x] **Mejorar detección y seguimiento facial:** **YuNet (`cv2.FaceDetectorYN`)** instalado y activo en `storage/models/face_detection_yunet_2023mar.onnx` (pasó de `11 %` con Haar a `60 %` en Clip 1 y `76 %` en Clip 2 en pruebas reales), con respaldo automático Haar frontal + perfil.
- [x] **Cambiar modelo de Ollama por defecto:** instalado `qwen2.5:7b-instruct` (~4.7 GB) y configurado en los ajustes locales de la instancia para mejorar redacción, tildes, `hook` y precisión de timestamps.
- [x] **Consistencia de idioma y traducción de subtítulos:** ajuste `metadata_language` (`auto`, `es`, `en`, etc.) en Configuración/prompts y botón **Traducir con Ollama** por clip dentro del Editor de clips.
- [x] **Subir precisión de transcripción:** descargado Faster-Whisper `large-v3-turbo` en `storage/models/whisper/` y configurado en los ajustes locales para aprovechar la RTX 4060 (8 GB VRAM).
- [x] **Acabado editorial avanzado:**
  - [x] Animaciones de entrada/salida (fade) en título y subtítulos (`title_fade`).
  - [x] Barra de progreso visual inferior sincronizada con la duración (`progress_bar`).
  - [x] Marca de agua / logo opcional (`watermark_path`, p. ej. desde `assets/`).
  - [x] Música de fondo opcional con auto-ducking bajo la voz (`bg_music_path`, `bg_music_volume` + `sidechaincompress`).
  - [x] Personalización visual del título en pantalla (color y posición vertical).

## Prioridad media (UX y flujo de trabajo)
- [x] **Editor manual de texto de subtítulos:** acordeón **Editar o traducir texto de subtítulos** en el Editor de clips (formato `ID | texto`, no destructivo, conserva timestamps exactos).
- [x] **Descarga en paquete ZIP y sidecars:** copia automática de `transcript.srt/.txt/.json` al exportar y botón **Descargar todo en ZIP** en Exportaciones.
- [x] **Limpieza de almacenamiento desde la UI:** tarjeta de uso real en Configuración con botón **Limpiar caché, temporales y previews** (protegiendo proyectos activos).
- [x] **Creación manual de clips:** acordeón **＋ Crear clip manual (sin IA)** en el Editor de clips con ajuste a palabras completas.
- [x] **Importación directa por URL:** acordeón **O importar desde URL (yt-dlp)** en Nuevo proyecto, conservando el título real del video.

## Prioridad baja (mantenibilidad y repositorio)
- [x] **Limpiar dependencias OpenCV en `requirements.lock.txt`:** eliminado `opencv-python-headless==4.14.0.94` de `requirements.txt` y `requirements.lock.txt`, manteniendo únicamente `opencv-python==4.14.0.94` (requerido por `scenedetect 0.7.4`).
- [x] **Configurar tooling y CI:** añadidos `pyproject.toml` (pytest + ruff) y `.github/workflows/ci.yml` para ejecutar pruebas en cada push/PR.
- [x] **Refrescar `credential.https://github.com.helper` local:** ejecutado `gh auth setup-git` para apuntar al binario vigente de `gh` (`/usr/bin/gh`).
