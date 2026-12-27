# Pendientes de mejora — AI AutoClipper

Lista priorizada derivada de la auditoría del proyecto para futuras iteraciones.

## Prioridad alta (calidad de clips y edición)
- [ ] **Mejorar detección y seguimiento facial:** reemplazar Haar Cascade (`cv2.CascadeClassifier`) por **YuNet (OpenCV DNN)** o **MediaPipe Face Detection** para que el encuadre `rostro`/`auto` funcione bien con perfiles, distancia, movimiento y poca luz (en pruebas reales Haar solo detectó `6/53` muestras = `11 %` y cayó a `blur`).
- [ ] **Cambiar modelo de Ollama por defecto:** sustituir `qwen2.5-coder:7b-32k` (enfocado en código) por un modelo instructivo general (p. ej. `qwen2.5:7b-instruct`, `qwen3:8b` o `llama3.1:8b`) para mejorar redacción, tildes, `hook` y precisión de timestamps.
- [ ] **Consistencia de idioma y traducción de subtítulos:** permitir elegir el idioma de salida de títulos/descripciones y añadir opción de traducir subtítulos al español cuando el video original esté en otro idioma (p. ej. inglés).
- [ ] **Subir precisión de transcripción:** evaluar `large-v3-turbo` como opción recomendada en GPUs de 8 GB+ VRAM (como RTX 4060) para evitar errores de reconocimiento propios de `small`.
- [ ] **Acabado editorial avanzado:**
  - Animaciones de entrada/salida (fade/pop) en título y subtítulos.
  - Barra de progreso visual superior/inferior.
  - Marca de agua / logo opcional usando `assets/`.
  - Música de fondo opcional con ducking bajo la voz.
  - Personalización visual del título en pantalla (color, fuente, tamaño, posición vertical).

## Prioridad media (UX y flujo de trabajo)
- [ ] **Editor manual de texto de subtítulos:** permitir corregir palabras mal transcritas antes del render final.
- [ ] **Descarga en paquete ZIP y sidecars:** exponer descarga conjunta de todos los clips exportados + SRT + metadatos + transcripción (`copy_export_sidecars()`).
- [ ] **Limpieza de almacenamiento desde la UI:** herramienta para purgar `storage/cache`, `storage/temp` y vistas previas antiguas con indicador de espacio ocupado.
- [ ] **Creación manual de clips:** permitir definir manualmente un rango `[inicio, fin]` sin depender del análisis con Ollama.
- [ ] **Importación directa por URL:** integración opcional con `yt-dlp` para conservar el título real de videos descargados.

## Prioridad baja (mantenibilidad y repositorio)
- [ ] **Limpiar dependencias OpenCV en `requirements.lock.txt`:** revisar la convivencia de `opencv-python` y `opencv-python-headless` para evitar conflictos al reinstalar.
- [ ] **Configurar tooling y CI:** añadir `pyproject.toml`, linter (`ruff`), verificación de tipos (`mypy`/`pyright`) y workflow de GitHub Actions para ejecutar `pytest` en cada push/PR.
- [ ] **Refrescar `credential.https://github.com.helper` local:** ejecutar `gh auth setup-git` si en terminal falla el helper antiguo de `/tmp/opencode/bin/gh`.
