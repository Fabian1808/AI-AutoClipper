#!/usr/bin/env python3
"""Punto de entrada de AI AutoClipper.

Uso:
    .venv/bin/python app.py                 # abre el dashboard en http://127.0.0.1:7860
    .venv/bin/python app.py --no-browser    # no intenta abrir el navegador
    .venv/bin/python app.py --port 7861 --host 127.0.0.1
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Permitir ejecutar desde cualquier directorio.
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import APP_NAME, APP_VERSION, DB_PATH, LOG_PATH, setup_logging  # noqa: E402
from database.db import Database  # noqa: E402
from services.job_queue import JobQueue  # noqa: E402
from ui.app import build_ui, launch_kwargs  # noqa: E402

logger = logging.getLogger("autoclipper")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"{APP_NAME} {APP_VERSION} · clips verticales con IA 100 % local")
    parser.add_argument("--host", default="127.0.0.1", help="Interfaz de red donde escuchar (por defecto solo local)")
    parser.add_argument("--port", type=int, default=7860, help="Puerto HTTP (por defecto 7860)")
    parser.add_argument("--no-browser", action="store_true", help="No intentar abrir el navegador automáticamente")
    parser.add_argument("--debug", action="store_true", help="Registro con nivel DEBUG")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(logging.DEBUG if args.debug else logging.INFO)
    logger.info("Iniciando %s %s", APP_NAME, APP_VERSION)

    db = Database(DB_PATH)
    queue = JobQueue(db)
    # Los trabajos que quedaron a medias en una ejecución anterior se marcan como
    # interrumpidos, y los que seguían en cola se reencolan automáticamente.
    queue.start()

    demo = build_ui(db, queue)
    try:
        setup = demo.queue(default_concurrency_limit=8)
    except TypeError:  # compatibilidad con versiones sin el parámetro
        setup = demo.queue()
    kwargs = launch_kwargs(db)
    url = f"http://{'127.0.0.1' if args.host in {'0.0.0.0', '::'} else args.host}:{args.port}"
    logger.info("Dashboard disponible en %s (base de datos: %s, registro: %s)", url, DB_PATH, LOG_PATH)
    print(f"\n  {APP_NAME} {APP_VERSION}\n  Dashboard: {url}\n  Base de datos: {DB_PATH}\n  Registro: {LOG_PATH}\n", flush=True)
    try:
        # `show_error` ya viene en launch_kwargs(); pasarlo también aquí provocaría
        # "got multiple values for keyword argument".
        setup.launch(
            server_name=args.host,
            server_port=args.port,
            inbrowser=not args.no_browser,
            quiet=False,
            **kwargs,
        )
    except KeyboardInterrupt:
        logger.info("Interrupción recibida; cerrando…")
    finally:
        queue.stop(timeout=3.0)
        logger.info("%s detenido.", APP_NAME)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
