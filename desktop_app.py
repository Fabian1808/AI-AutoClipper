#!/usr/bin/env python3
"""Lanzador de escritorio nativo (GTK3 + WebKit2GTK) para AI AutoClipper.

Ejecuta el backend local de Gradio (`.venv/bin/python app.py`) en segundo plano
si aún no está activo y lo muestra dentro de una ventana de aplicación nativa
con su propio icono, diálogos de archivo y gestor de descargas integrado.

Uso:
    python3 desktop_app.py              # abre la app en ventana nativa
    python3 desktop_app.py --port 7860  # usa un puerto específico
    python3 desktop_app.py --check      # comprueba GTK/WebKit2 sin abrir ventana
    python3 desktop_app.py --browser    # abre en el navegador del sistema
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

# Evitar cierres inesperados (SIGSEGV) de WebKit2GTK con drivers NVIDIA en Wayland.
if os.path.exists("/dev/nvidia0"):
    os.environ.setdefault("WEBKIT_DISABLE_DMABUF_RENDERER", "1")

APP_NAME = "AI AutoClipper"
APP_ID = "ai-autoclipper"
BASE_DIR = Path(__file__).resolve().parent
ICON_SVG = BASE_DIR / "assets" / "icon.svg"
ICON_PNG = BASE_DIR / "assets" / "icon-256.png"
VENV_PYTHON = BASE_DIR / ".venv" / "bin" / "python"
APP_SCRIPT = BASE_DIR / "app.py"
LOG_DIR = BASE_DIR / "logs"
BACKEND_LOG = LOG_DIR / "desktop_backend.log"

SPLASH_HTML = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>AI AutoClipper</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: radial-gradient(circle at 20% 20%, #1b2240 0%, #0b101b 60%);
    color: #e6ecf8; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    display: flex; align-items: center; justify-content: center; user-select: none;
  }
  .card {
    text-align: center; padding: 40px 48px; border-radius: 22px;
    background: rgba(16, 23, 37, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.16);
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
    min-width: 340px; max-width: 460px;
  }
  .logo {
    width: 68px; height: 68px; border-radius: 18px; margin: 0 auto 18px;
    display: grid; place-items: center;
    background: linear-gradient(135deg, #7c5cff 0%, #2dd4bf 100%);
    box-shadow: 0 12px 32px rgba(124, 92, 255, 0.35);
  }
  .logo svg { width: 36px; height: 36px; }
  h1 { margin: 0; font-size: 26px; font-weight: 800; letter-spacing: -0.02em; }
  h1 span { background: linear-gradient(90deg, #b9a8ff, #5eead4); -webkit-background-clip: text; color: transparent; }
  .sub { margin: 6px 0 26px; font-size: 13px; color: #94a3b8; }
  .spinner {
    width: 30px; height: 30px; margin: 0 auto 14px; border-radius: 50%;
    border: 3px solid rgba(148, 163, 184, 0.22);
    border-top-color: #5eead4; animation: spin 0.85s linear infinite;
  }
  #status { font-size: 13.5px; color: #cbd5e1; margin: 0; }
  .err { color: #fca5a5 !important; }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
  <div class="card">
    <div class="logo">
      <svg viewBox="0 0 24 24" fill="none">
        <path d="M8 5.5v13l10.5-6.5L8 5.5z" fill="white"/>
        <path d="M4.5 7.5v9" stroke="white" stroke-width="2" stroke-linecap="round" opacity=".8"/>
      </svg>
    </div>
    <h1>AI <span>AutoClipper</span></h1>
    <p class="sub">Clips verticales 1080×1920 con IA 100 % local</p>
    <div class="spinner" id="sp"></div>
    <p id="status">Iniciando motor local…</p>
  </div>
</body>
</html>
"""


def _is_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _is_autoclipper_alive(url: str, timeout: float = 1.5) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AI-AutoClipper-Desktop/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            body = resp.read(8192).decode("utf-8", errors="ignore")
            return "AutoClipper" in body or "gradio" in body.lower()
    except Exception:
        return False


def _find_free_port(preferred: int, host: str = "127.0.0.1") -> int:
    if not _is_port_open(host, preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _downloads_dir() -> Path:
    try:
        proc = subprocess.run(
            ["xdg-user-dir", "DOWNLOAD"],
            capture_output=True, text=True, timeout=3, stdin=subprocess.DEVNULL,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            path = Path(proc.stdout.strip())
            if path.is_dir():
                return path
    except Exception:
        pass
    for name in ("Descargas", "Downloads"):
        candidate = Path.home() / name
        if candidate.is_dir():
            return candidate
    return Path.home()


def _unique_destination(folder: Path, filename: str) -> Path:
    safe_name = Path(filename or "descarga").name
    dest = folder / safe_name
    if not dest.exists():
        return dest
    stem, suffix = dest.stem, dest.suffix
    counter = 1
    while True:
        candidate = folder / f"{stem} ({counter}){suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


class BackendManager:
    """Gestiona el ciclo de vida del servidor Gradio local."""

    def __init__(self, host: str = "127.0.0.1", preferred_port: int = 7860):
        self.host = host
        self.preferred_port = preferred_port
        self.port = preferred_port
        self.url = f"http://{host}:{preferred_port}"
        self.proc: subprocess.Popen | None = None
        self.owned = False
        self._log_handle = None

    def ensure_ollama_if_installed(self) -> None:
        if _is_port_open("127.0.0.1", 11434, timeout=0.4):
            return
        ollama = shutil.which("ollama")
        if not ollama:
            return
        try:
            subprocess.Popen(
                [ollama, "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception:
            pass

    def start_or_attach(self, status_cb=None, timeout: float = 45.0) -> tuple[bool, str]:
        target_url = f"http://{self.host}:{self.preferred_port}"
        if _is_autoclipper_alive(target_url):
            self.port = self.preferred_port
            self.url = target_url
            self.owned = False
            if status_cb:
                status_cb("Conectando a la instancia en ejecución…")
            return True, self.url

        self.ensure_ollama_if_installed()

        python_bin = str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable
        if not APP_SCRIPT.is_file():
            return False, f"No se encontró {APP_SCRIPT}."

        self.port = _find_free_port(self.preferred_port, self.host)
        self.url = f"http://{self.host}:{self.port}"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self._log_handle = open(BACKEND_LOG, "a", encoding="utf-8")

        if status_cb:
            status_cb(f"Iniciando servidor local en puerto {self.port}…")

        cmd = [
            python_bin,
            str(APP_SCRIPT),
            "--no-browser",
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            self.owned = True
        except Exception as exc:
            self._close_log()
            return False, f"No se pudo iniciar el servidor: {exc}"

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._close_log()
                return False, f"El servidor terminó inesperadamente (revisa {BACKEND_LOG})."
            if _is_autoclipper_alive(self.url, timeout=1.0):
                return True, self.url
            time.sleep(0.35)

        return False, f"El servidor tardó demasiado en responder (revisa {BACKEND_LOG})."

    def stop(self) -> None:
        if not self.owned or self.proc is None:
            self._close_log()
            return
        if self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    self.proc.terminate()
                except Exception:
                    pass
            try:
                self.proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    self.proc.kill()
        self.proc = None
        self._close_log()

    def _close_log(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None


def _import_gtk_webkit():
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    gi.require_version("WebKit2", "4.1")
    from gi.repository import Gdk, GLib, Gtk, WebKit2

    return Gtk, WebKit2, GLib, Gdk


def _run_desktop_window(backend: BackendManager, debug: bool = False) -> int:
    Gtk, WebKit2, GLib, Gdk = _import_gtk_webkit()

    GLib.set_prgname(APP_ID)
    GLib.set_application_name(APP_NAME)

    settings_gtk = Gtk.Settings.get_default()
    if settings_gtk is not None:
        settings_gtk.set_property("gtk-application-prefer-dark-theme", True)

    window = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
    window.set_title(APP_NAME)
    window.set_default_size(1360, 860)
    window.set_position(Gtk.WindowPosition.CENTER)
    icon_file = ICON_PNG if ICON_PNG.is_file() else ICON_SVG
    if icon_file.is_file():
        try:
            window.set_icon_from_file(str(icon_file))
        except Exception:
            pass

    vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
    window.add(vbox)

    # Barra discreta de notificaciones (descargas, etc.)
    infobar = Gtk.InfoBar()
    infobar.set_show_close_button(True)
    infobar.set_message_type(Gtk.MessageType.INFO)
    info_label = Gtk.Label(label="")
    info_label.set_xalign(0.0)
    infobar.get_content_area().add(info_label)
    open_dl_btn = infobar.add_button("Abrir carpeta", Gtk.ResponseType.OK)
    last_download_dir: list[Path] = [_downloads_dir()]

    def _on_infobar_response(_bar, response_id):
        infobar.set_revealed(False)
        if response_id == Gtk.ResponseType.OK and last_download_dir[0].exists():
            opener = shutil.which("xdg-open")
            if opener:
                subprocess.Popen(
                    [opener, str(last_download_dir[0])],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL, start_new_session=True,
                )

    infobar.connect("response", _on_infobar_response)
    infobar.set_revealed(False)
    vbox.pack_start(infobar, False, False, 0)

    web_context = WebKit2.WebContext.get_default()
    webview = WebKit2.WebView.new_with_context(web_context)
    web_settings = webview.get_settings()
    web_settings.set_enable_javascript(True)
    web_settings.set_enable_html5_local_storage(True)
    web_settings.set_enable_media(True)
    web_settings.set_media_playback_requires_user_gesture(False)
    web_settings.set_enable_developer_extras(bool(debug))
    web_settings.set_enable_smooth_scrolling(True)

    bg_rgba = Gdk.RGBA()
    bg_rgba.parse("#0b101b")
    webview.set_background_color(bg_rgba)
    vbox.pack_start(webview, True, True, 0)

    def _show_notice(text: str, show_open: bool = False):
        info_label.set_text(text)
        open_dl_btn.set_visible(show_open)
        infobar.set_revealed(True)

    # Descargas nativas a ~/Descargas (MP4, SRT, ZIP, etc.)
    def _on_download_started(_ctx, download):
        def _on_decide_destination(_dl, suggested_name):
            folder = _downloads_dir()
            dest = _unique_destination(folder, suggested_name)
            last_download_dir[0] = folder
            download.set_destination(dest.as_uri())
            return True

        def _on_finished(dl):
            dest_uri = dl.get_destination() or ""
            name = Path(urllib.parse.unquote(urllib.parse.urlparse(dest_uri).path)).name or "archivo"
            _show_notice(f"Descarga completada: {name} ({last_download_dir[0]})", show_open=True)

        def _on_failed(_dl, err):
            _show_notice(f"Error al descargar: {err.message}", show_open=False)

        download.connect("decide-destination", _on_decide_destination)
        download.connect("finished", _on_finished)
        download.connect("failed", _on_failed)

    web_context.connect("download-started", _on_download_started)

    # Enlaces externos se abren en el navegador del sistema
    def _on_decide_policy(_wv, decision, decision_type):
        if decision_type in (
            WebKit2.PolicyDecisionType.NAVIGATION_ACTION,
            WebKit2.PolicyDecisionType.NEW_WINDOW_ACTION,
        ):
            nav = decision.get_navigation_action()
            uri = nav.get_request().get_uri() or ""
            parsed = urllib.parse.urlparse(uri)
            if parsed.scheme in ("http", "https") and parsed.hostname not in ("127.0.0.1", "localhost", None):
                webbrowser.open(uri)
                decision.ignore()
                return True
        return False

    webview.connect("decide-policy", _on_decide_policy)

    # Atajos de teclado: F5/Ctrl+R recargar, Ctrl+Q salir
    def _on_key_press(_win, event):
        state = event.state & Gtk.accelerator_get_default_mod_mask()
        key = Gdk.keyval_name(event.keyval)
        if key == "F5" or (state == Gdk.ModifierType.CONTROL_MASK and key in ("r", "R")):
            webview.reload()
            return True
        if state == Gdk.ModifierType.CONTROL_MASK and key in ("q", "Q"):
            window.close()
            return True
        return False

    window.connect("key-press-event", _on_key_press)

    def _on_destroy(_win):
        backend.stop()
        Gtk.main_quit()

    window.connect("destroy", _on_destroy)

    # Pantalla de carga inicial
    webview.load_html(SPLASH_HTML, "http://127.0.0.1/")
    window.show_all()
    infobar.set_revealed(False)

    def _set_splash_status(message: str, is_error: bool = False):
        safe = message.replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ")
        cls = "err" if is_error else ""
        js = (
            f"var s=document.getElementById('status'); if(s){{s.textContent='{safe}'; s.className='{cls}';}}"
            + ("var sp=document.getElementById('sp'); if(sp){sp.style.display='none';}" if is_error else "")
        )
        if hasattr(webview, "evaluate_javascript"):
            webview.evaluate_javascript(js, -1, None, None, None, None, None)
        else:
            webview.run_javascript(js, None, None, None)

    def _boot_worker():
        ok, result = backend.start_or_attach(
            status_cb=lambda msg: GLib.idle_add(_set_splash_status, msg, False)
        )
        if ok:
            GLib.idle_add(webview.load_uri, result)
        else:
            GLib.idle_add(_set_splash_status, result, True)

    threading.Thread(target=_boot_worker, name="backend-boot", daemon=True).start()

    try:
        Gtk.main()
    finally:
        backend.stop()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"{APP_NAME} · aplicación de escritorio")
    parser.add_argument("--host", default="127.0.0.1", help="Interfaz local del backend")
    parser.add_argument("--port", type=int, default=7860, help="Puerto preferido del backend")
    parser.add_argument("--browser", action="store_true", help="Abrir en el navegador en vez de ventana nativa")
    parser.add_argument("--debug", action="store_true", help="Habilitar inspector web (DevTools)")
    parser.add_argument("--check", action="store_true", help="Verificar dependencias GTK/WebKit2 y salir")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.check:
        try:
            _import_gtk_webkit()
            print("OK: GTK 3.0 + WebKit2 4.1 disponibles.")
            return 0
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    backend = BackendManager(host=args.host, preferred_port=args.port)
    if args.browser:
        ok, result = backend.start_or_attach(status_cb=lambda m: print(m, flush=True))
        if not ok:
            print(f"Error: {result}", file=sys.stderr)
            return 1
        webbrowser.open(result)
        print(f"{APP_NAME} activo en {result}. Pulsa Ctrl+C para salir.", flush=True)
        try:
            if backend.owned and backend.proc is not None:
                backend.proc.wait()
        except KeyboardInterrupt:
            pass
        finally:
            backend.stop()
        return 0

    try:
        return _run_desktop_window(backend, debug=args.debug)
    except Exception as exc:
        print(f"No se pudo abrir la ventana nativa ({exc}). Abriendo en el navegador…", file=sys.stderr)
        ok, result = backend.start_or_attach()
        if not ok:
            print(f"Error: {result}", file=sys.stderr)
            return 1
        webbrowser.open(result)
        if backend.owned and backend.proc is not None:
            try:
                backend.proc.wait()
            except KeyboardInterrupt:
                pass
            finally:
                backend.stop()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
