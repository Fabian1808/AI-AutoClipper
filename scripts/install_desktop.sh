#!/usr/bin/env bash
# Instala AI AutoClipper como aplicación de escritorio en Linux (menú de apps, Escritorio y ~/.local/bin).
set -euo pipefail

APP_DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="$HOME/.local/bin"
APPS_DIR="$HOME/.local/share/applications"
ICON_SVG_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
ICON_PNG_DIR="$HOME/.local/share/icons/hicolor/256x256/apps"
DESKTOP_FILE="$APPS_DIR/ai-autoclipper.desktop"

chmod +x "$APP_DIR/AI-AutoClipper" "$APP_DIR/desktop_app.py"
mkdir -p "$BIN_DIR" "$APPS_DIR" "$ICON_SVG_DIR" "$ICON_PNG_DIR"

# Generar icono PNG si no existe
if [[ ! -f "$APP_DIR/assets/icon-256.png" && -x "$APP_DIR/.venv/bin/python" ]]; then
  "$APP_DIR/.venv/bin/python" - <<PY || true
from PIL import Image, ImageDraw
size = 512
img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
grad = Image.new("RGBA", (size, size), (0, 0, 0, 0))
px = grad.load()
for y in range(size):
    for x in range(size):
        t = (x + y) / (2 * (size - 1))
        r = int(124 + (45 - 124) * t)
        g = int(92 + (212 - 92) * t)
        b = int(255 + (191 - 255) * t)
        px[x, y] = (r, g, b, 255)
mask = Image.new("L", (size, size), 0)
md = ImageDraw.Draw(mask)
md.rounded_rectangle((24, 24, size - 24, size - 24), radius=112, fill=255)
img.paste(grad, (0, 0), mask)
d = ImageDraw.Draw(img)
d.rounded_rectangle((111, 141, 145, 371), radius=17, fill=(255, 255, 255, 220))
d.polygon([(188, 138), (402, 256), (188, 374)], fill=(255, 255, 255, 255))
img.resize((256, 256), Image.Resampling.LANCZOS).save("$APP_DIR/assets/icon-256.png")
PY
fi

# Instalar iconos
if [[ -f "$APP_DIR/assets/icon.svg" ]]; then
  cp -f "$APP_DIR/assets/icon.svg" "$ICON_SVG_DIR/ai-autoclipper.svg"
fi
if [[ -f "$APP_DIR/assets/icon-256.png" ]]; then
  cp -f "$APP_DIR/assets/icon-256.png" "$ICON_PNG_DIR/ai-autoclipper.png"
fi

# Enlace ejecutable en PATH del usuario
ln -sf "$APP_DIR/AI-AutoClipper" "$BIN_DIR/ai-autoclipper"

# Entrada .desktop para el menú de aplicaciones
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=AI AutoClipper
GenericName=Editor de Clips con IA
Comment=Genera clips verticales 1080x1920 con IA 100% local (Whisper + Ollama + FFmpeg)
Exec=$APP_DIR/AI-AutoClipper
Path=$APP_DIR
Icon=ai-autoclipper
Terminal=false
Categories=AudioVideo;Video;AudioVideoEditing;
Keywords=video;clips;shorts;tiktok;reels;whisper;ollama;ia;
StartupWMClass=ai-autoclipper
StartupNotify=true
EOF
chmod +x "$DESKTOP_FILE"

# Acceso directo en el Escritorio (detecta Escritorio o Desktop)
USER_DESKTOP=""
if command -v xdg-user-dir >/dev/null 2>&1; then
  CANDIDATE="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
  if [[ -n "$CANDIDATE" && -d "$CANDIDATE" && "$CANDIDATE" != "$HOME" ]]; then
    USER_DESKTOP="$CANDIDATE"
  fi
fi
if [[ -z "$USER_DESKTOP" ]]; then
  for d in "$HOME/Escritorio" "$HOME/Desktop"; do
    if [[ -d "$d" ]]; then
      USER_DESKTOP="$d"
      break
    fi
  done
fi
if [[ -n "$USER_DESKTOP" ]]; then
  cp -f "$DESKTOP_FILE" "$USER_DESKTOP/AI-AutoClipper.desktop"
  chmod +x "$USER_DESKTOP/AI-AutoClipper.desktop"
  if command -v gio >/dev/null 2>&1; then
    gio set "$USER_DESKTOP/AI-AutoClipper.desktop" metadata::trusted true 2>/dev/null || true
  fi
fi

# Actualizar cachés de escritorio e iconos
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS_DIR" 2>/dev/null || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "$HOME/.local/share/icons/hicolor" 2>/dev/null || true

echo "✓ AI AutoClipper instalado como aplicación de escritorio:"
echo "  - Ejecutable: $APP_DIR/AI-AutoClipper"
echo "  - Comando:    $BIN_DIR/ai-autoclipper"
echo "  - Menú Apps:  $DESKTOP_FILE"
[[ -n "$USER_DESKTOP" ]] && echo "  - Escritorio: $USER_DESKTOP/AI-AutoClipper.desktop"
