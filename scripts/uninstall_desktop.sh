#!/usr/bin/env bash
# Desinstala los accesos directos de escritorio de AI AutoClipper (no borra tus videos ni la base de datos).
set -euo pipefail

rm -f "$HOME/.local/bin/ai-autoclipper"
rm -f "$HOME/.local/share/applications/ai-autoclipper.desktop"
rm -f "$HOME/.local/share/icons/hicolor/scalable/apps/ai-autoclipper.svg"
rm -f "$HOME/.local/share/icons/hicolor/256x256/apps/ai-autoclipper.png"
rm -f "$HOME/Escritorio/AI-AutoClipper.desktop"
rm -f "$HOME/Desktop/AI-AutoClipper.desktop"

command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$HOME/.local/share/applications" 2>/dev/null || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "$HOME/.local/share/icons/hicolor" 2>/dev/null || true

echo "✓ Accesos directos de AI AutoClipper eliminados (el proyecto y tus clips siguen intactos)."
