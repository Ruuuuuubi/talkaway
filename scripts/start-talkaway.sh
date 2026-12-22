#!/bin/sh
# Started by a desktop shortcut on Linux. Output goes to a log file because there is no terminal.
# Stop the app with the Quit button, or by closing its browser page.
mkdir -p "$HOME/.cache/talkaway"
cd "$(dirname "$0")/.." || exit 1
exec "$HOME/.local/bin/uv" run talkaway >> "$HOME/.cache/talkaway/app.log" 2>&1
