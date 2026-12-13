# Hand-controlled ASCII Christmas tree

A 3D Christmas tree drawn with coloured characters. It has a garland, baubles,
twinkling lights, a star, gifts and falling snow. You control it with your hands
through the webcam.

## Run

```bash
git clone https://github.com/Cleo405/christmas-tree.git
cd christmas-tree
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python hand_tree.py
```

(Or `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`.)

On macOS, the first run asks for camera access for the app that launched it
(Terminal, VS Code, …). If it was denied, enable it in
System Settings → Privacy & Security → Camera and restart that app.

## Gestures

| Gesture | Effect |
|---|---|
| Index + thumb out, other fingers curled | the thumb-index **gap sets growth** (close = seedling, wide = full tree) |
| Move a hand left / right | spin the tree (centre = stop) |
| Move a hand up / down | tilt the camera |
| Open palm | tree **bursts into particles** + blizzard |
| Fist | particles fly back together, snow calms |
| Two hands apart / together | zoom in / out |

The tree grows in its decorations in order: branches unfurl, then the garland,
lights, baubles, the star, and finally the gifts drop in.

## Keyboard / mouse

Arrows ↑↓ grow, ←→ spin · W/S tilt · +/- or wheel zoom · drag to rotate ·
SPACE burst · A auto-spin · P camera preview · G glow · H help · R reset · ESC quit

## Options

`--font-size 9` (more detail, slower) · `--density 1.5` · `--camera 1` ·
`--no-camera` · `--width/--height`
