# Hand-controlled ASCII Christmas tree

A 3D Christmas tree drawn with coloured characters. It has a garland, baubles,
twinkling lights, a star, gifts and falling snow. You control it with your hands
through the webcam.

## Styles

- **ascii**: the tree drawn in coloured characters on a night sky
- **neon**: colourful pixel blocks with glitch lines, crystal ornaments, light
  rings and glass gift boxes on bright blue

Hold up a **peace sign** with your left hand for about half a second to switch, or press **T**.
Start in a given style with `--style neon`.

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

Each hand has its own job, so they don't interfere and can work at the same time.

| Hand | Gesture | Effect |
|---|---|---|
| **Right** (moves the view) | Point and **draw circles** in the air, facing the camera | the tree turns with your finger; reverse the circle to turn back |
| | Fist, moved up / down | tilt the camera |
| **Left** (changes the tree) | Index + thumb out, other fingers curled | the thumb-index **gap sets growth** (close = seedling, wide = full tree) |
| | Open palm | tree **bursts into particles** + blizzard |
| | Fist | particles fly back together, snow calms |
| | Peace sign, held briefly | switch style |
| **Both** | Two fists, moved apart / together | zoom in / out; open either hand and the zoom **stays where you left it** |

To zoom further than your arms reach, open your hands, move them back, close them and go again.

The camera preview labels each hand LEFT or RIGHT. If they are the wrong way
round, or you would rather swap the jobs, press **X** or start with `--swap-hands`.

The tree grows in its decorations in order: branches unfurl, then the garland,
lights, baubles, the star, and finally the gifts drop in.

The tree holds still while a hand is in view, and goes back to turning slowly
about 1.5 seconds after your hands leave.

## Keyboard / mouse

Arrows ↑↓ grow, ←→ spin · W/S tilt · +/- or wheel zoom · drag to rotate ·
T (or 1 / 2) style · SPACE burst · A auto-spin · P camera preview · G glow · X swap hands · H help · R reset · ESC quit

## Options

`--style neon` · `--spin-speed 2` (a full turn per finger circle; 1 is half a turn) · `--font-size 9` (more detail, slower) · `--density 1.5` · `--camera 1` ·
`--swap-hands` · `--no-camera` · `--width/--height`
