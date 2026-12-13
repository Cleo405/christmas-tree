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

## Build the tree

The app starts with an empty night. Each gesture adds one part, and a hint at the
bottom shows the next one. Either hand works.

| Step | Gesture | What happens |
|---|---|---|
| 1 | Make a fist, then open it (or hold your palm open) | a seed of light falls and a magic circle spreads over the ground |
| 2 | Point and draw circles | a ring of light climbs and the tree grows beneath it |
| 3 | Snap your fingers | the star lights up |
| 4 | Draw circles again | the garland winds down the tree |
| 5 | Open both hands | gifts drop in |
| 6 | Make a heart with both hands | a reindeer gallops around the tree |
| 7 | Wave with one hand | snow pours from the star |

After that your hands control the finished tree, as described below.

**N** plays the current step for you, **ENTER** finishes the tree at once and
**B** builds it again. **H** hides or shows the on-screen guides, and they stay hidden
when you build again; `--no-hints` starts without them. `--skip-build` starts with the finished tree.

Press **V** for the camera view: a tall window with the camera on top and the tree
below. `--camera-view` starts that way.

## Control the finished tree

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
T (or 1 / 2) style · SPACE burst · A auto-spin · P camera preview · G glow · V camera view · B build again · X swap hands · H help · R reset · ESC quit

## Options

`--style neon` · `--spin-speed 2` (a full turn per finger circle; 1 is half a turn) · `--skip-build` · `--camera-view` · `--font-size 7` (more detail, slower; default 8) · `--density 1.5` · `--camera 1` ·
`--swap-hands` · `--no-camera` · `--width/--height`
