# FINGERFRAME

Make a shape with your fingers in front of the webcam, and whatever falls inside
that shape is re-rendered as a thermal camera — or one of seven other looks.
Hand tracking runs locally on the CPU; no video ever leaves the machine.

Runs on **macOS, Windows and Linux**.

## The effect

Hold up two hands and the region spanned by your fingertips is re-coloured,
tracking your fingers as you move them:

| | | |
|---|---|---|
| ![](docs/effect-1.jpg) | ![](docs/effect-2.jpg) | ![](docs/effect-3.jpg) |

The shape follows the actual fingertip positions, so tilting or skewing your
hands skews the window with them — it is not an axis-aligned box.

> These three frames are from the reference video that inspired the project,
> not output from this program — they are here because they show the idea
> clearly. The contact sheets further down are genuine renders from the code.

![the eight themes](themes.png)

## Quick start

**macOS / Linux**

```bash
./run.sh
```

**Windows**

```bat
run.bat
```

The first run creates a virtualenv, installs the dependencies, and downloads the
hand-tracking model (~7 MB) from Google's MediaPipe model CDN. After that it
starts straight up. Press `?` in the window for the key list, `q` to quit.

> **Python 3.12 is required.** MediaPipe publishes no wheels for 3.13+. The
> launchers pin 3.12 automatically when [uv](https://docs.astral.sh/uv/) or a
> `python3.12` is on PATH.

## Camera permission

The camera is opened by **the terminal you launch from**, not by the script — so
that terminal is what needs permission.

| OS | Where |
|---|---|
| macOS | System Settings → Privacy & Security → Camera → enable your terminal, then **fully quit it** (⌘Q) and reopen. The grant only applies on a fresh launch. |
| Windows | Settings → Privacy & security → Camera → allow desktop apps to access your camera. |
| Linux | Your user must be in the `video` group: `sudo usermod -aG video $USER`, then log out and back in. |

## Which camera?

Virtual webcams — OBS, ManyCam, Snap Camera, NVIDIA Broadcast — register as
system capture plugins and enumerate **ahead of real hardware**, so plain
"camera 0" is often a virtual device showing a placeholder rather than your
webcam. FINGERFRAME reads device names and picks the first real one:

```
$ ./run.sh --list-cameras
  [0] OBS Virtual Camera      (virtual)
  [1] Integrated Webcam       (default)
  [2] Logitech C920
```

Override with an index or a name — `--camera 2`, or `--camera logitech` — and
press **`c`** in the window to cycle devices live, which is the fastest way to
find the right one.

**Indices are not stable.** They shift as devices appear and disappear: unplug a
phone or launch a virtual-cam app and everything renumbers. Prefer
`--camera logitech` over `--camera 2`.

### When the camera won't work

Opening a device proves nothing — one held by another app opens fine and then
hands over no frames. FINGERFRAME reads a real frame before committing to a
device, falls through to the next one if that fails, and says what it skipped.

```bash
./run.sh --probe      # test each real camera, report which deliver frames
```

If nothing works, it is almost always one of:

- **Another app is holding the camera.** OBS, ManyCam, Snap Camera, Zoom, Teams.
  Quit them and retry. Some virtual-cam tools run a *background helper* that
  grabs the physical webcam even when the app itself is closed — on macOS check
  with `ps aux | grep -iE 'snapcamera|manycam'`. This is why FINGERFRAME never
  opens a virtual camera on its own; doing so can make it seize the real one.
- **The terminal lacks camera permission.** See the table above.
- **A closed laptop lid.** In clamshell mode the built-in camera is off entirely,
  and only external or virtual cameras will work.

## Making shapes

Press `m` to cycle modes. **`POLY` is the default** — it connects the dots
between your fingertips.

![the four shape modes](shapes.png)

| Mode | What you get |
|---|---|
| **`POLY`** (default) | Connects the dots between every *extended* fingertip, across both hands. Five fingers out gives a pentagon; two hands gives the region your fingers enclose. Curled fingers are excluded, so the shape doesn't collapse when you half-close your hand. |
| `FRAME` | Two hands each making an "L" — the classic director's viewfinder. The box spans your two L-corners. |
| `LENS` | One hand: a circle you resize by pinching thumb and index. |
| `HULL` | The outline of your hand itself becomes the window. |

Press `l` to see the tracked joints: solid yellow dots are extended fingertips
being used as shape corners, hollow red ones are curled fingers being ignored.

## Precision

Landmarks are filtered with a [One Euro
filter](https://gery.casiez.net/1euro/) rather than a flat moving average. A
plain average forces a choice between jitter and lag; One Euro filters hard
while your hand is still and barely at all while it moves. Measured against the
exponential average it replaced, on 1 px of simulated tracker noise:

| | jitter, hand still | lag, hand moving |
|---|---|---|
| exponential average | 0.44 px | 8.13 px |
| One Euro | **0.32 px** | **2.56 px** |

Each physical hand keeps its own filter, matched frame to frame by nearest
centroid rather than by MediaPipe's left/right label — that label flips often
enough to visibly swap the filters and make the shape lurch.

Mask edges are crisp by default. Press `e` for a soft edge, or set it explicitly
with `--feather 12`. Tune the filter with `--smooth`: lower is steadier but
laggier, higher tracks faster but jitters more.

## Keys

| Key | Action |
|---|---|
| `n` / `p` | next / previous theme |
| `1`–`8` | jump straight to a theme |
| `m` | cycle shape mode: poly → frame → lens → hull |
| `f` | freeze the window in place (drop your hands, it stays) |
| `i` | invert — theme everything *outside* the shape instead |
| `[` / `]` | shrink / grow the window |
| `c` | switch to the next camera |
| `e` | crisp / soft mask edge |
| `l` | show tracked joints |
| `s` | save a still to `captures/` |
| `v` | start / stop recording to `captures/` |
| `h` | hide the bottom bar |
| `?` | key list, in-window |
| `q` / `esc` | quit |

## Themes

`THERMAL` · `IRONBOW` · `NIGHT VISION` · `PREDATOR` · `X-RAY` · `NEON EDGE` ·
`SPECTRUM` · `ICE`

Contrast is equalised over the windowed region only, so the effect stays punchy
as you move the frame around a scene rather than washing out.

## Options

```
--camera IDX|NAME index or name substring; default skips virtual cameras
--list-cameras    show every camera device and exit
--probe           open each real camera in turn, report which deliver frames
--probe-all       probe virtual cameras too (may seize the real webcam)
--width --height  capture size (default 1280x720)
--theme 1-8       theme to start on
--shape MODE      poly | frame | lens | hull   (default poly)
--smooth N        One Euro cutoff scale; lower = steadier, higher = snappier
--feather N       mask edge softness in px; 0 crisp, -1 auto
--hold N          frames to keep the window after losing your hands
--no-mirror       don't flip the image
--no-hud          start with the bottom bar hidden
--selftest        render every theme and shape to PNG; no camera needed
--verbose         show MediaPipe's startup logging
```

## Performance

Measured on an Apple M1 Pro, CPU only, via `./run.sh --selftest`:

- hand inference: **~14 ms/frame** at 720p
- theme rendering: **2–4 ms/frame**

The tracker is not the bottleneck; you should be capture-limited at 30 fps.
Inference cost is independent of capture resolution because MediaPipe rescales
internally.

## Notes for anyone reading the source

- **MediaPipe 1.0 removed the old `mp.solutions.hands` API.** This uses the
  Tasks API (`HandLandmarker`), which needs a `.task` model file — downloaded on
  first run. Tutorials using `mp.solutions` will not work against 1.0.
- **Two sources of terminal noise are suppressed, both narrowly.** MediaPipe
  writes startup chatter to fd 2 and ignores every `GLOG_*` variable, so that fd
  is swallowed during setup only — and replayed if setup fails, so real errors
  are never hidden (`--verbose` keeps it). Separately, macOS virtual-cam plugins
  dump a device inventory to *stdout* from a background thread, so fd 1 runs
  through a line filter that drops only those lines.
- **Themes are applied to the mask's bounding box, not the whole frame**, which
  is both faster and why local contrast tracks the window.
- `--selftest` renders every theme and shape mode to PNG without a camera, and
  benchmarks inference. Useful for checking a change on a machine with no webcam.

## Layout

```
fingerframe.py    the whole program
run.sh / run.bat  launchers; create the venv on first run
requirements.txt  dependencies (camera-name libs are per-platform)
models/           hand_landmarker.task, downloaded on first run
captures/         stills and clips you save
docs/             demo images
themes.png        contact sheet of all eight themes
shapes.png        contact sheet of all four shape modes
```

## License

MIT — see [LICENSE](LICENSE).
