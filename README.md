# FINGERFRAME

Make a shape with your fingers in front of the webcam. Whatever is inside it
turns into a thermal camera.

| | | |
|---|---|---|
| ![](docs/effect-1.jpg) | ![](docs/effect-2.jpg) | ![](docs/effect-3.jpg) |

*Reference frames from the video this recreates.*

## Run it

**macOS / Linux** — paste this into a terminal:

```bash
git clone https://github.com/wakeupbrk/fingerframe.git && cd fingerframe && ./run.sh
```

**Windows** — paste this into a terminal:

```bat
git clone https://github.com/wakeupbrk/fingerframe.git && cd fingerframe && run.bat
```

That's it. The first run sets everything up by itself — Python environment,
libraries, and the hand-tracking model. Later runs start immediately.

You need **Python** and **git** installed. Nothing else.

Then hold up two hands and make a shape with your fingers.

## Keys

| Key | |
|---|---|
| `n` `p` | next / previous filter |
| `1`–`8` | pick a filter |
| **`r`** | **auto-cycle the filters** |
| `0` | show a picture instead (drop images in `assets/`) |
| `c` | **pick your camera** — phone, webcam, anything |
| `m` | shape: fingertips → frame → circle → hand outline |
| `f` | freeze the shape in place |
| `i` | invert — filter everything *outside* the shape |
| `s` | save a photo · `v` record video |
| `?` | show all keys · `q` quit |

## Filters

`THERMAL` · `IRONBOW` · `NIGHT VISION` · `PREDATOR` · `X-RAY` · `NEON EDGE` ·
`SPECTRUM` · `ICE`

![](themes.png)

## Using your phone as the camera

Press **`c`** and pick it from the list. That's the only place to choose —
macOS has no system-wide camera setting, so every app picks its own.

For an iPhone: same Apple ID, Wi-Fi and Bluetooth on, phone locked and propped
up nearby. It appears in the list as *iPhone Camera*. Press `r` inside the
picker to rescan if it isn't there yet.

## If the camera doesn't work

```bash
./run.sh --probe
```

That tests each camera and tells you which ones work. Usually the fix is
quitting whatever else has the camera — OBS, ManyCam, Snap Camera, Zoom — or
allowing camera access for your terminal in your system privacy settings.

<details>
<summary>Shape modes</summary>

![](shapes.png)

Press `m` to cycle:

- **fingertips** (default) — connects your extended fingertips. Curled fingers
  are ignored, so the shape doesn't collapse when you half-close your hand.
- **frame** — two hands making "L"s, like a director's viewfinder.
- **circle** — one hand, pinch to resize.
- **hand outline** — the silhouette of your hand becomes the window.

</details>

<details>
<summary>Options</summary>

```
--camera IDX|NAME  pick a camera by number or name, e.g. --camera iphone
--list-cameras     list cameras and exit
--probe            test which cameras actually work
--width --height   capture size (default 1920x1080)
--theme 1-8        filter to start on
--shape MODE       poly | frame | lens | hull
--smooth N         tracking: lower = steadier, higher = snappier
--feather N        soften the shape edge, in pixels
--photo PATH       extra image for photo mode
--selftest         render everything to PNG without a camera
```

</details>

<details>
<summary>How it works</summary>

MediaPipe tracks 21 points per hand. The extended fingertips become the corners
of a polygon, that polygon becomes a mask, and the filter is applied only inside
it — on the mask's bounding box, so cost scales with the shape, not the frame.

**Denoising happens across time, not within a frame.** Sensor noise is
independent frame to frame but the scene is not, so averaging successive frames
removes grain that no spatial filter can touch without destroying real detail.
Measured against a clean reference, a bilateral filter scored *worse* than the
untouched noisy frame; temporal averaging came out 2.7× cleaner. The blend rate
rises where the picture changes, so moving subjects stay sharp and leave no
trail — and the motion test needs a deadzone, or the noise itself reads as
motion and the whole thing stops working.

**Black and white points are held steady over time.** Recomputing them per
frame is what makes colours crawl and pulse, because the histogram inside a
moving shape changes constantly. Easing the endpoints instead cut frame-to-frame
colour instability by 3.2×.

Hand landmarks are filtered with a [One Euro
filter](https://gery.casiez.net/1euro/), which filters hard while your hand is
still and barely at all while it moves — 0.32 px jitter versus 0.44 px, at a
third of the lag of a plain moving average. Each hand keeps its own filter,
matched by nearest centroid rather than MediaPipe's left/right label, which
flips often enough to visibly swap them.

Palettes are traced from real thermal-camera output. The mid-tones are what
sell them: a black-to-white ramp tinted orange reads as a colour filter, while
the purple → magenta → amber transit through the middle is what makes ironbow
look like an actual sensor.

On an M1 Pro: ~14 ms hand tracking, 3–8 ms per filter, CPU only. Nothing is
uploaded anywhere; it all runs locally.

</details>

## License

MIT — see [LICENSE](LICENSE).
