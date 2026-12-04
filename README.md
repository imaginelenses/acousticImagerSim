# Virtual Acoustic Imager - Phase 1

Physics-based 64-channel virtual acoustic camera for Apple Silicon. The beamformer
only receives simulated microphone signals and the array geometry; it never receives
ground-truth source positions.

## Coordinate system

The imager uses a right-handed camera frame:

- `+X`: image right
- `+Y`: image up
- `+Z`: camera viewing direction

The 91 x 87 mm faceplate lies at local `Z=0`, with the pinhole camera at the origin.
The room is 5 x 4 x 3 m. The camera starts at `(0, 0, -1.25)` looking along `+Z`.

## Install

Python 3.11 or 3.12 on macOS ARM64 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open3D wheels are used for 3D inspection. The signal-processing core and headless
preview remain functional if Open3D is unavailable.

## Run

Interactive desktop view:

```bash
python app.py
```

Headless preview (useful before UI dependencies are installed):

```bash
python app.py --preview preview.png
```

Controls:

- Drag the view to pan/tilt.
- `WASD` translates, `Q/E` moves vertically, arrow keys rotate.
- Frequency sliders change the cached FFT-bin aggregation only.
- dB controls recolor the current map and do not rerun audio synthesis.
- Source markers start hidden for blind inspection.

## Validation

```bash
python tests/verify_phase1.py
```

The verification script checks exact 64/40 geometry counts, the 74-76 mm aperture,
fractional-delay phase, image sources, free-field projection tracking for rotated
cameras, independent low/high source selection, and cached display recoloring.

## Modules

- `array_geometry.py`: 104-node deterministic spiral, 64-port occupancy, and
  Open3D faceplate model.
- `acoustic_sim.py`: shoebox ISM paths and continuous-delay frequency-domain
  microphone synthesis.
- `beamformer.py`: Welch cross-spectral matrices, spherical steering vectors, and
  cached per-bin camera-plane DAS maps.
- `scene_renderer.py`: CPU pinhole room preview, heatmap compositing, and Open3D
  room inspection.
- `app.py`: PySide6 control surface and UI-independent controller.
