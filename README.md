# Acoustic Imaging Simulator

An event-driven, simulated 64-channel acoustic camera. The imager operates in
device coordinates and knows neither the room nor the source positions. It
receives microphone signals, device geometry, and camera/focus settings.

![Simulator window: heatmap over the air compressor with the 25–35 kHz band selected, and frequency, sensitivity, focus, array and display controls](assets/writeup_figures/ui-acoustic-imager.png)

*Acoustic imaging simulator viewing an air compressor with two simulated
high-frequency faults: a pulsed motor-bearing defect (12–20 kHz, left) and a
continuous hose-coupling air leak (25–40 kHz, right). With the 25–35 kHz band
selected, the heatmap shows only the leak, peaking at 70.0 dB SPL at the
64-microphone array (62–70 dB display range, 2.30 m focus). Below the camera
view is a short user guide. Right panels, top to bottom: frequency spectrum and
band selector, sensitivity range, focus distance, array layout (active
microphones in cyan), and display settings.*

## Install and run

Python 3.10 or later is required. NumPy, SciPy, Pillow, ModernGL, and PySide6
need wheels or compatible builds for your platform and Python version.

```bash
python -m pip install -r requirements.txt
python main.py
```

If `pip` stops with `externally-managed-environment` (Homebrew and some Linux
Pythons do this), add `--user --break-system-packages` to install into your user
site-packages.

For headless use without Qt, install just the core package:

```bash
python -m pip install .
python main.py --preview preview.png
```

`python -m pip install '.[ui]'` installs the desktop extra. When running from
another directory, provide the path to `main.py`, for example
`python /path/to/acoustic_imager/main.py --preview preview.png`; the installed
`acoustic-imager` command also works from any directory.
Use `--seed 42` to choose a repeatable scene/noise seed and `--steps 2` to
advance two blocks before displaying or saving the frame.

Controls:

- Drag to rotate; `WASD` moves horizontally/forward/backward, `Q/E` moves
  vertically, and arrow keys rotate.
- The passband handles select 10–45 kHz. Min dB and Max dB set the shared
  20–70 dB SPL display scale, with a minimum 3 dB gap.
- Focus moves the acoustic scan plane (0.5–5.0 m, default 2.3 m); reflection
  order selects direct sound or first-/second-order image sources (default
  first). Source markers are initially hidden.
- Reset camera restores the original device pose.

## Program flow

1. `main.py` creates an `ImagingSession` and either saves a preview or launches
   the Qt event loop. There is no simulation loop or background worker.
2. The session builds the device array and camera, and creates the room,
   compressor prop, sources, and initial pose in the simulation. The faceplate
   has 64 active microphones from the JSON mask and visual-only dimples.
3. `AcousticEnv.reset()` returns an observation containing microphone signals,
   sample rate, and block start time. Separate `info` contains privileged pose
   and source information for the renderer and tests.
4. The simulator transforms microphone locations into room space and finds
   direct and reflected image-source paths. It applies each path's fractional
   delay, spherical spreading, air absorption, and baffle directivity in the
   FFT domain, then adds microphone tolerances, diffuse ambient noise, and
   self-noise. Sources are seeded sums of sinusoids evaluated at absolute
   sample times: adjacent blocks are continuous, not repetitions of a saved
   burst.
5. Only the microphone signals cross into `AcousticImager.process()`. The
   imager computes Welch cross-spectral matrices, then evaluates cached
   spherical delay-and-sum mean-square pressure maps on a 48 x 64 device-frame
   focus plane, with each scan point at the centre of an equal image cell. Band powers are summed before conversion to dB SPL, using
   20 micropascals as the reference; maps are never normalized to their peaks.
6. The session bilinearly interpolates the signed linear power estimate to
   camera resolution, clips negative estimates to zero, then converts to SPL
   and overlays the heatmap. Cyan
   acoustic markers are found from local maxima of that displayed in-band
   power map; optional orange ground-truth markers are drawn separately. The GUI
   adds a dB SPL colorbar; the headless PNG omits the colorbar.

Min defaults to **62 dB SPL** and Max to **70 dB SPL**, on the same scale for
every passband. Pixels below Min are transparent; values at or above Max use
the top palette color. There is no additional display floor. The colorbar
remains fixed when the passband changes. Up to six cyan peak markers show
levels in dB SPL at the array. They are separated by an estimated main-lobe
width, $0.886\,c/(\bar{f} D)$, where $D$ is the array aperture and $\bar{f}$ is the
power-weighted harmonic-mean frequency of the passband; sidelobes and
reflections can still be detected. "Show source markers" enables
orange ground-truth markers for validation and does not affect detection.
SPL values assume source and microphone sample amplitudes represent pascals;
the simulation is not hardware-calibrated.

Diagonal removal is on by default. It suppresses uncorrelated microphone noise
but can produce negative power estimates away from sources; these are clipped after
interpolation, not interpreted as physical negative pressure power. Very low
Min settings can reveal windowing leakage, microphone noise, and sidelobes
even in bands with no simulated source. A bright color also indicates values
above Max, not necessarily a strong source: increase Max to distinguish them.
The GUI selects the passband on a live frequency-response plot (array-mean
dB SPL spectrum) and Min/Max on a dB axis whose box shows the palette; both
draggable boxes share the `RangeSelector` base, and a Heatmap dropdown picks
Grayscale, Ironbow or Blue-Red. The 20–70 dB selector bounds are practical display choices, not a measured
microphone noise floor or device specification; the imager API does not
apply that floor.

The spectrum plot uses coherent-gain scaling: a bin-centred tone's peak
represents its RMS level, but broadband per-bin levels depend on FFT size and
off-bin tones can read up to 1.4 dB low. The plot has a fixed 20–120 dB SPL
vertical scale, so bins below 20 dB sit on the baseline. For integrated band
power, sum the linear autospectrum bins and apply the inverse Hann equivalent
noise bandwidth returned by `window_power_correction`. The beamformer applies
this correction to each bin before summing its passband. Narrow bands can
exclude window leakage and therefore report less than a tone's full power.

## Signal-processing math

Each 6,720-sample block gives $K = 25$ segments of $N = 512$ samples with hop
$H = 256$ (50% overlap, 187.5 Hz bins). With a symmetric Hann window $w[n]$,
microphone $m$ and segment $k$ have the spectrum

```math
X_{mk}(f) = \frac{\sum_{n=0}^{N-1} w[n]\, p_m[n+kH]\, e^{-j 2\pi f n / f_s}}{\sum_{n=0}^{N-1} w[n]}
```

and the cross-spectral matrix, whose diagonal is then set to zero, is

```math
\mathbf{C}(f) = \frac{1}{K} \sum_{k=0}^{K-1} \mathbf{x}_k(f)\, \mathbf{x}_k(f)^{H}
```

For a scan point $q$ at distance $r_{qm}$ from microphone $m$, the steering
weights are

```math
a_{qm}(f) = u_{qm}\, e^{-j 2\pi f r_{qm} / c}, \qquad
u_{qm} = \frac{1/r_{qm}}{\sqrt{\sum_{\ell=1}^{M} (1/r_{q\ell})^2}}
```

The pressure estimate and band level are

```math
P_q(f) = \frac{s_f\, g}{G_q}\, \mathrm{Re}\left\{ \mathbf{a}_q(f)^{H}\, \mathbf{C}(f)\, \mathbf{a}_q(f) \right\}
```

```math
g = \frac{\left(\sum_n w[n]\right)^2}{N \sum_n w[n]^2} = \frac{2(N-1)}{3N} \approx 0.665, \qquad
G_q = M \left( 1 - \sum_{m=1}^{M} u_{qm}^4 \right)
```

```math
L_q = 10 \log_{10} \frac{\max\left( \sum_f P_q(f),\, 0 \right)}{(20\ \mu\mathrm{Pa})^2}
```

where $M = 64$, and $s_f = 2$ converts to a one-sided spectrum ($s_f = 1$ at DC
and Nyquist). The factor $g$ is the inverse equivalent noise bandwidth of the
window.

$G_q$ undoes the gain lost with the diagonal, including the unequal spherical
amplitudes; it equals $M - 1$ for equal weights and $M$ without diagonal
removal. For a single coherent source at the scan point, the band sum is its
mean-square pressure averaged over the microphones ("dB SPL at array"),
provided the band includes the window's main lobe. The spectrum plot shows
$s_f$ times the mean of $|X_{mk}(f)|^2$ over microphones and segments, without
$g$.

## Data flow

```text
                       Simulation (room, source positions, pose)
                         |                         |
              microphone observation          privileged info
                         |                         |
                         v                         v
Device geometry --> Blind imager             Optical room renderer
                    (CSM + DAS maps)                |
                         |                          |
                         +-----> heatmap blend <----+
                                      |
                                preview / UI
```

In the device frame, +X is image right, +Y is image up, and +Z is the camera
viewing direction. The camera is at the faceplate origin (`Z=0`).
The room is 5 x 4 x 3 m, with the initial device pose at
`(0, -0.95, -1.35)`.

### Recalculation policy

| Action | Work |
| --- | --- |
| Move, rotate, reset camera, or change reflection order | Advance source time by one 0.07 s block, synthesize new microphone signals, recompute CSM, then calculate requested frequency maps. |
| Change focus | Reuse the current CSM, rebuild the scan plane, and clear the spatial map cache. |
| Change passband | Reuse the CSM and cached frequency maps; compute any newly requested bins without changing the color reference. |
| Change dB controls or source markers | Reuse the acoustic map and redraw the display. |
| No interaction | No new source block or acoustic calculation. |

Sound is mathematical only: there is no audible playback. The pose is constant
within each block and changes instantaneously between blocks; Doppler effects
are not modeled. Because processing is synchronous, expensive changes can
briefly block the interface, especially at higher reflection orders.

## Library use

```python
from imager import AcousticImager, PinholeCamera, build_spiral_array

array = build_spiral_array()
camera = PinholeCamera()
imager = AcousticImager(array.active_coords_m, 96_000, camera)
imager.set_focus(2.3)
imager.process(microphone_signals)  # shape: (64, samples), pressure in pascals
map_db_spl = imager.power_map_db(25_000, 35_000)
```

`simulation.AcousticEnv.reset(seed)` and `.step(action)` return `(observation,
info)`. Pass only `observation["mic_signals"]` to the imager; `info` contains
ground truth. `step(None)` advances sound without moving the device; an action
may include `yaw`, `pitch`, and `local_delta`. Environment source positions
are fixed by default.

## Array and scene

This is a generic imager, not a replica of any particular product. The
active microphones are a fixed pattern: [`imager/occupancy_mask.json`](./imager/occupancy_mask.json)
marks which nodes of a 13-arm x 14-node logarithmic-spiral lattice hold a
microphone. The loader rejects any mask that is not binary or does not have
exactly 64 active entries; the other 118 nodes are cosmetic dimples. There is
no randomness.

`NODE_SPACING_M` (3.5 mm) in [`imager/array.py`](./imager/array.py) is the
physical unit of the lattice: the radial distance between consecutive nodes on
an arm. Two spacings (7 mm, about 49 kHz in air) give a nominal lattice
reference wavelength, not a strict aliasing limit, because the active mask is
sparse and irregular; `MicArray.min_resolvable_wavelength_m` and
`max_resolvable_frequency_hz` expose this. The faceplate rectangle is computed
from the node extents plus a margin, so every node fits. The default geometry
has a 107 mm maximum aperture and a 4.10 mm minimum active pitch; the 4 mm
validation is a design constraint, not confirmation of fit for any microphone
package. Run `python imager/array.py` to plot the layout (needs Matplotlib,
which is not listed in the requirements).

The default scene places a pulsed 12–20 kHz motor-bearing source on the left
and a continuous 25–40 kHz hose-coupling noise source on the right. The
compressor placement anchors both sources to identifiable points on the
rendered asset. With the default 62–70 dB SPL display, 10–20 kHz selects the
motor source and 25–35 kHz selects the hose source.

Both sources also reflect off the floor and walls, so expect additional
hotspots and peak markers as you move and rotate the device in 3D. A floor
reflection can be almost as loud as its source: for the hose leak it reads only
about 2–3 dB lower. Increase sensitivity (lower Min) to see more reflections.
This can also reveal sidelobes and leakage; markers are not suppressed relative
to the strongest peak.
The GUI's 10–45 kHz range is a practical imaging range for this geometry and
96 kHz sampling, not a guarantee of equal angular resolution at all frequencies.

### Broadside beam measurements

For the default array, this table uses an ideal plane wave from broadside,
uniform weights and the active microphone coordinates, sampled every 0.025°
from 0° to 75° in a horizontal or vertical cut. Width is the full −3 dB width;
peak sidelobe is the largest response past the first minimum, relative to the
main peak. This irregular mask has sidelobes near −13 dB; Min dB hides these
physical sidelobes. This is not the production beamformer or a device
specification.

| Frequency | Horizontal width | Horizontal sidelobe | Vertical width | Vertical sidelobe |
| --- | ---: | ---: | ---: | ---: |
| 10 kHz | 24.90° | −12.56 dB | 20.71° | −19.13 dB |
| 15 kHz | 16.53° | −12.56 dB | 13.77° | −13.96 dB |
| 20 kHz | 12.38° | −12.56 dB | 10.31° | −13.77 dB |
| 30 kHz | 8.24° | −12.56 dB | 6.87° | −13.77 dB |
| 40 kHz | 6.18° | −12.56 dB | 5.15° | −13.77 dB |
| 45 kHz | 5.49° | −12.56 dB | 4.58° | −13.77 dB |

## Files and responsibilities

| File | Role |
| --- | --- |
| [`main.py`](./main.py) | CLI, seed/step selection, preview, and optional desktop startup. |
| [`session.py`](./session.py) | Connects simulation observations, blind imaging, rendering, and update/cache policy. |
| [`imager/__init__.py`](./imager/__init__.py) | Public device-imaging API. |
| [`imager/array.py`](./imager/array.py) | Fixed spiral geometry from `occupancy_mask.json`, node-spacing unit, validation, and `main()` layout plot. |
| [`imager/camera.py`](./imager/camera.py) | Device-frame pinhole intrinsics and projection. |
| [`imager/grid.py`](./imager/grid.py) | Camera-aligned device-frame scan plane. |
| [`imager/csm.py`](./imager/csm.py) | Welch cross-spectral matrices, one-sided autospectrum, and window power correction. |
| [`imager/beamformer.py`](./imager/beamformer.py) | Blind spherical delay-and-sum pressure maps, absolute SPL, and per-bin map caching. |
| [`simulation/pose.py`](./simulation/pose.py) | Rigid transformations between device and room coordinates. |
| [`simulation/room.py`](./simulation/room.py) | Shoebox bounds and reflected image-source paths. |
| [`simulation/sources.py`](./simulation/sources.py) | Deterministic tones, band-limited noise, and pulsed-burst sources. |
| [`simulation/propagation.py`](./simulation/propagation.py) | FFT-domain fractional path delays, attenuation, optional baffle, diffuse field, and microphone noise. |
| [`simulation/env.py`](./simulation/env.py) | Event-driven observations, time progression, pose limits, and privileged metadata. |
| [`simulation/__init__.py`](./simulation/__init__.py) | Public simulation API. |
| [`rendering/scene.py`](./rendering/scene.py) | Optical room/compressor rendering and optional source markers. |
| [`rendering/compressor.py`](./rendering/compressor.py) | FBX mesh loading, PBR textures, floor, and ModernGL compressor rendering. |
| [`simulation/placement.py`](./simulation/placement.py) | Unit conversion and shared asset-to-room coordinate placement. |
| [`rendering/heatmap.py`](./rendering/heatmap.py) | dB thresholds, heatmap compositing, and colorbar. |
| [`rendering/peaks.py`](./rendering/peaks.py) | Blind in-band peak detection and acoustic marker drawing. |
| [`rendering/faceplate.py`](./rendering/faceplate.py) | 2-D faceplate illustration used in the control panel. |
| [`rendering/__init__.py`](./rendering/__init__.py) | Rendering package marker. |
| [`ui/widgets.py`](./ui/widgets.py) | `RangeSelector` base with the frequency-response passband and dB sensitivity selectors, plus the mouse-driven viewfinder. |
| [`ui/window.py`](./ui/window.py) | PySide6 window, controls, and user-event handling. |
| [`ui/__init__.py`](./ui/__init__.py) | UI package marker; Qt is loaded only when the window is requested. |
| [`imager/occupancy_mask.json`](./imager/occupancy_mask.json) | Which lattice nodes hold an active microphone. |
| [`assets/Compressor/`](./assets/Compressor) | Compressor mesh and textures used by the optical renderer. |
| [`tests/test_physics.py`](./tests/test_physics.py) | Geometry, path phase/reflections, continuity, spectral scaling, and localization checks. |
| [`tests/test_workflow.py`](./tests/test_workflow.py) | Source, dependency boundary, update, rendering, CLI, and UI tests. |
| [`tests/test_peak_markers.py`](./tests/test_peak_markers.py) | Manual SPL mapping, peak detection, and marker independence. |
| [`tests/test_compressor.py`](./tests/test_compressor.py) | Compressor asset, placement, rendering, source, and tolerance checks. |
| [`tests/__init__.py`](./tests/__init__.py) | Enables standard unittest discovery. |
| [`requirements.txt`](./requirements.txt) | Dependencies for the desktop application. |
| [`pyproject.toml`](./pyproject.toml) | Package metadata, core dependencies, optional UI extra, packaged data files, and CLI entry point. |
| [`.gitignore`](./.gitignore) | Excludes local environments, caches, bytecode, and LaTeX build files. |
| [`writeup.tex`](./writeup.tex), [`writeup.pdf`](./writeup.pdf) | Project report source and built PDF; figures are in `assets/writeup_figures/`. |

## Validation

```bash
python -m unittest discover -s tests -t . -v
```

The tests cover geometry, exact fractional phase, reflection paths and a
secondary reflected hotspot, rotated camera localization, passband isolation, continuity, reproducibility,
spectral scaling, diagonal-removal normalization, dependency boundaries, recalculation policy, scan-grid/pixel alignment, headless preview, and optional
offscreen Qt startup.
