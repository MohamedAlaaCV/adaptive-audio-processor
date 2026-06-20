# Adaptive Real-Time Audio Processor

A real-time desktop audio processing application with a 10-band parametric EQ, a full-featured dynamics compressor, and an adaptive engine that automatically rides gain, EQ tilt, and compression in response to the incoming signal. Built with PyQt5, pyqtgraph, NumPy, and SciPy.

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![PyQt5](https://img.shields.io/badge/GUI-PyQt5-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

## Features

### DSP Core
- **10-band parametric EQ** — peak, low-shelf, high-shelf, low-pass, and high-pass filters, computed as cascaded Second-Order Sections (SOS) and processed with vectorized `scipy.signal.sosfilt`
- **Dynamics compressor** — threshold, ratio, attack, release, soft knee, and makeup gain, with a smoothed envelope follower to avoid zipper noise
- **Soft-knee output limiter** — `tanh`-based soft clipping to prevent harsh digital clipping near 0 dBFS

### Adaptive Intelligence
- **Adaptive loudness normalization** — tracks long-term RMS and automatically applies gain to reach a target loudness
- **Program-dependent compression** — automatically adjusts threshold and ratio based on the signal's crest factor (more dynamic material gets more compression)
- **Spectral balance compensation** — analyzes spectral centroid and tilt, then nudges the low- and high-shelf bands to keep tonal balance consistent
- Each adaptive system (Auto-EQ, Auto-Comp, Auto-Gain) can be toggled independently from the UI

### Audio I/O
- **Microphone processing** via a non-blocking duplex `sounddevice` stream
- **File playback** for WAV, MP3, FLAC, OGG, and M4A (via `librosa`)
- **Thread-safe ring buffer** for passing audio between the real-time callback and the GUI
- Clean start/stop/shutdown handling with DSP state resets on source change (no clicks/pops)

### Visualization
- Real-time log-frequency spectrum analyzer
- Waveform oscilloscope
- Compressor gain-reduction meter
- Live adaptive status panel (RMS, spectral centroid, applied auto-gain)

## Screenshot

> _Add a screenshot of the application here, e.g. `docs/screenshot.png`_

## Requirements

- Python 3.8+
- [PyQt5](https://pypi.org/project/PyQt5/)
- [pyqtgraph](https://pypi.org/project/pyqtgraph/)
- [numpy](https://pypi.org/project/numpy/)
- [scipy](https://pypi.org/project/scipy/)
- [sounddevice](https://pypi.org/project/sounddevice/)
- [librosa](https://pypi.org/project/librosa/)

A working audio backend is also required for `sounddevice` (e.g. PortAudio, usually bundled with the `sounddevice` wheel).

## Installation

```bash
git clone https://github.com/MohamedAlaaCV/adaptive-audio-processor.git
cd adaptive-audio-processor
pip install -r requirements.txt
```

If you don't have a `requirements.txt` yet, create one with:

```bash
echo "PyQt5
pyqtgraph
numpy
scipy
sounddevice
librosa" > requirements.txt
```

## Usage

```bash
python adaptive_audio_processor.py
```

1. Click **Load File** to play a local WAV/MP3/FLAC/OGG/M4A file, or click **Microphone** to process live input.
2. Adjust the EQ sliders or pick a preset (Flat, Bass Boost, Treble Boost, V-Shape) in the **Equalizer** panel.
3. Tune the compressor's threshold, ratio, attack, release, and makeup gain with the rotary controls.
4. Toggle **Auto-EQ**, **Auto-Comp**, and **Auto-Gain** in the **Adaptive Processing** panel to let the engine adapt to the program material in real time.
5. Watch the spectrum analyzer, oscilloscope, and gain-reduction meter update live on the right-hand panel.

## How the Adaptive Engine Works

| System | Signal it tracks | What it adjusts |
|---|---|---|
| Auto-Gain | Long-term RMS loudness | Output gain, toward a target loudness level |
| Auto-Comp | Crest factor (peak-to-RMS ratio) | Compressor threshold and ratio |
| Auto-EQ | Spectral centroid & tilt | Low-shelf (32 Hz) and high-shelf (16 kHz) gain |

All adaptive adjustments are smoothed with slow time constants and layered on top of (not overriding) your manual settings, so you keep full creative control while the engine compensates for changes in the source material.

## Project Structure

The application lives in a single file, organized into clearly delimited sections:

```
adaptive_audio_processor.py
├── SECTION 1: Imports
├── SECTION 2: Configuration & Constants     (Config dataclass, dark theme stylesheet)
├── SECTION 3: DSP Core                      (BiquadCoeffs, ParametricEQ, Compressor, SoftLimiter)
├── SECTION 4: Adaptive Engine               (LoudnessTracker, SpectralAnalyzer, AdaptiveController)
├── SECTION 5: Audio Engine                  (RingBuffer, AudioEngine + duplex stream callback)
├── SECTION 6: GUI Components                (RotaryControl, EQBandSlider, GainReductionMeter, AdaptiveIndicator)
├── SECTION 7: Main GUI Window               (AudioProcessorGUI)
└── SECTION 8: Main Entry Point
```

## Configuration

Default behavior (sample rate, EQ band frequencies, compressor defaults, adaptive targets, etc.) is controlled by the immutable `Config` dataclass near the top of the file. Notable defaults:

| Setting | Default |
|---|---|
| Sample rate | 44,100 Hz |
| Block size | 1024 samples |
| EQ bands | 32, 64, 125, 250, 500, 1000, 2000, 4000, 8000, 16000 Hz |
| Compressor threshold / ratio | -20 dB / 4:1 |
| Loudness target | -14 dB (RMS) |
| GUI refresh rate | 30 FPS |

## Author

**Mohamed Alaa** — Telecommunications Engineering student | Computer Vision · AI · Signal Processing
[github.com/MohamedAlaaCV](https://github.com/MohamedAlaaCV)

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.

## Contributing

Issues and pull requests are welcome. If you're adding a new DSP feature, please keep the DSP core (Section 3/4) free of any GUI or I/O dependencies so it stays testable in isolation.
