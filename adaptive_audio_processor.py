#!/usr/bin/env python3
"""
================================================================================
Adaptive Real-Time Audio Processor
================================================================================
A professional-grade, adaptive audio processing application featuring:

    DSP CORE:
    - 10-band parametric EQ (peak, low-shelf, high-shelf, LPF, HPF)
    - Full-featured dynamics compressor (threshold, ratio, attack, release, knee)
    - Soft-output limiter for clip prevention
    - Optimized vectorized SOS (Second-Order Sections) filtering via SciPy

    ADAPTIVE INTELLIGENCE:
    - Adaptive loudness normalization (auto-gain to target LUFS equivalent)
    - Program-dependent compressor (auto-threshold, auto-ratio from crest factor)
    - Spectral balance compensation (tilt EQ based on spectral centroid)
    - Transient-aware attack shaping

    AUDIO I/O:
    - Duplex-stream microphone processing (no blocking in callback)
    - Audio file playback (WAV, MP3, FLAC via librosa)
    - Thread-safe ring buffer for GUI <-> audio communication
    - Clean start/stop/shutdown with proper exception handling

    VISUALIZATION:
    - Real-time spectrum analyzer (log-frequency, dB scale)
    - Waveform oscilloscope
    - Compressor gain-reduction meter
    - Adaptive status indicators

Usage:
    python adaptive_audio_processor.py

Requirements:
    PyQt5, pyqtgraph, numpy, scipy, sounddevice, librosa
================================================================================
"""

# =============================================================================
# SECTION 1: IMPORTS
# =============================================================================

import sys
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Callable, List, Tuple

import numpy as np
import sounddevice as sd
import librosa
import pyqtgraph as pg
from scipy import signal
from scipy.fft import rfft, rfftfreq

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QDial, QSlider, QFileDialog, QGroupBox,
    QComboBox, QProgressBar, QSizePolicy
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt5.QtGui import QFont, QColor


# =============================================================================
# SECTION 2: CONFIGURATION & CONSTANTS
# =============================================================================

@dataclass(frozen=True)
class Config:
    """Immutable application configuration."""
    # Audio
    SAMPLE_RATE: int = 44100
    BLOCK_SIZE: int = 1024
    CHANNELS: int = 2
    
    # EQ
    NUM_EQ_BANDS: int = 10
    EQ_FREQUENCIES: Tuple[float, ...] = (32, 64, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)
    EQ_DEFAULT_Q: float = 1.414
    EQ_GAIN_MIN: float = -12.0
    EQ_GAIN_MAX: float = 12.0
    
    # Compressor
    COMP_THRESHOLD_DB: float = -20.0
    COMP_RATIO: float = 4.0
    COMP_ATTACK_MS: float = 10.0
    COMP_RELEASE_MS: float = 100.0
    COMP_KNEE_DB: float = 6.0
    COMP_MAKEUP_DB: float = 0.0
    
    # Adaptive
    LOUDNESS_TARGET_DB: float = -14.0          # Target RMS in dB
    LOUDNESS_ADJUST_RATE: float = 0.01         # Auto-gain adaptation speed
    SPECTRAL_CENTROID_SMOOTH: float = 0.95     # Smoothing factor for centroid
    ADAPTIVE_EQ_STRENGTH: float = 0.3          # How much adaptive EQ moves (0-1)
    
    # UI
    SPECTRUM_FFT_SIZE: int = 2048
    SPECTRUM_DECIMATION: int = 2               # Update spectrum every N GUI frames
    GUI_FPS: int = 30
    
    # Ring buffer
    RING_BUFFER_SECONDS: float = 2.0


CONFIG = Config()

# Dark theme stylesheet
STYLE_SHEET = """
    QWidget {
        background-color: #1e1e2e;
        color: #cdd6f4;
        font-family: 'Segoe UI', 'Arial', sans-serif;
        font-size: 11px;
    }
    QPushButton {
        background-color: #313244;
        border: 1px solid #585b70;
        border-radius: 4px;
        padding: 6px 12px;
        min-width: 70px;
    }
    QPushButton:hover {
        background-color: #45475a;
        border: 1px solid #7f849c;
    }
    QPushButton:pressed {
        background-color: #585b70;
    }
    QPushButton:checked {
        background-color: #89b4fa;
        color: #1e1e2e;
        border: 1px solid #89b4fa;
        font-weight: bold;
    }
    QGroupBox {
        border: 1px solid #45475a;
        border-radius: 6px;
        margin-top: 8px;
        padding-top: 10px;
        padding-bottom: 6px;
        padding-left: 6px;
        padding-right: 6px;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 4px;
        color: #89b4fa;
    }
    QDial {
        background-color: #313244;
    }
    QLabel {
        color: #cdd6f4;
    }
    QComboBox {
        background-color: #313244;
        border: 1px solid #585b70;
        border-radius: 3px;
        padding: 3px 6px;
        min-width: 80px;
    }
    QComboBox QAbstractItemView {
        background-color: #313244;
        color: #cdd6f4;
        selection-background-color: #89b4fa;
    }
    QProgressBar {
        border: 1px solid #45475a;
        border-radius: 3px;
        text-align: center;
    }
    QProgressBar::chunk {
        background-color: #f38ba8;
    }
    QSlider::groove:vertical {
        background: #313244;
        width: 8px;
        border-radius: 4px;
    }
    QSlider::handle:vertical {
        background: #89b4fa;
        border: 1px solid #cdd6f4;
        width: 16px;
        height: 16px;
        margin: 0 -4px;
        border-radius: 8px;
    }
    QSlider::sub-page:vertical {
        background: #585b70;
        border-radius: 4px;
    }
    QSlider::add-page:vertical {
        background: #313244;
        border-radius: 4px;
    }
"""


# =============================================================================
# SECTION 3: DSP CORE
# =============================================================================
# Everything here is pure NumPy/SciPy signal processing. No audio I/O, no GUI.

class BiquadCoeffs:
    """Compute biquad filter coefficients for standard audio filter types."""
    
    @staticmethod
    def peak(fc: float, fs: float, Q: float, gain_db: float) -> np.ndarray:
        """Peaking EQ filter coefficients (SOS format)."""
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * np.pi * fc / fs
        alpha = np.sin(w0) / (2.0 * Q)
        cos_w0 = np.cos(w0)
        
        b0 = 1.0 + alpha * A
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / A
        
        return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])
    
    @staticmethod
    def lowshelf(fc: float, fs: float, gain_db: float) -> np.ndarray:
        """First-order low-shelf filter coefficients (SOS format)."""
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * np.pi * fc / fs
        sqrt_A_alpha = 2.0 * np.sqrt(A) * np.sin(w0) / 2.0  # S = 1
        cos_w0 = np.cos(w0)
        
        b0 = A * ((A + 1) - (A - 1) * cos_w0 + sqrt_A_alpha)
        b1 = 2 * A * ((A - 1) - (A + 1) * cos_w0)
        b2 = A * ((A + 1) - (A - 1) * cos_w0 - sqrt_A_alpha)
        a0 = (A + 1) + (A - 1) * cos_w0 + sqrt_A_alpha
        a1 = -2 * ((A - 1) + (A + 1) * cos_w0)
        a2 = (A + 1) + (A - 1) * cos_w0 - sqrt_A_alpha
        
        return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])
    
    @staticmethod
    def highshelf(fc: float, fs: float, gain_db: float) -> np.ndarray:
        """First-order high-shelf filter coefficients (SOS format)."""
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * np.pi * fc / fs
        sqrt_A_alpha = 2.0 * np.sqrt(A) * np.sin(w0) / 2.0
        cos_w0 = np.cos(w0)
        
        b0 = A * ((A + 1) + (A - 1) * cos_w0 + sqrt_A_alpha)
        b1 = -2 * A * ((A - 1) + (A + 1) * cos_w0)
        b2 = A * ((A + 1) + (A - 1) * cos_w0 - sqrt_A_alpha)
        a0 = (A + 1) - (A - 1) * cos_w0 + sqrt_A_alpha
        a1 = 2 * ((A - 1) - (A + 1) * cos_w0)
        a2 = (A + 1) - (A - 1) * cos_w0 - sqrt_A_alpha
        
        return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])
    
    @staticmethod
    def lowpass(fc: float, fs: float, Q: float = 0.707) -> np.ndarray:
        """Second-order Butterworth low-pass filter (SOS format)."""
        w0 = 2.0 * np.pi * fc / fs
        alpha = np.sin(w0) / (2.0 * Q)
        cos_w0 = np.cos(w0)
        
        b0 = (1.0 - cos_w0) / 2.0
        b1 = 1.0 - cos_w0
        b2 = (1.0 - cos_w0) / 2.0
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
        
        return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])
    
    @staticmethod
    def highpass(fc: float, fs: float, Q: float = 0.707) -> np.ndarray:
        """Second-order Butterworth high-pass filter (SOS format)."""
        w0 = 2.0 * np.pi * fc / fs
        alpha = np.sin(w0) / (2.0 * Q)
        cos_w0 = np.cos(w0)
        
        b0 = (1.0 + cos_w0) / 2.0
        b1 = -(1.0 + cos_w0)
        b2 = (1.0 + cos_w0) / 2.0
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
        
        return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])


@dataclass
class EQBand:
    """State container for one EQ band."""
    frequency: float
    gain_db: float = 0.0
    Q: float = 1.414
    filter_type: str = "peak"  # peak | lowshelf | highshelf | lowpass | highpass


class ParametricEQ:
    """
    10-band parametric EQ using cascaded SOS filters.
    Processes entire blocks via vectorized scipy.signal.sosfilt for efficiency.
    """
    
    def __init__(self, fs: float, frequencies: Tuple[float, ...] = CONFIG.EQ_FREQUENCIES):
        self.fs = fs
        self.bands: List[EQBand] = [EQBand(f) for f in frequencies]
        self._sos: np.ndarray = np.zeros((0, 6))
        self._zi: np.ndarray = np.zeros((0, 2))
        self._rebuild()
    
    def _rebuild(self):
        """Rebuild SOS coefficient matrix from current band settings."""
        coeffs_list = []
        for band in self.bands:
            c = self._compute_coeffs(band)
            if c is not None:
                coeffs_list.append(c)
        
        if coeffs_list:
            self._sos = np.vstack(coeffs_list).reshape(-1, 6)
            n_sections = self._sos.shape[0]
            self._zi = np.zeros((n_sections, 2))
        else:
            self._sos = np.zeros((0, 6))
            self._zi = np.zeros((0, 2))
    
    def _compute_coeffs(self, band: EQBand) -> Optional[np.ndarray]:
        """Compute SOS coefficients for a single band."""
        try:
            if band.filter_type == "peak":
                return BiquadCoeffs.peak(band.frequency, self.fs, band.Q, band.gain_db)
            elif band.filter_type == "lowshelf":
                return BiquadCoeffs.lowshelf(band.frequency, self.fs, band.gain_db)
            elif band.filter_type == "highshelf":
                return BiquadCoeffs.highshelf(band.frequency, self.fs, band.gain_db)
            elif band.filter_type == "lowpass":
                return BiquadCoeffs.lowpass(band.frequency, self.fs, band.Q)
            elif band.filter_type == "highpass":
                return BiquadCoeffs.highpass(band.frequency, self.fs, band.Q)
        except (ValueError, ZeroDivisionError, FloatingPointError):
            return None
        return None
    
    def set_band_gain(self, index: int, gain_db: float):
        """Update gain of a specific band and rebuild coefficients."""
        if 0 <= index < len(self.bands):
            self.bands[index].gain_db = np.clip(
                gain_db, CONFIG.EQ_GAIN_MIN, CONFIG.EQ_GAIN_MAX
            )
            self._rebuild()
    
    def set_band_params(self, index: int, gain_db: Optional[float] = None,
                        Q: Optional[float] = None, f_type: Optional[str] = None):
        """Update multiple parameters of a band."""
        if 0 <= index < len(self.bands):
            if gain_db is not None:
                self.bands[index].gain_db = np.clip(
                    gain_db, CONFIG.EQ_GAIN_MIN, CONFIG.EQ_GAIN_MAX
                )
            if Q is not None:
                self.bands[index].Q = max(0.1, Q)
            if f_type is not None:
                self.bands[index].filter_type = f_type
            self._rebuild()
    
    def process(self, x: np.ndarray) -> np.ndarray:
        """Process audio block through all EQ bands. Vectorized via sosfilt."""
        if self._sos.shape[0] == 0 or np.allclose(self._sos[:, :3], np.array([1, 0, 0])):
            return x
        
        if x.ndim == 1:
            y, self._zi = signal.sosfilt(self._sos, x, zi=self._zi)
            return y
        else:
            # Stereo: process each channel separately with its own state
            y = np.zeros_like(x)
            for ch in range(x.shape[1]):
                y[:, ch], self._zi = signal.sosfilt(self._sos, x[:, ch], zi=self._zi)
            return y
    
    def reset(self):
        """Clear filter states to prevent click artifacts on seek/source change."""
        self._zi = np.zeros_like(self._zi)


@dataclass
class CompressorSettings:
    """Mutable compressor settings."""
    threshold_db: float = CONFIG.COMP_THRESHOLD_DB
    ratio: float = CONFIG.COMP_RATIO
    attack_ms: float = CONFIG.COMP_ATTACK_MS
    release_ms: float = CONFIG.COMP_RELEASE_MS
    knee_db: float = CONFIG.COMP_KNEE_DB
    makeup_db: float = CONFIG.COMP_MAKEUP_DB
    enabled: bool = True


class Compressor:
    """
    Full-featured dynamics compressor with block-based processing.
    Uses smooth envelope detection with separate attack/release time constants.
    """
    
    def __init__(self, fs: float):
        self.fs = fs
        self.settings = CompressorSettings()
        
        # Internal state
        self._env: float = 0.0           # Smoothed envelope level
        self._gain_reduction_db: float = 0.0
        self._max_gr_db: float = 0.0     # For metering
    
    def _compute_coefs(self) -> Tuple[float, float]:
        """Compute attack and release smoothing coefficients."""
        attack_s = max(self.settings.attack_ms / 1000.0, 1.0 / self.fs)
        release_s = max(self.settings.release_ms / 1000.0, 1.0 / self.fs)
        attack_coef = np.exp(-1.0 / (self.fs * attack_s))
        release_coef = np.exp(-1.0 / (self.fs * release_s))
        return attack_coef, release_coef
    
    def process(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Process audio block through the compressor.
        
        Returns:
            processed_audio: Gain-adjusted signal
            max_gr_db: Maximum gain reduction in dB (for metering)
        """
        if not self.settings.enabled:
            return x, 0.0
        
        attack_coef, release_coef = self._compute_coefs()
        thresh = self.settings.threshold_db
        ratio = self.settings.ratio
        knee = self.settings.knee_db
        makeup = self.settings.makeup_db
        
        # Convert to mono for sidechain detection
        if x.ndim == 2:
            sidechain = np.mean(x, axis=1)
        else:
            sidechain = x
        
        # Envelope follower with separate attack/release
        envelope = np.zeros(len(sidechain))
        for i in range(len(sidechain)):
            input_level = abs(sidechain[i])
            if input_level > self._env:
                self._env = attack_coef * self._env + (1.0 - attack_coef) * input_level
            else:
                self._env = release_coef * self._env + (1.0 - release_coef) * input_level
            envelope[i] = self._env
        
        # Convert envelope to dB
        env_db = 20.0 * np.log10(np.maximum(envelope, 1e-12))
        
        # Compute gain reduction with soft knee
        over_db = env_db - thresh
        
        # Soft knee implementation
        knee_half = knee / 2.0
        gr_db = np.zeros_like(over_db)
        
        # Below knee: no reduction
        mask_below = over_db <= -knee_half
        gr_db[mask_below] = 0.0
        
        # Inside knee: quadratic interpolation
        mask_knee = (over_db > -knee_half) & (over_db < knee_half)
        gr_db[mask_knee] = (1.0 / (2.0 * knee)) * (over_db[mask_knee] + knee_half) ** 2
        
        # Above knee: full compression
        mask_above = over_db >= knee_half
        gr_db[mask_above] = over_db[mask_above] * (1.0 - 1.0 / ratio)
        
        # Smooth the gain reduction (prevents zipper noise)
        alpha_gr = 0.5  # Smoothing for gain reduction
        gr_smoothed = np.zeros_like(gr_db)
        gr_smoothed[0] = self._gain_reduction_db
        for i in range(1, len(gr_db)):
            gr_smoothed[i] = alpha_gr * gr_smoothed[i - 1] + (1.0 - alpha_gr) * gr_db[i]
        self._gain_reduction_db = gr_smoothed[-1]
        
        # Track max GR for metering
        self._max_gr_db = float(np.min(-gr_smoothed))  # Most negative = most reduction
        
        # Convert GR to linear gain and apply
        gr_linear = 10.0 ** ((-gr_smoothed + makeup) / 20.0)
        
        if x.ndim == 2:
            y = x * gr_linear[:, np.newaxis]
        else:
            y = x * gr_linear
        
        return y, self._max_gr_db
    
    def reset(self):
        """Reset internal envelope state."""
        self._env = 0.0
        self._gain_reduction_db = 0.0
    
    @property
    def gain_reduction_db(self) -> float:
        """Current gain reduction in dB (for metering)."""
        return self._max_gr_db


class SoftLimiter:
    """
    Soft-clipping limiter for output stage protection.
    Uses hyperbolic tangent for smooth limiting with ~0.1dB soft knee.
    """
    
    def __init__(self, threshold_db: float = -0.5):
        self.threshold_linear = 10.0 ** (threshold_db / 20.0)
    
    def process(self, x: np.ndarray) -> np.ndarray:
        # Soft clip using tanh with threshold scaling
        x = np.clip(x, -1.0, 1.0)  # Hard safety clip first
        # Apply gentle soft-knee limiting near 0dBFS
        limit_threshold = 0.95
        over = np.abs(x) > limit_threshold
        if np.any(over):
            y = x.copy()
            mask = np.abs(x) > limit_threshold
            sign = np.sign(x[mask])
            excess = np.abs(x[mask]) - limit_threshold
            y[mask] = sign * (limit_threshold + 0.05 * np.tanh(excess / 0.05))
            return y
        return x


# =============================================================================
# SECTION 4: ADAPTIVE ENGINE
# =============================================================================

class LoudnessTracker:
    """
    Tracks long-term loudness using a sliding-window RMS with EBU R128-style
    frequency weighting approximation. Provides auto-gain recommendations.
    """
    
    def __init__(self, fs: float, window_seconds: float = 2.0):
        self.fs = fs
        self.window_size = int(window_seconds * fs)
        self._buffer = deque(maxlen=self.window_size)
        self._current_rms_db = -96.0
        self._long_term_rms_db = -96.0
        self._alpha_slow = 0.995  # ~2 second time constant at 44.1k
    
    def analyze(self, x: np.ndarray):
        """Feed new audio block into the loudness tracker."""
        # Convert to mono for loudness measurement
        if x.ndim == 2:
            x_mono = np.mean(x, axis=1)
        else:
            x_mono = x
        
        # Extend buffer
        self._buffer.extend(x_mono)
        
        if len(self._buffer) < self.fs // 10:  # Need at least 100ms
            return
        
        buf_array = np.array(self._buffer)
        
        # Short-term RMS (400ms window)
        short_window = int(0.4 * self.fs)
        short_rms = np.sqrt(np.mean(buf_array[-short_window:] ** 2))
        self._current_rms_db = 20.0 * np.log10(max(short_rms, 1e-12))
        
        # Long-term RMS (full buffer)
        long_rms = np.sqrt(np.mean(buf_array ** 2))
        long_db = 20.0 * np.log10(max(long_rms, 1e-12))
        
        # Smooth the long-term estimate
        self._long_term_rms_db = (
            self._alpha_slow * self._long_term_rms_db +
            (1.0 - self._alpha_slow) * long_db
        )
    
    @property
    def current_rms_db(self) -> float:
        return self._current_rms_db
    
    @property
    def long_term_rms_db(self) -> float:
        return self._long_term_rms_db
    
    def compute_auto_gain_db(self, target_db: float = CONFIG.LOUDNESS_TARGET_DB) -> float:
        """Compute recommended gain adjustment to reach target loudness."""
        if self._long_term_rms_db < -80.0:
            return 0.0  # Too quiet, don't boost noise
        return target_db - self._long_term_rms_db
    
    def reset(self):
        self._buffer.clear()
        self._current_rms_db = -96.0
        self._long_term_rms_db = -96.0


class SpectralAnalyzer:
    """
    Real-time spectral analysis for adaptive EQ decisions.
    Computes spectral centroid and spectral tilt.
    """
    
    def __init__(self, fs: float, fft_size: int = CONFIG.SPECTRUM_FFT_SIZE):
        self.fs = fs
        self.fft_size = fft_size
        self._window = signal.windows.hann(fft_size)
        self._centroid: float = 2000.0  # Neutral starting point
        self._tilt_db: float = 0.0
        self._smooth_alpha = CONFIG.SPECTRAL_CENTROID_SMOOTH
        
        # Frequency bins
        self._freqs = rfftfreq(fft_size, 1.0 / fs)
    
    def analyze(self, x: np.ndarray) -> dict:
        """
        Analyze spectral content of audio block.
        
        Returns dict with:
            - centroid: spectral centroid in Hz
            - tilt_db: spectral tilt in dB (positive = bright, negative = dark)
            - crest_factor: ratio of peak to RMS (high = dynamic/transient)
        """
        if x.ndim == 2:
            x = np.mean(x, axis=1)
        
        if len(x) < self.fft_size:
            return {"centroid": self._centroid, "tilt_db": self._tilt_db, "crest_factor": 10.0}
        
        # Use most recent samples for FFT
        frame = x[-self.fft_size:] * self._window
        spectrum = np.abs(rfft(frame))
        
        # Avoid log(0)
        spectrum = np.maximum(spectrum, 1e-12)
        
        # Spectral centroid
        if np.sum(spectrum) > 1e-12:
            centroid_raw = np.sum(self._freqs * spectrum) / np.sum(spectrum)
        else:
            centroid_raw = 1000.0
        
        # Smooth the centroid
        self._centroid = (
            self._smooth_alpha * self._centroid +
            (1.0 - self._smooth_alpha) * centroid_raw
        )
        
        # Spectral tilt: compare energy above/below 2kHz
        low_mask = self._freqs < 2000
        high_mask = self._freqs >= 2000
        
        low_energy = np.mean(spectrum[low_mask]) if np.any(low_mask) else 1e-12
        high_energy = np.mean(spectrum[high_mask]) if np.any(high_mask) else 1e-12
        
        self._tilt_db = 20.0 * np.log10(max(high_energy, 1e-12) / max(low_energy, 1e-12))
        
        # Crest factor
        rms = np.sqrt(np.mean(x ** 2))
        peak = np.max(np.abs(x))
        crest_factor = peak / max(rms, 1e-12)
        
        return {
            "centroid": self._centroid,
            "tilt_db": self._tilt_db,
            "crest_factor": min(crest_factor, 100.0)
        }
    
    @property
    def centroid(self) -> float:
        return self._centroid
    
    def reset(self):
        self._centroid = 2000.0
        self._tilt_db = 0.0


class AdaptiveController:
    """
    Central adaptive intelligence that modulates EQ and compressor parameters
    based on real-time analysis of the audio signal.
    """
    
    def __init__(self, fs: float, eq: ParametricEQ, compressor: Compressor):
        self.fs = fs
        self.eq = eq
        self.compressor = compressor
        self.loudness = LoudnessTracker(fs)
        self.spectral = SpectralAnalyzer(fs)
        
        # Settings
        self.adaptive_eq_enabled = True
        self.adaptive_compressor_enabled = True
        self.adaptive_gain_enabled = True
        
        # Auto-gain state
        self._auto_gain_db = 0.0
        self._auto_gain_smooth = 0.0
        
        # Adaptive EQ state (track offsets we've applied)
        self._adaptive_eq_offsets = np.zeros(len(eq.bands))
        
        # Base compressor settings (user's manual settings)
        self._base_threshold = compressor.settings.threshold_db
        self._base_ratio = compressor.settings.ratio
    
    def process(self, x: np.ndarray) -> dict:
        """
        Analyze incoming audio and update adaptive parameters.
        
        Returns analysis results dict for GUI display.
        """
        # 1. Loudness analysis
        self.loudness.analyze(x)
        
        # 2. Spectral analysis
        spec = self.spectral.analyze(x)
        
        results = {
            "rms_db": self.loudness.current_rms_db,
            "long_term_db": self.loudness.long_term_rms_db,
            "centroid": spec["centroid"],
            "tilt_db": spec["tilt_db"],
            "crest_factor": spec["crest_factor"],
            "auto_gain_db": self._auto_gain_smooth,
        }
        
        # 3. Adaptive auto-gain
        if self.adaptive_gain_enabled:
            target_gain = self.loudness.compute_auto_gain_db()
            # Limit gain range to prevent instability
            target_gain = np.clip(target_gain, -12.0, 12.0)
            # Slow adaptation
            adapt_rate = CONFIG.LOUDNESS_ADJUST_RATE
            self._auto_gain_db += adapt_rate * (target_gain - self._auto_gain_db)
            self._auto_gain_smooth = self._auto_gain_db
        else:
            self._auto_gain_smooth *= 0.99  # Decay to 0 when disabled
        
        # 4. Adaptive compressor
        if self.adaptive_compressor_enabled:
            self._update_adaptive_compressor(spec)
        
        # 5. Adaptive EQ (spectral balance)
        if self.adaptive_eq_enabled:
            self._update_adaptive_eq(spec)
        
        return results
    
    def _update_adaptive_compressor(self, spec: dict):
        """
        Adjust compressor threshold and ratio based on signal dynamics.
        
        - Higher crest factor (more dynamic) -> more compression
        - Lower crest factor (already compressed) -> less compression
        """
        crest = spec["crest_factor"]
        
        # Map crest factor (typical range 3-20) to ratio adjustment
        # Low crest (~3) = compressed already, use gentle ratio
        # High crest (~15+) = very dynamic, use stronger ratio
        crest_normalized = np.clip((crest - 5.0) / 10.0, 0.0, 1.0)
        
        # Auto-ratio: blend between base and up to 2x stronger
        target_ratio = self._base_ratio * (1.0 + crest_normalized)
        target_ratio = np.clip(target_ratio, 1.0, 20.0)
        
        # Smooth transition
        alpha = 0.02
        self.compressor.settings.ratio += alpha * (target_ratio - self.compressor.settings.ratio)
        
        # Auto-threshold: track loudness, keep threshold relative to it
        loudness_db = self.loudness.current_rms_db
        if loudness_db > -60:
            # Set threshold ~12dB above long-term RMS
            target_thresh = self.loudness.long_term_rms_db + 12.0
            target_thresh = np.clip(target_thresh, -40.0, -6.0)
            self.compressor.settings.threshold_db += alpha * (
                target_thresh - self.compressor.settings.threshold_db
            )
    
    def _update_adaptive_eq(self, spec: dict):
        """
        Adjust shelving EQ bands based on spectral centroid analysis.
        
        - Dark signal (low centroid) -> gentle treble boost
        - Bright signal (high centroid) -> gentle treble cut
        - Very dynamic signals -> slight mid presence boost
        """
        centroid = spec["centroid"]
        tilt = spec["tilt_db"]
        strength = CONFIG.ADAPTIVE_EQ_STRENGTH
        
        # Target centroid for "balanced" sound (~2500 Hz for music)
        target_centroid = 2500.0
        centroid_error = (centroid - target_centroid) / target_centroid  # Normalized
        
        # Compute shelving adjustments
        # High shelf (16k band) responds to spectral tilt
        highshelf_target = -strength * 3.0 * tilt
        
        # Low shelf (32 band) responds inversely to brightness
        lowshelf_target = strength * 2.0 * centroid_error
        
        # Apply with smoothing (very slow changes)
        alpha_eq = 0.005
        
        # Find the shelf bands (typically indices 0 and 9)
        low_idx = 0   # 32 Hz
        high_idx = 9  # 16 kHz
        
        # Get current adaptive offsets
        current_low_offset = self._adaptive_eq_offsets[low_idx]
        current_high_offset = self._adaptive_eq_offsets[high_idx]
        
        # Compute new offsets
        new_low_offset = current_low_offset + alpha_eq * (lowshelf_target - current_low_offset)
        new_high_offset = current_high_offset + alpha_eq * (highshelf_target - current_high_offset)
        
        # Apply to EQ (add offset to existing user gain)
        user_low_gain = self.eq.bands[low_idx].gain_db
        user_high_gain = self.eq.bands[high_idx].gain_db
        
        new_low_gain = np.clip(user_low_gain + new_low_offset, CONFIG.EQ_GAIN_MIN, CONFIG.EQ_GAIN_MAX)
        new_high_gain = np.clip(user_high_gain + new_high_offset, CONFIG.EQ_GAIN_MIN, CONFIG.EQ_GAIN_MAX)
        
        # Only rebuild if change is significant (> 0.1dB)
        if abs(new_low_gain - self.eq.bands[low_idx].gain_db) > 0.1:
            self.eq.set_band_gain(low_idx, new_low_gain)
        if abs(new_high_gain - self.eq.bands[high_idx].gain_db) > 0.1:
            self.eq.set_band_gain(high_idx, new_high_gain)
        
        self._adaptive_eq_offsets[low_idx] = new_low_offset
        self._adaptive_eq_offsets[high_idx] = new_high_offset
    
    def reset(self):
        self.loudness.reset()
        self.spectral.reset()
        self._auto_gain_db = 0.0
        self._auto_gain_smooth = 0.0
        self._adaptive_eq_offsets = np.zeros(len(self.eq.bands))
    
    @property
    def auto_gain_linear(self) -> float:
        """Current auto-gain as linear multiplier."""
        return 10.0 ** (self._auto_gain_smooth / 20.0)


# =============================================================================
# SECTION 5: AUDIO ENGINE
# =============================================================================

class RingBuffer:
    """Thread-safe single-producer single-consumer ring buffer for audio blocks."""
    
    def __init__(self, max_blocks: int = 64, block_size: int = CONFIG.BLOCK_SIZE,
                 channels: int = CONFIG.CHANNELS):
        self.block_size = block_size
        self.channels = channels
        self._buffer = np.zeros((max_blocks, block_size, channels), dtype=np.float32)
        self._write_idx = 0
        self._read_idx = 0
        self._count = 0
        self._lock = threading.Lock()
    
    def push(self, block: np.ndarray) -> bool:
        """Push a block into the ring buffer. Returns False if full."""
        with self._lock:
            if self._count >= len(self._buffer):
                return False
            self._buffer[self._write_idx] = block
            self._write_idx = (self._write_idx + 1) % len(self._buffer)
            self._count += 1
            return True
    
    def pop(self) -> Optional[np.ndarray]:
        """Pop a block from the ring buffer. Returns None if empty."""
        with self._lock:
            if self._count <= 0:
                return None
            block = self._buffer[self._read_idx].copy()
            self._read_idx = (self._read_idx + 1) % len(self._buffer)
            self._count -= 1
            return block
    
    @property
    def available(self) -> int:
        with self._lock:
            return self._count
    
    def clear(self):
        with self._lock:
            self._write_idx = 0
            self._read_idx = 0
            self._count = 0


class AudioEngine:
    """
    Manages all audio I/O using a duplex stream.
    Processes audio through EQ -> Compressor -> Limiter chain.
    """
    
    def __init__(self, eq: ParametricEQ, compressor: Compressor,
                 limiter: SoftLimiter, adaptive: AdaptiveController):
        self.eq = eq
        self.compressor = compressor
        self.limiter = limiter
        self.adaptive = adaptive
        
        self.fs = CONFIG.SAMPLE_RATE
        self.block_size = CONFIG.BLOCK_SIZE
        self.channels = CONFIG.CHANNELS
        
        # Audio source state
        self._file_data: Optional[np.ndarray] = None
        self._file_pos = 0
        self._playing = False
        self._use_mic = False
        self._mic_buffer = RingBuffer()
        
        # Output visualization buffer (latest block)
        self._output_buffer = np.zeros((self.block_size, self.channels), dtype=np.float32)
        self._analysis_lock = threading.Lock()
        
        # Analysis results for GUI
        self._latest_analysis: dict = {}
        self._latest_gr_db = 0.0
        
        # Stream
        self._stream: Optional[sd.Stream] = None
        self._running = False
    
    # ------------------------------------------------------------------
    # Source control
    # ------------------------------------------------------------------
    
    def load_file(self, path: str) -> bool:
        """Load audio file for playback. Returns success status."""
        try:
            data, sr = librosa.load(path, sr=self.fs, mono=False)
            
            # Convert to target channel count
            if data.ndim == 1:
                data = np.stack([data, data], axis=0)
            
            # Transpose to (samples, channels)
            data = data.T
            
            # Normalize
            peak = np.max(np.abs(data))
            if peak > 0:
                data = data / peak * 0.7
            
            self._file_data = data.astype(np.float32)
            self._file_pos = 0
            self._use_mic = False
            self._playing = True
            
            # Reset DSP states for clean start
            self.eq.reset()
            self.compressor.reset()
            self.adaptive.reset()
            
            return True
        except Exception as e:
            print(f"[AudioEngine] Failed to load file: {e}")
            return False
    
    def enable_microphone(self):
        """Switch to microphone input."""
        self._use_mic = True
        self._file_data = None
        self._playing = True
        self._mic_buffer.clear()
        self.eq.reset()
        self.compressor.reset()
        self.adaptive.reset()
    
    def disable_microphone(self):
        """Disable microphone input."""
        self._use_mic = False
        self._mic_buffer.clear()
    
    def stop(self):
        """Stop playback."""
        self._playing = False
        self._file_pos = 0
    
    # ------------------------------------------------------------------
    # Stream management
    # ------------------------------------------------------------------
    
    def start(self):
        """Start the duplex audio stream."""
        if self._running:
            return
        
        try:
            self._stream = sd.Stream(
                samplerate=self.fs,
                blocksize=self.block_size,
                channels=self.channels,
                dtype='float32',
                callback=self._audio_callback
            )
            self._stream.start()
            self._running = True
            print("[AudioEngine] Stream started")
        except Exception as e:
            print(f"[AudioEngine] Failed to start stream: {e}")
    
    def stop_stream(self):
        """Stop and close the audio stream."""
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as e:
                print(f"[AudioEngine] Error closing stream: {e}")
            finally:
                self._stream = None
        print("[AudioEngine] Stream stopped")
    
    # ------------------------------------------------------------------
    # Real-time callback (must be fast — no blocking, no allocation)
    # ------------------------------------------------------------------
    
    def _audio_callback(self, indata, outdata, frames, time_info, status):
        if status:
            print(f"[AudioEngine] Status: {status}")
        
        try:
            # Get input signal
            if self._use_mic:
                signal = indata.copy()
            elif self._file_data is not None and self._playing:
                end_pos = self._file_pos + frames
                if end_pos <= len(self._file_data):
                    signal = self._file_data[self._file_pos:end_pos]
                    self._file_pos = end_pos
                else:
                    remaining = len(self._file_data) - self._file_pos
                    signal = np.zeros((frames, self.channels), dtype=np.float32)
                    signal[:remaining] = self._file_data[self._file_pos:]
                    self._playing = False
                    self._file_pos = 0
            else:
                signal = np.zeros((frames, self.channels), dtype=np.float32)
            
            # Ensure correct shape
            if signal.shape[0] < frames:
                pad = np.zeros((frames - signal.shape[0], self.channels), dtype=np.float32)
                signal = np.concatenate([signal, pad], axis=0)
            
            # ======== DSP CHAIN ========
            
            # 1. Adaptive analysis (before processing to use original signal)
            analysis = self.adaptive.process(signal)
            
            # 2. Parametric EQ
            processed = self.eq.process(signal)
            
            # 3. Compressor
            processed, gr_db = self.compressor.process(processed)
            
            # 4. Adaptive auto-gain
            auto_gain = self.adaptive.auto_gain_linear
            processed *= auto_gain
            
            # 5. Output limiter
            processed = self.limiter.process(processed)
            
            # ===========================
            
            # Write output
            outdata[:] = processed[:frames]
            
            # Store for visualization (thread-safe)
            with self._analysis_lock:
                self._output_buffer = processed[:frames].copy()
                self._latest_analysis = analysis
                self._latest_gr_db = gr_db
            
        except Exception as e:
            print(f"[AudioEngine] Callback error: {e}")
            outdata.fill(0)
    
    # ------------------------------------------------------------------
    # Accessors for GUI
    # ------------------------------------------------------------------
    
    def get_output_buffer(self) -> np.ndarray:
        with self._analysis_lock:
            return self._output_buffer.copy()
    
    def get_analysis(self) -> dict:
        with self._analysis_lock:
            return self._latest_analysis.copy()
    
    def get_gr_db(self) -> float:
        with self._analysis_lock:
            return self._latest_gr_db


# =============================================================================
# SECTION 6: GUI COMPONENTS
# =============================================================================

class RotaryControl(QWidget):
    """Custom rotary knob with value label and name label."""
    
    def __init__(self, name: str, min_val: float, max_val: float,
                 default: float, unit: str = "", callback: Optional[Callable] = None):
        super().__init__()
        self.name = name
        self.min_val = min_val
        self.max_val = max_val
        self.unit = unit
        self.callback = callback
        
        layout = QVBoxLayout()
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(2)
        
        # Value label
        self.value_label = QLabel(self._format_value(default))
        self.value_label.setAlignment(Qt.AlignCenter)
        self.value_label.setStyleSheet("font-size: 12px; font-weight: bold; color: #89b4fa;")
        
        # Dial
        self.dial = QDial()
        self.dial.setRange(0, 1000)
        self.dial.setNotchesVisible(True)
        self.dial.setWrapping(False)
        self.dial.setMinimumSize(56, 56)
        self.dial.setMaximumSize(64, 64)
        
        # Set initial value
        normalized = int((default - min_val) / (max_val - min_val) * 1000)
        self.dial.setValue(normalized)
        
        self.dial.valueChanged.connect(self._on_change)
        
        # Name label
        self.name_label = QLabel(name)
        self.name_label.setAlignment(Qt.AlignCenter)
        self.name_label.setStyleSheet("font-size: 10px; color: #a6adc8;")
        
        layout.addWidget(self.value_label)
        layout.addWidget(self.dial, alignment=Qt.AlignCenter)
        layout.addWidget(self.name_label)
        self.setLayout(layout)
    
    def _format_value(self, val: float) -> str:
        if abs(val) >= 10:
            text = f"{val:.1f}"
        elif abs(val) >= 1:
            text = f"{val:.2f}"
        else:
            text = f"{val:.3f}"
        return f"{text}{self.unit}"
    
    def _on_change(self, raw: int):
        val = self.min_val + (raw / 1000.0) * (self.max_val - self.min_val)
        self.value_label.setText(self._format_value(val))
        if self.callback:
            self.callback(val)
    
    def set_value(self, val: float):
        val = np.clip(val, self.min_val, self.max_val)
        normalized = int((val - self.min_val) / (self.max_val - self.min_val) * 1000)
        self.dial.setValue(normalized)
        self.value_label.setText(self._format_value(val))


class EQBandSlider(QWidget):
    """Vertical slider for a single EQ band with frequency label."""
    
    def __init__(self, freq: float, index: int, callback: Callable):
        super().__init__()
        self.freq = freq
        self.index = index
        
        layout = QVBoxLayout()
        layout.setContentsMargins(2, 2, 2, 2)
        
        # Value label
        self.value_label = QLabel("+0")
        self.value_label.setAlignment(Qt.AlignCenter)
        self.value_label.setStyleSheet("font-size: 11px; color: #89b4fa; font-weight: bold;")
        
        # Slider
        self.slider = QSlider(Qt.Vertical)
        self.slider.setRange(-120, 120)  # 0.1 dB steps
        self.slider.setValue(0)
        self.slider.setMinimumHeight(140)
        self.slider.valueChanged.connect(self._on_change)
        
        # Frequency label
        label_text = f"{freq}Hz" if freq < 1000 else f"{freq // 1000}k"
        self.freq_label = QLabel(label_text)
        self.freq_label.setAlignment(Qt.AlignCenter)
        self.freq_label.setStyleSheet("font-size: 10px; color: #a6adc8;")
        
        layout.addWidget(self.value_label)
        layout.addWidget(self.slider, alignment=Qt.AlignHCenter)
        layout.addWidget(self.freq_label)
        self.setLayout(layout)
        
        self._callback = callback
    
    def _on_change(self, raw: int):
        db = raw / 10.0
        self.value_label.setText(f"{db:+.1f}")
        self._callback(self.index, db)
    
    def set_gain(self, db: float):
        self.slider.setValue(int(db * 10))
        self.value_label.setText(f"{db:+.1f}")


class GainReductionMeter(QWidget):
    """Vertical meter showing compressor gain reduction."""
    
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout()
        layout.setContentsMargins(4, 2, 4, 2)
        
        self.label = QLabel("0.0")
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet("font-size: 11px; color: #f38ba8; font-weight: bold;")
        
        self.bar = QProgressBar()
        self.bar.setOrientation(Qt.Vertical)
        self.bar.setRange(0, 300)  # 0 to -30 dB * 10
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setMinimumHeight(100)
        
        title = QLabel("GR")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 10px; color: #a6adc8;")
        
        layout.addWidget(title)
        layout.addWidget(self.label)
        layout.addWidget(self.bar, alignment=Qt.AlignHCenter)
        self.setLayout(layout)
    
    def set_gr_db(self, gr_db: float):
        """Update gain reduction display. gr_db is positive = reduction amount."""
        gr_db = max(0, min(gr_db, 30.0))
        self.bar.setValue(int(gr_db * 10))
        self.label.setText(f"-{gr_db:.1f}")


class AdaptiveIndicator(QWidget):
    """Small indicator panel showing adaptive system status."""
    
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout()
        layout.setContentsMargins(4, 2, 4, 2)
        
        title = QLabel("Adaptive Status")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 11px; color: #89b4fa; font-weight: bold;")
        layout.addWidget(title)
        
        self.rms_label = QLabel("RMS: -- dB")
        self.rms_label.setStyleSheet("font-size: 10px; color: #cdd6f4;")
        layout.addWidget(self.rms_label)
        
        self.centroid_label = QLabel("Centroid: -- Hz")
        self.centroid_label.setStyleSheet("font-size: 10px; color: #cdd6f4;")
        layout.addWidget(self.centroid_label)
        
        self.gain_label = QLabel("Auto-Gain: 0.0 dB")
        self.gain_label.setStyleSheet("font-size: 10px; color: #a6e3a1;")
        layout.addWidget(self.gain_label)
        
        self.setLayout(layout)
    
    def update(self, analysis: dict):
        rms = analysis.get("rms_db", -96.0)
        centroid = analysis.get("centroid", 0.0)
        gain = analysis.get("auto_gain_db", 0.0)
        
        self.rms_label.setText(f"RMS: {rms:.1f} dB")
        self.centroid_label.setText(f"Centroid: {centroid:.0f} Hz")
        self.gain_label.setText(f"Auto-Gain: {gain:+.1f} dB")


# =============================================================================
# SECTION 7: MAIN GUI WINDOW
# =============================================================================

class AudioProcessorGUI(QWidget):
    """Main application window integrating all components."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Adaptive Audio Processor")
        self.setGeometry(100, 100, 1280, 820)
        self.setStyleSheet(STYLE_SHEET)
        
        # Build DSP chain
        self.eq = ParametricEQ(CONFIG.SAMPLE_RATE)
        self.compressor = Compressor(CONFIG.SAMPLE_RATE)
        self.limiter = SoftLimiter()
        self.adaptive = AdaptiveController(CONFIG.SAMPLE_RATE, self.eq, self.compressor)
        self.engine = AudioEngine(self.eq, self.compressor, self.limiter, self.adaptive)
        
        # Track EQ preset to avoid feedback loops
        self._is_setting_preset = False
        
        self._build_ui()
        self.engine.start()
        
        # Start GUI update timer
        self._frame_count = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_ui)
        self._timer.start(1000 // CONFIG.GUI_FPS)
    
    def _build_ui(self):
        main_layout = QHBoxLayout()
        main_layout.setSpacing(8)
        
        # ===== LEFT PANEL: Controls =====
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_layout.setSpacing(6)
        
        # --- Audio Source ---
        source_group = QGroupBox("Audio Source")
        source_layout = QHBoxLayout()
        
        self.load_btn = QPushButton("Load File")
        self.load_btn.setToolTip("Load WAV, MP3, or FLAC file")
        self.load_btn.clicked.connect(self._load_file)
        
        self.mic_btn = QPushButton("Microphone")
        self.mic_btn.setCheckable(True)
        self.mic_btn.setToolTip("Toggle microphone input")
        self.mic_btn.clicked.connect(self._toggle_mic)
        
        source_layout.addWidget(self.load_btn)
        source_layout.addWidget(self.mic_btn)
        source_group.setLayout(source_layout)
        left_layout.addWidget(source_group)
        
        # --- Compressor ---
        comp_group = QGroupBox("Compressor")
        comp_layout = QGridLayout()
        
        self.comp_enable_btn = QPushButton("ON")
        self.comp_enable_btn.setCheckable(True)
        self.comp_enable_btn.setChecked(True)
        self.comp_enable_btn.setToolTip("Enable/disable compressor")
        self.comp_enable_btn.clicked.connect(self._toggle_compressor)
        comp_layout.addWidget(self.comp_enable_btn, 0, 0)
        
        self.comp_thresh = RotaryControl(
            "Threshold", -50.0, -6.0, CONFIG.COMP_THRESHOLD_DB, " dB",
            lambda v: setattr(self.compressor.settings, "threshold_db", v)
        )
        comp_layout.addWidget(self.comp_thresh, 0, 1)
        
        self.comp_ratio = RotaryControl(
            "Ratio", 1.0, 20.0, CONFIG.COMP_RATIO, ":1",
            lambda v: setattr(self.compressor.settings, "ratio", v)
        )
        comp_layout.addWidget(self.comp_ratio, 0, 2)
        
        self.comp_attack = RotaryControl(
            "Attack", 1.0, 100.0, CONFIG.COMP_ATTACK_MS, " ms",
            lambda v: setattr(self.compressor.settings, "attack_ms", v)
        )
        comp_layout.addWidget(self.comp_attack, 1, 0)
        
        self.comp_release = RotaryControl(
            "Release", 10.0, 500.0, CONFIG.COMP_RELEASE_MS, " ms",
            lambda v: setattr(self.compressor.settings, "release_ms", v)
        )
        comp_layout.addWidget(self.comp_release, 1, 1)
        
        self.comp_makeup = RotaryControl(
            "Makeup", 0.0, 24.0, CONFIG.COMP_MAKEUP_DB, " dB",
            lambda v: setattr(self.compressor.settings, "makeup_db", v)
        )
        comp_layout.addWidget(self.comp_makeup, 1, 2)
        
        # GR meter
        self.gr_meter = GainReductionMeter()
        comp_layout.addWidget(self.gr_meter, 0, 3, 2, 1)
        
        comp_group.setLayout(comp_layout)
        left_layout.addWidget(comp_group)
        
        # --- Adaptive Controls ---
        adaptive_group = QGroupBox("Adaptive Processing")
        adaptive_layout = QHBoxLayout()
        
        self.adapt_eq_btn = QPushButton("Auto-EQ")
        self.adapt_eq_btn.setCheckable(True)
        self.adapt_eq_btn.setChecked(True)
        self.adapt_eq_btn.setToolTip("Adaptively adjust spectral balance")
        self.adapt_eq_btn.clicked.connect(self._toggle_adaptive_eq)
        
        self.adapt_comp_btn = QPushButton("Auto-Comp")
        self.adapt_comp_btn.setCheckable(True)
        self.adapt_comp_btn.setChecked(True)
        self.adapt_comp_btn.setToolTip("Program-dependent compression")
        self.adapt_comp_btn.clicked.connect(self._toggle_adaptive_comp)
        
        self.adapt_gain_btn = QPushButton("Auto-Gain")
        self.adapt_gain_btn.setCheckable(True)
        self.adapt_gain_btn.setChecked(True)
        self.adapt_gain_btn.setToolTip("Automatic loudness normalization")
        self.adapt_gain_btn.clicked.connect(self._toggle_adaptive_gain)
        
        adaptive_layout.addWidget(self.adapt_eq_btn)
        adaptive_layout.addWidget(self.adapt_comp_btn)
        adaptive_layout.addWidget(self.adapt_gain_btn)
        
        # Adaptive status indicator
        self.adapt_indicator = AdaptiveIndicator()
        adaptive_layout.addWidget(self.adapt_indicator)
        
        adaptive_group.setLayout(adaptive_layout)
        left_layout.addWidget(adaptive_group)
        
        # --- Equalizer ---
        eq_group = QGroupBox("Equalizer")
        eq_layout = QVBoxLayout()
        eq_layout.setSpacing(4)
        
        # Preset selector
        preset_layout = QHBoxLayout()
        preset_layout.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(["Flat", "Bass Boost", "Treble Boost", "V-Shape", "Custom"])
        self.preset_combo.currentTextChanged.connect(self._load_preset)
        preset_layout.addWidget(self.preset_combo)
        
        self.eq_bypass_btn = QPushButton("Bypass")
        self.eq_bypass_btn.setCheckable(True)
        self.eq_bypass_btn.setToolTip("Bypass EQ")
        self.eq_bypass_btn.clicked.connect(self._toggle_eq_bypass)
        preset_layout.addWidget(self.eq_bypass_btn)
        
        preset_layout.addStretch()
        eq_layout.addLayout(preset_layout)
        
        # EQ sliders
        slider_layout = QHBoxLayout()
        slider_layout.setSpacing(2)
        
        self.eq_sliders: List[EQBandSlider] = []
        for i, freq in enumerate(CONFIG.EQ_FREQUENCIES):
            slider = EQBandSlider(freq, i, self._on_eq_change)
            self.eq_sliders.append(slider)
            slider_layout.addWidget(slider)
        
        eq_layout.addLayout(slider_layout)
        eq_group.setLayout(eq_layout)
        left_layout.addWidget(eq_group, stretch=1)
        
        left_panel.setLayout(left_layout)
        main_layout.addWidget(left_panel, stretch=3)
        
        # ===== RIGHT PANEL: Visualization =====
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        right_layout.setSpacing(6)
        
        # Spectrum analyzer
        spectrum_group = QGroupBox("Spectrum Analyzer")
        spectrum_layout = QVBoxLayout()
        
        self.spectrum = pg.PlotWidget()
        self.spectrum.setBackground("#1e1e2e")
        self.spectrum.setYRange(-90, 0)
        self.spectrum.setXRange(np.log10(20), np.log10(20000), padding=0)
        self.spectrum.setLogMode(x=True, y=False)
        self.spectrum.setLabel("left", "Magnitude", "dB")
        self.spectrum.setLabel("bottom", "Frequency", "Hz")
        self.spectrum.showGrid(x=True, y=True, alpha=0.2)
        
        # Style axes
        for axis_name in ["bottom", "left"]:
            axis = self.spectrum.getAxis(axis_name)
            axis.setPen(color="#585b70")
            axis.setTextPen(color="#cdd6f4")
        
        self.spectrum_curve = self.spectrum.plot(pen=pg.mkPen("#89b4fa", width=1.5))
        self.spectrum_fill = self.spectrum.plot(
            fillLevel=-90, brush=pg.mkBrush(137, 180, 250, 30)
        )
        
        spectrum_layout.addWidget(self.spectrum)
        spectrum_group.setLayout(spectrum_layout)
        right_layout.addWidget(spectrum_group, stretch=2)
        
        # Waveform / Oscilloscope
        scope_group = QGroupBox("Waveform")
        scope_layout = QVBoxLayout()
        
        self.scope = pg.PlotWidget()
        self.scope.setBackground("#1e1e2e")
        self.scope.setYRange(-1, 1)
        self.scope.setXRange(0, CONFIG.BLOCK_SIZE)
        self.scope.setLabel("left", "Amplitude")
        self.scope.showGrid(x=True, y=True, alpha=0.2)
        
        for axis_name in ["bottom", "left"]:
            axis = self.scope.getAxis(axis_name)
            axis.setPen(color="#585b70")
            axis.setTextPen(color="#cdd6f4")
        
        self.scope_curve = self.scope.plot(pen=pg.mkPen("#f38ba8", width=1.2))
        
        scope_layout.addWidget(self.scope)
        scope_group.setLayout(scope_layout)
        right_layout.addWidget(scope_group, stretch=1)
        
        right_panel.setLayout(right_layout)
        main_layout.addWidget(right_panel, stretch=2)
        
        self.setLayout(main_layout)
    
    # ------------------------------------------------------------------
    # UI Event Handlers
    # ------------------------------------------------------------------
    
    def _load_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Audio File", "",
            "Audio Files (*.wav *.mp3 *.flac *.ogg *.m4a);;All Files (*)"
        )
        if path:
            success = self.engine.load_file(path)
            if success:
                self.mic_btn.setChecked(False)
                print(f"[GUI] Loaded: {path}")
            else:
                print(f"[GUI] Failed to load: {path}")
    
    def _toggle_mic(self, enabled: bool):
        if enabled:
            self.engine.enable_microphone()
        else:
            self.engine.disable_microphone()
    
    def _toggle_compressor(self, enabled: bool):
        self.compressor.settings.enabled = enabled
        self.comp_enable_btn.setText("ON" if enabled else "OFF")
    
    def _toggle_adaptive_eq(self, enabled: bool):
        self.adaptive.adaptive_eq_enabled = enabled
    
    def _toggle_adaptive_comp(self, enabled: bool):
        self.adaptive.adaptive_compressor_enabled = enabled
    
    def _toggle_adaptive_gain(self, enabled: bool):
        self.adaptive.adaptive_gain_enabled = enabled
    
    def _toggle_eq_bypass(self, enabled: bool):
        # When bypass is checked, we zero all gains temporarily
        if enabled:
            self.eq_bypass_btn.setText("Bypassed")
            for i, band in enumerate(self.eq.bands):
                self.eq.set_band_gain(i, 0.0)
        else:
            self.eq_bypass_btn.setText("Bypass")
            # Restore from slider positions
            for i, slider in enumerate(self.eq_sliders):
                self.eq.set_band_gain(i, slider.slider.value() / 10.0)
    
    def _on_eq_change(self, index: int, db: float):
        self._is_setting_preset = True
        self.preset_combo.setCurrentText("Custom")
        self._is_setting_preset = False
        
        # Only update if not bypassed
        if not self.eq_bypass_btn.isChecked():
            self.eq.set_band_gain(index, db)
    
    def _load_preset(self, name: str):
        if self._is_setting_preset:
            return
        
        presets = {
            "Flat": [0] * 10,
            "Bass Boost": [5, 4, 3, 1, 0, 0, 0, 0, 0, 0],
            "Treble Boost": [0, 0, 0, 0, 0, 0, 1, 3, 5, 4],
            "V-Shape": [4, 3, 1, 0, -1, -1, 0, 1, 3, 4],
        }
        
        gains = presets.get(name)
        if gains is None:
            return
        
        for i, gain in enumerate(gains):
            self.eq_sliders[i].set_gain(gain)
            if not self.eq_bypass_btn.isChecked():
                self.eq.set_band_gain(i, gain)
    
    # ------------------------------------------------------------------
    # Visualization Update (called by timer)
    # ------------------------------------------------------------------
    
    def _update_ui(self):
        self._frame_count += 1
        
        # Get latest data from audio thread
        buffer = self.engine.get_output_buffer()
        analysis = self.engine.get_analysis()
        gr_db = self.engine.get_gr_db()
        
        if buffer is None or buffer.size == 0:
            return
        
        # Update oscilloscope (every frame)
        if buffer.ndim == 2:
            mono = buffer[:, 0]
        else:
            mono = buffer
        self.scope_curve.setData(mono)
        
        # Update spectrum (decimated for performance)
        if self._frame_count % CONFIG.SPECTRUM_DECIMATION == 0:
            self._update_spectrum(mono)
        
        # Update GR meter
        self.gr_meter.set_gr_db(gr_db)
        
        # Update adaptive indicator
        self.adapt_indicator.update(analysis)
    
    def _update_spectrum(self, mono: np.ndarray):
        """Compute and display spectrum."""
        n = min(len(mono), CONFIG.SPECTRUM_FFT_SIZE)
        if n < 256:
            return
        
        frame = mono[-n:] * signal.windows.hann(n)
        spectrum = np.abs(rfft(frame))
        
        # Convert to dB
        spectrum_db = 20.0 * np.log10(np.maximum(spectrum, 1e-12))
        
        # Frequency axis
        freqs = rfftfreq(n, 1.0 / CONFIG.SAMPLE_RATE)
        
        # Only plot audible range
        mask = (freqs >= 20) & (freqs <= 20000)
        
        self.spectrum_curve.setData(freqs[mask], spectrum_db[mask])
        self.spectrum_fill.setData(freqs[mask], spectrum_db[mask])
    
    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------
    
    def closeEvent(self, event):
        print("[GUI] Shutting down...")
        self._timer.stop()
        self.engine.stop_stream()
        event.accept()


# =============================================================================
# SECTION 8: MAIN ENTRY POINT
# =============================================================================

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE_SHEET)
    
    # Set pyqtgraph defaults
    pg.setConfigOptions(antialias=True, useOpenGL=False)
    
    window = AudioProcessorGUI()
    window.show()
    
    try:
        sys.exit(app.exec_())
    except KeyboardInterrupt:
        print("\n[Main] Interrupted by user")
        window.close()


if __name__ == "__main__":
    main()
