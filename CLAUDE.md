# AudioEngine - Sleep Sound Generator

## Overview

AudioEngine is a professional-grade noise generation application that creates high-quality white, pink, and brown noise audio files. Originally designed to help babies sleep, the application is equally effective for adults seeking relaxation, focus, or sleep assistance.

The application consists of two main components:
1. **Core Audio Engine** (`app.py`) - A sophisticated DSP-based noise generator
2. **Web Interface** (`web_app.py` + `templates/index.html`) - A Flask-based web application with real-time progress tracking

## Target Audience

- **Infants**: Soothing sounds that help babies fall asleep and stay asleep
- **Adults**: Focus sounds for work, meditation, relaxation, or sleep aid
- **Content Creators**: Generate royalty-free ambient audio for YouTube, podcasts, or apps

## Noise Types

### White Noise
- Equal intensity across all frequencies
- Classic "static" sound
- Processing depends on the selected **sound profile** (white noise only):
  - **Standard** (default): "deep but not muffled" house sound — high-shelf roll-off starting in the 1–3kHz region with a gentle low-pass taper (content retained up to ~8–10kHz for adults; deeper/warmer for the infant line)
  - **Classic**: bright, full-spectrum static — no HF shaping at all
  - **Tinnitus**: broadband masking with mid-forward presence (+3dB high shelf at 3kHz), full HF extension

### Pink Noise
- Deeper, more balanced sound (1/f power spectrum)
- Softer than white noise, sounds more natural
- Processing: Gentle high-frequency shelf (-3dB at 2kHz adult / -6dB at 1.5kHz infant)
- Generated using Kellet-style IIR pinking filter

### Brown Noise
Two variants available:
- **Classic** (default): Balanced warmth (500Hz low-pass, 1st-order), like ocean waves. Retains enough mid content to stay audible on phone/tablet speakers, which can't reproduce much below ~200–300Hz
- **Deep**: Heavy bass rumble (150Hz low-pass), like distant thunder. Headphones recommended — nearly silent on small speakers
- Both variants include DC removal (20Hz high-pass) for speaker safety

## Technical Specifications

### Audio Quality
- **Sample Rate**: 48,000 Hz (broadcast quality)
- **Bit Depth**: 24-bit (studio quality)
- **Channels**: Stereo
- **Format**: FLAC (lossless compression)
- **Duration**: 1 minute to 12 hours

### DSP Processing Chain
1. **Noise Generation**: Deterministic PRNG with SHA-256 seed hashing
2. **Infant EQ**: +3dB low shelf at 200Hz, -3dB peaking cut at 3.5kHz
3. **HF Smoothing**: Type-specific high-frequency taming
4. **Stereo Width Enhancement**: Allpass filter decorrelation with M/S processing
5. **Organic Dynamics** (smooth texture only): gentle spectral drift and stereo wander; slow amplitude breathing (±1.5dB) on the adult line only — the infant line stays steady to avoid micro-arousals
6. **LUFS Normalization**: Two-pass BS.1770-4 compliant loudness targeting (-14 LUFS)
7. **Peak Limiting**: True-peak lookahead limiter (4x oversampled peak detection) with soft knee
8. **Fade In/Out**: 5-second squared fades to prevent clicks

### Loudness Standards
- **Target LUFS**: -14 (YouTube/streaming optimized)
- **Peak Limit**: -1.0 dBTP true peak (YouTube reference; prevents clipping on any playback system)
- **Limiter**: 5ms lookahead, 0.5ms attack, 50ms release, 2dB soft knee (fully below threshold)

## Web Application Features

### User Interface
- Modern, responsive design with Tailwind CSS
- Night-sky themed aesthetic (appropriate for sleep content)
- Mobile-friendly layout

### Controls
- **Noise Type Selection**: Visual cards for white, pink, and brown
- **Brown Variant Toggle**: Deep or Classic (shown only when brown selected)
- **Sound Profile Toggle**: Standard, Classic, or Tinnitus (shown only when white selected)
- **Infant Safety Note**: Volume/distance guidance shown when Baby mode is selected
- **Duration Slider**: 1-720 minutes with quick-select buttons
- **Seed Input**: For reproducible generation (same seed = identical output)

### Progress Tracking
- Real-time Server-Sent Events (SSE) for live progress updates
- Fallback HTTP polling if SSE unavailable
- Two-stage progress: "Analyzing" (0-50%) and "Generating" (50-100%)

### File Management
- Generated files stored in `outputs/` directory
- Cleanup endpoint (`POST /cleanup`) removes files older than 1 hour — requires the `X-Admin-Token` header matching the `CLEANUP_TOKEN` environment variable (disabled if unset)
- Secure download with path traversal protection
- At most 2 generations run concurrently; extra requests get HTTP 429
- Finished tasks are automatically reaped after 1 hour

### Configuration
- `FLASK_DEBUG=1` enables Flask debug mode (off by default; never use in production)
- `CLEANUP_TOKEN` sets the admin token for the `/cleanup` endpoint

## Architecture

### Core Engine (`BabyNoiseEngineOptimized`)
- Memory-efficient chunked processing (1-second chunks)
- Stateful filter design for seamless chunk boundaries
- Ring buffer LUFS measurement (prevents O(n^2) memory growth)
- Auto-calibration of noise RMS levels

### Key Classes
- `LimiterConfig`: Lookahead limiter configuration dataclass
- `LookaheadLimiter`: Vectorized professional limiter using scipy
- `BabyNoiseEngineOptimized`: Main audio generation engine
- `GenerationTask`: Web task state management

### Filter Design
All filters use proper DSP cookbook implementations:
- RBJ Audio EQ Cookbook shelf and peaking filters
- Butterworth low/high-pass filters
- Allpass filters for stereo decorrelation
- K-weighting filters for LUFS measurement

## Usage

### Command Line
```bash
python app.py
# Generates 30 minutes of pink noise by default

python app.py --brown-deep
# Use the deep brown noise variant (headphones recommended; default is 'classic')

python app.py --noise white --adult --profile tinnitus
# White noise with the tinnitus-masking profile ('standard', 'classic', 'tinnitus')
```

### Web Interface
```bash
python web_app.py
# Open http://127.0.0.1:5000 in browser
```

### Programmatic
```python
from app import BabyNoiseEngineOptimized

engine = BabyNoiseEngineOptimized(
    noise_type='pink',      # 'white', 'pink', or 'brown'
    duration_str='1 hour',  # e.g., '30 mins', '2 hours'
    sample_rate=48000,
    bit_depth=24,
    stereo_width=0.3,       # 0.0 = mono, 1.0 = full width
    seed=12345,             # Optional: for reproducibility
    brown_variant='classic',  # 'classic' (default) or 'deep' - headphones only (brown only)
    profile='standard'      # 'standard', 'classic' or 'tinnitus' (white only)
)

engine.generate_and_save_optimized('output.flac', progress_callback)
```

## Dependencies

- **numpy**: Array operations and signal processing
- **scipy**: DSP filters (scipy.signal, scipy.ndimage)
- **soundfile**: FLAC audio file writing
- **flask**: Web framework
- **mutagen**: FLAC metadata embedding (optional)

## File Structure

```
AudioEngine/
├── app.py              # Core audio engine
├── web_app.py          # Flask web application
├── templates/
│   └── index.html      # Web UI template
├── outputs/            # Generated audio files (created automatically)
└── CLAUDE.md           # This file
```

## Reproducibility

The application uses deterministic seed-based generation:
- Seeds are hashed using SHA-256 for cross-platform consistency
- Same parameters + same seed = bit-identical output
- Random seeds generated if none provided
- Seed displayed after generation for future reference

## Performance Considerations

- Two-pass processing ensures accurate LUFS targeting
- Chunked processing keeps memory usage constant regardless of duration
- Vectorized operations via numpy/scipy for speed
- Background threading in web app prevents UI blocking
