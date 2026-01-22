Baby Noise Engine - Professional Audio Generator for Infant Sleep
A high-performance Python application that generates broadcast-quality white, pink, and brown noise specifically optimized for infant sleep. Built with professional audio engineering standards and psychoacoustic research to create the most effective and safe sleep sounds for babies.
🎯 Key Features
Professional Audio Processing

Broadcast-standard LUFS normalization (-14 LUFS) matching YouTube/streaming requirements
True peak limiting with 5ms lookahead to prevent any volume spikes
BS.1770-4 compliant loudness measurement for consistent, safe playback levels
24-bit/48kHz FLAC output exceeding streaming platform quality requirements

Infant-Optimized Design

Psychoacoustic frequency shaping:

200Hz low-shelf boost (+3dB) mimics womb-like sounds
3500Hz notch filter removes frequencies that can irritate infant hearing


Multiple noise types:

White noise: Full spectrum for masking environmental sounds
Pink noise (1/f): Gentler frequency balance, proven effective for sleep
Brown noise (1/f²): Deep, rumbling tones closest to womb sounds



Technical Excellence

GPU acceleration support via CuPy for faster processing
Memory-efficient chunked processing - generates hours of audio without RAM issues
Stateful filtering maintains continuity across chunks (no clicks or pops)
Professional lookahead limiter with soft-knee compression
TPDF dithering for optimal bit-depth conversion
Stereo width control (0-100%) with allpass decorrelation