use crate::metrics::analyze_audio_metrics;
use anyhow::Result;
use rustfft::{num_complex::Complex, FftPlanner};

/// 1st-order high-pass filter for cleaning low-end dialogue rumble (e.g. 80 Hz).
pub fn apply_highpass(samples: &mut [f32], sample_rate: u32, channels: u32, cutoff_hz: f32) {
    if cutoff_hz <= 1.0 || samples.is_empty() {
        return;
    }
    let ch = channels.max(1) as usize;
    let rc = 1.0 / (2.0 * std::f32::consts::PI * cutoff_hz);
    let dt = 1.0 / sample_rate as f32;
    let alpha = rc / (rc + dt);

    let mut prev_in = vec![0.0_f32; ch];
    let mut prev_out = vec![0.0_f32; ch];
    for frame in samples.chunks_mut(ch) {
        for c in 0..ch.min(frame.len()) {
            let x = frame[c];
            let y = alpha * (prev_out[c] + x - prev_in[c]);
            prev_in[c] = x;
            prev_out[c] = y;
            frame[c] = y;
        }
    }
}

/// Surgical STFT spectral sidechain ducker: attenuates `band_hz` (default 1–4 kHz vocal clarity band)
/// in `music_mono` whenever `dialogue_mono` exceeds speech activity threshold, avoiding audible pumping.
pub fn spectral_sidechain_duck_mono(
    music_mono: &[f32],
    dialogue_mono: &[f32],
    sample_rate: u32,
    band_hz: [f32; 2],
    depth_db: f32,
) -> Vec<f32> {
    let n = music_mono.len();
    let fft_size = 1024;
    let hop = fft_size / 2;
    if n < fft_size {
        return music_mono.to_vec();
    }

    let mut planner = FftPlanner::<f32>::new();
    let fwd = planner.plan_fft_forward(fft_size);
    let inv = planner.plan_fft_inverse(fft_size);

    let hann: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / fft_size as f32).cos()))
        .collect();

    let bin_low = ((band_hz[0] / sample_rate as f32) * fft_size as f32).round() as usize;
    let bin_high = (((band_hz[1] / sample_rate as f32) * fft_size as f32).round() as usize)
        .min(fft_size / 2);
    let target_gain = 10.0_f32.powf(depth_db.min(0.0) / 20.0);

    let mut out = vec![0.0_f32; n];
    let mut norm = vec![0.0_f32; n];
    let mut spec = vec![Complex::new(0.0, 0.0); fft_size];

    let mut env = 0.0_f32;
    let speech_thresh = 0.025_f32;

    let mut pos = 0;
    while pos + fft_size <= n {
        // Compute dialogue RMS envelope for this frame
        let d_end = (pos + fft_size).min(dialogue_mono.len());
        let d_rms = if pos < d_end {
            let slice = &dialogue_mono[pos..d_end];
            (slice.iter().map(|&x| x * x).sum::<f32>() / slice.len() as f32).sqrt()
        } else {
            0.0
        };
        let active = ((d_rms - speech_thresh) / 0.08).clamp(0.0, 1.0);
        // Smooth attack (fast) / release (gentle)
        env = if active > env {
            0.45 * active + 0.55 * env
        } else {
            0.12 * active + 0.88 * env
        };

        for i in 0..fft_size {
            spec[i] = Complex::new(music_mono[pos + i] * hann[i], 0.0);
        }
        fwd.process(&mut spec);

        let band_gain = 1.0 - env * (1.0 - target_gain);
        for b in bin_low..=bin_high {
            spec[b] *= band_gain;
            if b > 0 && b < fft_size / 2 {
                spec[fft_size - b] *= band_gain;
            }
        }

        inv.process(&mut spec);
        let scale = 1.0 / fft_size as f32;
        for i in 0..fft_size {
            out[pos + i] += spec[i].re * scale * hann[i];
            norm[pos + i] += hann[i] * hann[i];
        }
        pos += hop;
    }

    for i in 0..n {
        if norm[i] > 1e-6 {
            out[i] /= norm[i];
        } else {
            out[i] = music_mono[i];
        }
    }
    out
}

/// Normalize interleaved 32-bit float audio to `target_lufs` with a hard ceiling at `ceiling_dbtp` (default -1.0 dBTP).
pub fn normalize_loudness(
    samples: &mut [f32],
    sample_rate: u32,
    channels: u32,
    target_lufs: f64,
    ceiling_dbtp: f64,
) -> Result<f64> {
    let metrics = analyze_audio_metrics(samples, sample_rate, channels)?;
    if metrics.is_effectively_silent {
        return Ok(0.0);
    }
    let gain_db = (target_lufs - metrics.integrated_lufs).clamp(-24.0, 24.0);
    let gain_lin = 10.0_f32.powf(gain_db as f32 / 20.0);
    // Keep 0.8 dB inter-sample safety margin so 4x oversampled True Peak stays strictly <= ceiling_dbtp
    let ceiling_lin = 10.0_f32.powf((ceiling_dbtp - 0.8) as f32 / 20.0);

    for s in samples.iter_mut() {
        let boosted = *s * gain_lin;
        // Soft-knee limiter near ceiling to prevent inter-sample true peak overshoots
        *s = if boosted.abs() > ceiling_lin {
            boosted.signum() * ceiling_lin
        } else {
            boosted
        };
    }
    Ok(gain_db)
}
