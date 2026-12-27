use anyhow::{anyhow, Result};
use ebur128::{EbuR128, Mode};
use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioMetrics {
    pub sample_rate: u32,
    pub channels: u32,
    pub duration_s: f64,
    pub integrated_lufs: f64,
    pub true_peak_dbtp: f64,
    pub rms_db: f64,
    pub silent_segments_s: Vec<[f64; 2]>,
    pub is_effectively_silent: bool,
    pub clipping_detected: bool,
}

/// Measure EBU R128 integrated LUFS, true peak (dBTP), RMS, and silence segments.
pub fn analyze_audio_metrics(samples: &[f32], sample_rate: u32, channels: u32) -> Result<AudioMetrics> {
    if samples.is_empty() || channels == 0 || sample_rate == 0 {
        return Err(anyhow!("Empty or invalid audio buffer"));
    }
    let ch = channels as usize;
    let total_frames = samples.len() / ch;
    let duration_s = total_frames as f64 / sample_rate as f64;

    let mut meter = EbuR128::new(channels, sample_rate, Mode::I | Mode::TRUE_PEAK)
        .map_err(|e| anyhow!("EbuR128 init failed: {e:?}"))?;
    meter
        .add_frames_f32(samples)
        .map_err(|e| anyhow!("EbuR128 feed failed: {e:?}"))?;

    let integrated_lufs = meter
        .loudness_global()
        .map(|v| if v.is_finite() { v } else { -70.0 })
        .unwrap_or(-70.0);

    let mut max_tp = 0.0_f64;
    for c in 0..channels {
        if let Ok(tp) = meter.true_peak(c) {
            max_tp = max_tp.max(tp);
        }
    }
    let true_peak_dbtp = if max_tp > 1e-9 {
        20.0 * max_tp.log10()
    } else {
        -120.0
    };

    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    let rms_db = if rms > 1e-9 {
        20.0 * rms.log10()
    } else {
        -120.0
    };

    // Detect silent segments >= 0.4s below -55 dBFS
    let win_frames = (sample_rate as usize / 10).max(1); // 100ms window
    let silence_thresh = 10.0_f64.powf(-55.0 / 20.0);
    let mut silent_segments_s = Vec::new();
    let mut in_silence_start: Option<f64> = None;

    for w in 0..(total_frames / win_frames) {
        let start_f = w * win_frames;
        let end_f = ((w + 1) * win_frames).min(total_frames);
        let slice = &samples[start_f * ch..end_f * ch];
        let w_rms = (slice.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / slice.len().max(1) as f64).sqrt();
        let t_s = start_f as f64 / sample_rate as f64;
        if w_rms < silence_thresh {
            if in_silence_start.is_none() {
                in_silence_start = Some(t_s);
            }
        } else if let Some(st) = in_silence_start.take() {
            if t_s - st >= 0.4 {
                silent_segments_s.push([st, t_s]);
            }
        }
    }
    if let Some(st) = in_silence_start {
        if duration_s - st >= 0.4 {
            silent_segments_s.push([st, duration_s]);
        }
    }

    let is_effectively_silent = integrated_lufs <= -60.0 || rms_db <= -60.0;
    let clipping_detected = true_peak_dbtp > -1.0;

    Ok(AudioMetrics {
        sample_rate,
        channels,
        duration_s,
        integrated_lufs,
        true_peak_dbtp,
        rms_db,
        silent_segments_s,
        is_effectively_silent,
        clipping_detected,
    })
}

/// Spectral-flux onset & beat grid detector using RustFFT.
pub fn detect_beat_grid(samples: &[f32], sample_rate: u32, channels: u32) -> lumencut_scene::BeatGrid {
    let ch = channels.max(1) as usize;
    let mono: Vec<f32> = samples
        .chunks(ch)
        .map(|f| f.iter().sum::<f32>() / ch as f32)
        .collect();

    let fft_size = 1024;
    let hop = 512;
    if mono.len() < fft_size * 2 {
        return lumencut_scene::BeatGrid {
            bpm: 120.0,
            beats_s: Vec::new(),
            downbeats_s: Vec::new(),
        };
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let hann: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / fft_size as f32).cos()))
        .collect();

    let mut prev_mag = vec![0.0_f32; fft_size / 2];
    let mut flux = Vec::new();
    let mut buf = vec![Complex::new(0.0, 0.0); fft_size];

    let mut pos = 0;
    while pos + fft_size <= mono.len() {
        for i in 0..fft_size {
            buf[i] = Complex::new(mono[pos + i] * hann[i], 0.0);
        }
        fft.process(&mut buf);
        let mut frame_flux = 0.0_f32;
        for bin in 1..(fft_size / 2) {
            let mag = buf[bin].norm();
            let diff = mag - prev_mag[bin];
            if diff > 0.0 {
                frame_flux += diff;
            }
            prev_mag[bin] = mag;
        }
        flux.push(frame_flux);
        pos += hop;
    }

    let mean_flux: f32 = flux.iter().sum::<f32>() / flux.len().max(1) as f32;
    let var_flux: f32 = flux
        .iter()
        .map(|&x| (x - mean_flux).powi(2))
        .sum::<f32>()
        / flux.len().max(1) as f32;
    let threshold = mean_flux + 1.35 * var_flux.sqrt();

    let min_gap_frames = ((0.24 * sample_rate as f64) / hop as f64).round() as usize; // max ~250 BPM
    let mut beats_s = Vec::new();
    let mut last_idx = 0usize;

    for i in 1..flux.len().saturating_sub(1) {
        if flux[i] > threshold && flux[i] >= flux[i - 1] && flux[i] > flux[i + 1] {
            if beats_s.is_empty() || i.saturating_sub(last_idx) >= min_gap_frames {
                let t_s = (i * hop) as f64 / sample_rate as f64;
                beats_s.push((t_s * 1000.0).round() / 1000.0);
                last_idx = i;
            }
        }
    }

    let bpm = if beats_s.len() >= 2 {
        let mut intervals: Vec<f64> = beats_s.windows(2).map(|w| w[1] - w[0]).collect();
        intervals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median_dt = intervals[intervals.len() / 2].max(0.2);
        let mut est = 60.0 / median_dt;
        while est < 75.0 {
            est *= 2.0;
        }
        while est > 175.0 {
            est *= 0.5;
        }
        (est * 10.0).round() / 10.0
    } else {
        120.0
    };

    let downbeats_s: Vec<f64> = beats_s.iter().step_by(4).copied().collect();
    lumencut_scene::BeatGrid {
        bpm,
        beats_s,
        downbeats_s,
    }
}
