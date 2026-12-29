use deep_filter_rt::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::Array2;
use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const DEEPFILTER_SAMPLE_RATE: u32 = 48_000;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VoiceIsolationConfig {
    pub enabled: bool,
    /// Max background noise attenuation in dB (default 25.0 dB; 100.0 = unlimited)
    pub attenuation_limit_db: f32,
    /// Extra attenuation during detected speech pauses in dB (default 20.0 dB)
    pub pause_gate_extra_db: f32,
    /// 0.0 = dry, 1.0 = fully isolated (default 0.92 for natural room air)
    pub dry_wet_mix: f32,
}

impl Default for VoiceIsolationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            attenuation_limit_db: 25.0,
            pause_gate_extra_db: 20.0,
            dry_wet_mix: 0.92,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceIsolationReport {
    pub engine_used: String,
    pub weights_source: String,
    pub orig_sample_rate: u32,
    pub resampled_to_48khz: bool,
    pub channels: u32,
    pub frames_processed: usize,
    pub delay_compensated_samples: usize,
    pub avg_lsnr_db: Option<f32>,
}

/// Optional external DeepFilterNet3 ONNX weights directory (`~/.lumencut/models/deepfilternet3/`
/// containing `config.ini`, `enc.onnx`, `erb_dec.onnx`, `df_dec.onnx`). If absent, loads the
/// official embedded DeepFilterNet3 ONNX weights shipped inside `deep-filter-rt`.
fn load_df3_params() -> (DfParams, String) {
    if let Some(home) = dirs::home_dir() {
        let dir: PathBuf = home.join(".lumencut").join("models").join("deepfilternet3");
        if dir.join("enc.onnx").exists()
            && dir.join("erb_dec.onnx").exists()
            && dir.join("df_dec.onnx").exists()
            && dir.join("config.ini").exists()
        {
            if let Ok(params) = DfParams::new(&dir) {
                return (params, format!("external:{}", dir.display()));
            }
        }
    }
    (DfParams::default(), "embedded:DeepFilterNet3_onnx".to_string())
}

/// High-quality windowed-sinc (Lanczos-4) mono resampler for exact 48 kHz DeepFilterNet3 parity
/// (supports 44.1 kHz, 48 kHz, 24 kHz, 16 kHz, 96 kHz with zero aliasing and exact output length).
pub fn resample_mono_lanczos(input: &[f32], src_sr: u32, dst_sr: u32, target_len: Option<usize>) -> Vec<f32> {
    if input.is_empty() || src_sr == 0 || dst_sr == 0 {
        return Vec::new();
    }
    let out_len = target_len.unwrap_or_else(|| {
        ((input.len() as f64) * (dst_sr as f64) / (src_sr as f64)).round().max(1.0) as usize
    });
    if src_sr == dst_sr && out_len == input.len() {
        return input.to_vec();
    }

    let ratio = src_sr as f64 / dst_sr as f64;
    let a: i64 = 4; // Lanczos-4 kernel
    // Anti-aliasing low-pass scaling when downsampling
    let filter_scale = if ratio > 1.0 { 1.0 / ratio } else { 1.0 };
    let support = (a as f64 / filter_scale).ceil() as i64;
    let n = input.len() as i64;

    let mut out = vec![0.0f32; out_len];
    for (i, sample_out) in out.iter_mut().enumerate() {
        let center = (i as f64) * ratio;
        let center_i = center.floor() as i64;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;

        let start = (center_i - support + 1).max(0);
        let end = (center_i + support).min(n - 1);
        for j in start..=end {
            let x = (center - j as f64) * filter_scale;
            let w = if x.abs() < 1e-9 {
                1.0
            } else if x.abs() < a as f64 {
                let px = std::f64::consts::PI * x;
                let pa = px / (a as f64);
                (px.sin() / px) * (pa.sin() / pa)
            } else {
                0.0
            };
            acc += (input[j as usize] as f64) * w;
            wsum += w;
        }
        *sample_out = if wsum.abs() > 1e-9 { (acc / wsum) as f32 } else { 0.0 };
    }
    out
}

/// Full-band 48 kHz Voice Isolation using **Real DeepFilterNet3 ONNX (`tract-onnx`)** with explicit
/// Lanczos-4 48 kHz resampling (handles 44.1 kHz / 48 kHz mono + stereo) and exact `df.delay`
/// lookahead compensation. Falls back cleanly to pure-Rust STFT Wiener only if DF3 init fails.
pub fn isolate_voice_interleaved(
    samples: &mut [f32],
    sample_rate: u32,
    channels: u32,
    cfg: VoiceIsolationConfig,
) {
    let _ = isolate_voice_interleaved_with_report(samples, sample_rate, channels, cfg, false);
}

/// Same as `isolate_voice_interleaved` but returns a structured `VoiceIsolationReport` and allows
/// forcing `force_wiener_fallback = true` for controlled A/B SNR/SI-SDR benchmarking.
pub fn isolate_voice_interleaved_with_report(
    samples: &mut [f32],
    sample_rate: u32,
    channels: u32,
    cfg: VoiceIsolationConfig,
    force_wiener_fallback: bool,
) -> VoiceIsolationReport {
    let ch = channels.max(1) as usize;
    let frames = samples.len() / ch;
    if !cfg.enabled || samples.is_empty() || cfg.dry_wet_mix <= 0.001 || frames < 480 {
        return VoiceIsolationReport {
            engine_used: "bypass".to_string(),
            weights_source: "none".to_string(),
            orig_sample_rate: sample_rate,
            resampled_to_48khz: false,
            channels,
            frames_processed: frames,
            delay_compensated_samples: 0,
            avg_lsnr_db: None,
        };
    }

    let mix = cfg.dry_wet_mix.clamp(0.0, 1.0);
    if !force_wiener_fallback {
        let mut lsnr_sum = 0.0f64;
        let mut lsnr_cnt = 0usize;
        let mut delay_comp = 0usize;
        let mut weights_src = String::new();
        let mut all_ok = true;

        let mut cleaned_channels: Vec<Vec<f32>> = Vec::with_capacity(ch);
        for c in 0..ch {
            let mono: Vec<f32> = (0..frames).map(|i| samples[i * ch + c]).collect();
            match isolate_voice_mono_deepfilternet3(&mono, sample_rate, cfg) {
                Ok((clean, avg_lsnr, delay_s, wsrc)) => {
                    lsnr_sum += avg_lsnr as f64;
                    lsnr_cnt += 1;
                    delay_comp = delay_s;
                    weights_src = wsrc;
                    cleaned_channels.push(clean);
                }
                Err(_) => {
                    all_ok = false;
                    break;
                }
            }
        }

        if all_ok && cleaned_channels.len() == ch {
            for c in 0..ch {
                let clean = &cleaned_channels[c];
                for i in 0..frames {
                    let orig = samples[i * ch + c];
                    samples[i * ch + c] = orig * (1.0 - mix) + clean[i] * mix;
                }
            }
            return VoiceIsolationReport {
                engine_used: "deepfilternet3_onnx".to_string(),
                weights_source: weights_src,
                orig_sample_rate: sample_rate,
                resampled_to_48khz: sample_rate != DEEPFILTER_SAMPLE_RATE,
                channels,
                frames_processed: frames,
                delay_compensated_samples: delay_comp,
                avg_lsnr_db: if lsnr_cnt > 0 { Some((lsnr_sum / lsnr_cnt as f64) as f32) } else { None },
            };
        }
    }

    // Explicit STFT Wiener fallback (used ONLY when forced for A/B testing or if DF3 init fails)
    for c in 0..ch {
        let mono: Vec<f32> = (0..frames).map(|i| samples[i * ch + c]).collect();
        let clean = isolate_voice_mono_wiener_fallback(&mono, sample_rate, cfg);
        for i in 0..frames {
            samples[i * ch + c] = mono[i] * (1.0 - mix) + clean[i] * mix;
        }
    }
    VoiceIsolationReport {
        engine_used: "stft_wiener_fallback".to_string(),
        weights_source: "none".to_string(),
        orig_sample_rate: sample_rate,
        resampled_to_48khz: false,
        channels,
        frames_processed: frames,
        delay_compensated_samples: 0,
        avg_lsnr_db: None,
    }
}

/// Real DeepFilterNet3 ONNX (`tract-onnx`) inference on a mono f32 slice with explicit 48 kHz
/// Lanczos-4 resampling and exact `df.delay` lookahead alignment.
pub fn isolate_voice_mono_deepfilternet3(
    input: &[f32],
    sample_rate: u32,
    cfg: VoiceIsolationConfig,
) -> anyhow::Result<(Vec<f32>, f32, usize, String)> {
    let orig_len = input.len();
    if orig_len == 0 {
        return Ok((Vec::new(), 0.0, 0, "none".to_string()));
    }

    // 1. Explicit resample to 48 kHz if input is e.g. 44.1 kHz
    let audio_48k = if sample_rate != DEEPFILTER_SAMPLE_RATE {
        resample_mono_lanczos(input, sample_rate, DEEPFILTER_SAMPLE_RATE, None)
    } else {
        input.to_vec()
    };
    let len_48k = audio_48k.len();

    // 2. Initialize real DeepFilterNet3 ONNX model via tract
    let (df_params, weights_src) = load_df3_params();
    let atten_lim = cfg.attenuation_limit_db.clamp(0.0, 100.0);
    let r_params = RuntimeParams::default_with_ch(1)
        .with_atten_lim(if atten_lim >= 45.0 { 100.0 } else { atten_lim })
        .with_post_filter(0.02);
    let mut df = DfTract::new(df_params, &r_params)?;
    let hop = df.hop_size; // 480 samples = 10 ms at 48 kHz
    let delay = df.delay(); // exact algorithmic delay in samples (~1440 = 30 ms)

    // Pad with trailing `delay` + frame alignment zeros so every real sample exits the lookahead buffer
    let total_needed = len_48k + delay;
    let n_hops = (total_needed + hop - 1) / hop;
    let padded_len = n_hops * hop;
    let mut padded_in = vec![0.0f32; padded_len];
    padded_in[..len_48k].copy_from_slice(&audio_48k);

    let mut padded_out = vec![0.0f32; padded_len];
    let mut noisy_frame = Array2::<f32>::zeros((1, hop));
    let mut enh_frame = Array2::<f32>::zeros((1, hop));
    let mut lsnr_sum = 0.0f64;

    for h in 0..n_hops {
        let start = h * hop;
        for i in 0..hop {
            noisy_frame[[0, i]] = padded_in[start + i];
        }
        let lsnr = df.process(noisy_frame.view(), enh_frame.view_mut())?;
        lsnr_sum += lsnr as f64;
        for i in 0..hop {
            let s = enh_frame[[0, i]];
            padded_out[start + i] = if s.is_finite() { s } else { 0.0 };
        }
    }

    // Strip exact lookahead `delay` samples so output aligns sample-for-sample with input!
    let aligned_48k: Vec<f32> = padded_out[delay..(delay + len_48k)].to_vec();

    // 3. Resample back to original sample rate with exact `orig_len` if needed
    let final_out = if sample_rate != DEEPFILTER_SAMPLE_RATE {
        resample_mono_lanczos(&aligned_48k, DEEPFILTER_SAMPLE_RATE, sample_rate, Some(orig_len))
    } else {
        aligned_48k
    };
    let avg_lsnr = (lsnr_sum / n_hops.max(1) as f64) as f32;
    Ok((final_out, avg_lsnr, delay, weights_src))
}

/// Mono voice isolation entry point: uses real DeepFilterNet3 ONNX first, falling back to STFT Wiener only on error.
pub fn isolate_voice_mono(input: &[f32], sample_rate: u32, cfg: VoiceIsolationConfig) -> Vec<f32> {
    if let Ok((clean, _, _, _)) = isolate_voice_mono_deepfilternet3(input, sample_rate, cfg) {
        return clean;
    }
    isolate_voice_mono_wiener_fallback(input, sample_rate, cfg)
}

/// Pure-Rust STFT Minimum-Statistics Wiener fallback (retained explicitly for fallback/A-B benchmarking).
pub fn isolate_voice_mono_wiener_fallback(input: &[f32], sample_rate: u32, cfg: VoiceIsolationConfig) -> Vec<f32> {
    let n = input.len();
    let fft_size = 1024usize;
    let hop = 512usize;
    if n < fft_size {
        return input.to_vec();
    }

    let mut planner = FftPlanner::<f32>::new();
    let fwd = planner.plan_fft_forward(fft_size);
    let inv = planner.plan_fft_inverse(fft_size);

    let hann: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / fft_size as f32).cos()))
        .collect();

    let bins = fft_size / 2 + 1;
    let speech_lo = ((140.0 / sample_rate as f32) * fft_size as f32).round() as usize;
    let speech_hi = (((4200.0 / sample_rate as f32) * fft_size as f32).round() as usize).min(bins - 1);

    let mut frame_mags: Vec<Vec<f32>> = Vec::new();
    let mut spec = vec![Complex::new(0.0_f32, 0.0_f32); fft_size];
    let mut pos = 0;
    while pos + fft_size <= n {
        for i in 0..fft_size {
            spec[i] = Complex::new(input[pos + i] * hann[i], 0.0);
        }
        fwd.process(&mut spec);
        let mags: Vec<f32> = (0..bins).map(|b| spec[b].norm_sqr()).collect();
        frame_mags.push(mags);
        pos += hop;
    }

    if frame_mags.is_empty() {
        return input.to_vec();
    }

    let mut noise_psd = vec![1e-8_f32; bins];
    let q_idx = ((frame_mags.len() as f32) * 0.15).floor() as usize;
    let mut col = vec![0.0_f32; frame_mags.len()];
    for b in 0..bins {
        for (fi, fm) in frame_mags.iter().enumerate() {
            col[fi] = fm[b];
        }
        col.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        noise_psd[b] = (col[q_idx.min(col.len() - 1)] * 1.35).max(1e-9);
    }

    let noise_speech_e: f32 = (speech_lo..=speech_hi).map(|b| noise_psd[b]).sum::<f32>().max(1e-8);
    let min_gain = 10.0_f32.powf(-cfg.attenuation_limit_db.clamp(0.0, 48.0) / 20.0);
    let pause_min_gain = 10.0_f32.powf(
        -(cfg.attenuation_limit_db + cfg.pause_gate_extra_db).clamp(0.0, 60.0) / 20.0,
    );

    let mut out = vec![0.0_f32; n];
    let mut norm = vec![0.0_f32; n];
    let mut prev_gain = vec![1.0_f32; bins];
    let mut vad_env = 0.0_f32;

    pos = 0;
    while pos + fft_size <= n {
        for i in 0..fft_size {
            spec[i] = Complex::new(input[pos + i] * hann[i], 0.0);
        }
        fwd.process(&mut spec);

        let frame_speech_e: f32 = (speech_lo..=speech_hi).map(|b| spec[b].norm_sqr()).sum();
        let speech_snr = frame_speech_e / noise_speech_e;
        let active = ((speech_snr - 1.8) / 4.5).clamp(0.0, 1.0);
        vad_env = if active > vad_env {
            0.55 * active + 0.45 * vad_env
        } else {
            0.10 * active + 0.90 * vad_env
        };

        let pause_gain = pause_min_gain + vad_env * (1.0 - pause_min_gain);

        for b in 0..bins {
            let p = spec[b].norm_sqr();
            let np = noise_psd[b];
            let post_snr = (p / np).max(0.0);
            let wiener = ((post_snr - 1.0).max(0.0) / (post_snr + 0.25)).clamp(min_gain, 1.0);
            let g_smooth = (0.35 * prev_gain[b] + 0.65 * wiener) * pause_gain;
            prev_gain[b] = wiener;

            spec[b] *= g_smooth;
            if b > 0 && b < fft_size / 2 {
                spec[fft_size - b] *= g_smooth;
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
            out[i] = input[i];
        }
    }
    out
}
