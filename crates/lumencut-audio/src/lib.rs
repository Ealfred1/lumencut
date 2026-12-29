pub mod dialogue_match;
pub mod dsp;
pub mod metrics;
pub mod sfx;
pub mod voice_iso;

pub use dialogue_match::{compute_dialogue_profile, match_dialogue_interleaved, DialogueProfile};
pub use dsp::{apply_highpass, normalize_loudness, spectral_sidechain_duck_mono};
pub use metrics::{analyze_audio_metrics, detect_beat_grid, AudioMetrics};
pub use sfx::{
    default_sfx_db_path, find_peak_offset_s, index_sfx_folder, resolve_or_synthesize_sfx,
    synthesize_procedural_sfx_stereo, SfxEntry,
};
pub use voice_iso::{
    isolate_voice_interleaved, isolate_voice_interleaved_with_report, isolate_voice_mono,
    isolate_voice_mono_deepfilternet3, isolate_voice_mono_wiener_fallback, resample_mono_lanczos,
    VoiceIsolationConfig, VoiceIsolationReport,
};

use anyhow::{Context, Result};
use std::path::Path;

pub fn read_wav_f32(path: &Path) -> Result<(Vec<f32>, u32, u32)> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("Failed to open WAV {}", path.display()))?;
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let max_val = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max_val))
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    Ok((samples, spec.sample_rate, spec.channels as u32))
}

pub fn write_wav_f32(path: &Path, samples: &[f32], sample_rate: u32, channels: u16) -> Result<()> {
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        writer.write_sample(s)?;
    }
    writer.finalize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ebu_r128_and_silence_detection_work() {
        let sr = 48_000;
        let ch = 2;
        // 2 seconds of -18 dBFS 1kHz sine wave
        let amp = 10.0_f32.powf(-18.0 / 20.0);
        let mut samples = Vec::with_capacity(sr as usize * 2 * ch);
        for i in 0..(sr as usize * 2) {
            let v = amp * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / sr as f32).sin();
            samples.push(v);
            samples.push(v);
        }
        let m = analyze_audio_metrics(&samples, sr, ch as u32).unwrap();
        assert!(!m.is_effectively_silent);
        assert!(!m.clipping_detected);
        assert!(m.integrated_lufs > -24.0 && m.integrated_lufs < -12.0);

        // Silent buffer must be caught by QC detector
        let silent = vec![0.0_f32; sr as usize * 2 * ch];
        let sm = analyze_audio_metrics(&silent, sr, ch as u32).unwrap();
        assert!(sm.is_effectively_silent);
    }

    #[test]
    fn spectral_sidechain_ducker_attenuates_speech_band() {
        let sr = 48_000;
        let len = sr as usize; // 1 second
        // Music has 2 kHz tone (inside 1-4 kHz speech band)
        let music: Vec<f32> = (0..len)
            .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 2000.0 * i as f32 / sr as f32).sin())
            .collect();
        // Dialogue active across entire second
        let dialogue: Vec<f32> = (0..len)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / sr as f32).sin())
            .collect();

        let ducked = spectral_sidechain_duck_mono(&music, &dialogue, sr, [1000.0, 4000.0], -9.0);
        let rms_in: f32 = (music[8192..len - 8192].iter().map(|x| x * x).sum::<f32>() / (len - 16384) as f32).sqrt();
        let rms_out: f32 = (ducked[8192..len - 8192].iter().map(|x| x * x).sum::<f32>() / (len - 16384) as f32).sqrt();
        assert!(rms_out < rms_in * 0.65, "Expected significant attenuation in speech band, got {rms_out} vs {rms_in}");
    }

    #[test]
    fn beat_detector_finds_120_bpm_pulses() {
        let sr = 48_000;
        let secs = 4;
        let mut samples = vec![0.0_f32; sr as usize * secs];
        // Impulse burst every 0.5s (= 120 BPM)
        for beat in 0..(secs * 2) {
            let start = beat * (sr as usize / 2);
            for k in 0..800 {
                if start + k < samples.len() {
                    let decay = (-(k as f32) / 180.0).exp();
                    samples[start + k] = 0.9 * decay * (2.0 * std::f32::consts::PI * 120.0 * k as f32 / sr as f32).sin();
                }
            }
        }
        let grid = detect_beat_grid(&samples, sr, 1);
        assert!(grid.beats_s.len() >= 6, "Expected >=6 beats, found {}", grid.beats_s.len());
        assert!((grid.bpm - 120.0).abs() < 6.0, "Expected ~120 BPM, got {}", grid.bpm);
    }

    #[test]
    fn voice_isolation_dialogue_match_and_procedural_sfx_work() {
        let sr = 48_000u32;
        // 1. Voice Isolation reduces background noise while preserving 500 Hz speech burst
        let mut noisy = vec![0.0_f32; sr as usize * 2];
        let mut rng: u32 = 42;
        for i in 0..noisy.len() {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = (((rng >> 8) as f32 / 8_388_608.0) - 1.0) * 0.04;
            let speech = if i > sr as usize / 2 && i < (sr as usize * 3) / 2 {
                0.35 * (2.0 * std::f32::consts::PI * 500.0 * i as f32 / sr as f32).sin()
            } else {
                0.0
            };
            noisy[i] = n + speech;
        }
        let cfg = VoiceIsolationConfig { enabled: true, ..Default::default() };
        let cleaned = isolate_voice_mono(&noisy, sr, cfg);
        let quiet_in: f32 = noisy[2048..16384].iter().map(|x| x * x).sum::<f32>().sqrt();
        let quiet_out: f32 = cleaned[2048..16384].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(quiet_out < quiet_in * 0.55, "Expected noise reduction in pause: {quiet_out} vs {quiet_in}");

        // 2. Dialogue Match 32-band LTAS
        let prof = compute_dialogue_profile(&cleaned, sr, 1);
        assert_eq!(prof.ltas_db.len(), 32);
        let mut target = cleaned.clone();
        match_dialogue_interleaved(&mut target, &prof, sr, 1, 0.8, true);

        // 3. Procedural DSP SFX & SQLite Index
        let tmp_dir = std::env::temp_dir().join("lumencut_sfx_test");
        let db = tmp_dir.join("index.sqlite");
        let cue = resolve_or_synthesize_sfx(&db, "whoosh", 0.6, &tmp_dir).unwrap();
        assert!(std::path::Path::new(&cue.file_path).exists());
        assert!(cue.peak_offset_s > 0.1 && cue.peak_offset_s < 0.5);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn deepfilternet3_onnx_resamples_44100_and_48000_mono_and_stereo() {
        let cfg = VoiceIsolationConfig {
            enabled: true,
            attenuation_limit_db: 35.0,
            pause_gate_extra_db: 20.0,
            dry_wet_mix: 1.0,
        };
        for &sr in &[44_100u32, 48_000u32] {
            for &ch in &[1u32, 2u32] {
                let n_frames = sr as usize; // 1.0 second
                let mut buf = vec![0.0f32; n_frames * ch as usize];
                let mut rng: u32 = 1337 + sr + ch;
                for i in 0..n_frames {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    let noise = (((rng >> 8) as f32 / 8_388_608.0) - 1.0) * 0.05;
                    let sig = if i > n_frames / 3 && i < (n_frames * 2) / 3 {
                        0.25 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / sr as f32).sin()
                    } else {
                        0.0
                    };
                    for c in 0..ch as usize {
                        buf[i * ch as usize + c] = noise + sig;
                    }
                }
                let quiet_in: f32 = buf[2048 * ch as usize..10_000 * ch as usize]
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt();
                let rep = isolate_voice_interleaved_with_report(&mut buf, sr, ch, cfg, false);
                assert_eq!(rep.engine_used, "deepfilternet3_onnx");
                assert_eq!(rep.resampled_to_48khz, sr != 48_000);
                assert_eq!(buf.len(), n_frames * ch as usize);
                assert!(buf.iter().all(|x| x.is_finite()));
                let quiet_out: f32 = buf[2048 * ch as usize..10_000 * ch as usize]
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt();
                assert!(
                    quiet_out < quiet_in * 0.25,
                    "DeepFilterNet3 ONNX must strongly suppress noise at {sr}Hz/{ch}ch: {quiet_out} vs {quiet_in}"
                );
            }
        }

        // Micro-check 1: dry_wet_mix < 1.0 preserves exact 0-sample lag alignment (no 30ms comb-filter echo!)
        let sr = 48_000u32;
        let n = sr as usize;
        let mut dry = vec![0.0f32; n];
        for i in 12_000..36_000 {
            let t = i as f32 / sr as f32;
            dry[i] = 0.40 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.20 * (2.0 * std::f32::consts::PI * 880.0 * t).sin();
        }
        let mut blended = dry.clone();
        let blend_cfg = VoiceIsolationConfig {
            enabled: true,
            attenuation_limit_db: 25.0,
            pause_gate_extra_db: 20.0,
            dry_wet_mix: 0.5,
        };
        let rep_b = isolate_voice_interleaved_with_report(&mut blended, sr, 1, blend_cfg, false);
        assert_eq!(rep_b.delay_compensated_samples, 1440);
        // Cross-correlate blended vs dry at lags -32..+32 and lag +1440: peak MUST be near lag 0, NOT 1440!
        let corr_at = |lag: isize| -> f64 {
            let mut s = 0.0f64;
            for i in 14_000..34_000 {
                let j = (i as isize + lag) as usize;
                s += (dry[i] as f64) * (blended[j] as f64);
            }
            s
        };
        let c0 = corr_at(0);
        let c_delay = corr_at(1440).abs();
        assert!(
            c0 > c_delay * 3.0,
            "dry_wet_mix=0.5 must be aligned at lag 0 (not 1440-sample delay): corr(0)={c0:.2} vs corr(1440)={c_delay:.2}"
        );

        // Micro-check 2: attenuation_limit_db actively configures DeepFilterNet3 attenuation (6 dB vs 40 dB)
        let mut noisy_a = vec![0.0f32; n];
        let mut rng: u32 = 9001;
        for i in 0..n {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (((rng >> 8) as f32 / 8_388_608.0) - 1.0) * 0.06;
            let speech = if i > 18_000 && i < 30_000 {
                0.28 * (2.0 * std::f32::consts::PI * 350.0 * i as f32 / sr as f32).sin()
            } else {
                0.0
            };
            noisy_a[i] = noise + speech;
        }
        let mut noisy_b = noisy_a.clone();
        isolate_voice_interleaved_with_report(
            &mut noisy_a,
            sr,
            1,
            VoiceIsolationConfig { enabled: true, attenuation_limit_db: 6.0, pause_gate_extra_db: 0.0, dry_wet_mix: 1.0 },
            false,
        );
        isolate_voice_interleaved_with_report(
            &mut noisy_b,
            sr,
            1,
            VoiceIsolationConfig { enabled: true, attenuation_limit_db: 40.0, pause_gate_extra_db: 0.0, dry_wet_mix: 1.0 },
            false,
        );
        let rms_6db: f32 = noisy_a[2048..14_000].iter().map(|x| x * x).sum::<f32>().sqrt();
        let rms_40db: f32 = noisy_b[2048..14_000].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            rms_40db < rms_6db * 0.45,
            "attenuation_limit_db=40dB must suppress noise much harder than 6dB: rms_40db={rms_40db:.4} vs rms_6db={rms_6db:.4}"
        );
    }

    #[test]
    fn v140_tactile_foley_sfx_generators_produce_clean_non_clipping_transients() {
        for (cue, dur) in [
            ("ui_tap_glass", 0.22),
            ("glass_whoosh", 0.45),
            ("electric_zap", 0.75),
            ("power_hum_bloom", 0.90),
            ("whip_pan_whoosh", 0.40),
        ] {
            let (samples, peak_s) = synthesize_procedural_sfx_stereo(cue, dur, 48_000);
            assert!(samples.len() > 2000 && peak_s >= 0.0 && peak_s <= dur);
            let max_abs = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
            let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
            assert!(max_abs > 0.20 && max_abs <= 0.98, "{cue} peak out of range: {max_abs}");
            assert!(rms > 0.02, "{cue} RMS too quiet: {rms}");
        }
    }
}
