pub mod dsp;
pub mod metrics;

pub use dsp::{apply_highpass, normalize_loudness, spectral_sidechain_duck_mono};
pub use metrics::{analyze_audio_metrics, detect_beat_grid, AudioMetrics};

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
}
