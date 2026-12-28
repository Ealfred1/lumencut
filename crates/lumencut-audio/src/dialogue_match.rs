use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

pub const LTAS_BANDS: usize = 32;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialogueProfile {
    pub ltas_db: Vec<f32>,
    pub room_tone_rms: f32,
}

fn band_edges_hz() -> [f32; LTAS_BANDS + 1] {
    let f_min = 80.0_f32;
    let f_max = 12_000.0_f32;
    let ratio = (f_max / f_min).powf(1.0 / LTAS_BANDS as f32);
    let mut edges = [0.0_f32; LTAS_BANDS + 1];
    let mut f = f_min;
    for e in &mut edges {
        *e = f;
        f *= ratio;
    }
    edges
}

/// Compute a 32-band logarithmic Long-Term Average Spectrum (LTAS) over active speech frames
/// plus the quietest 10th-percentile room-tone RMS floor.
pub fn compute_dialogue_profile(samples: &[f32], sample_rate: u32, channels: u32) -> DialogueProfile {
    let ch = channels.max(1) as usize;
    let frames = samples.len() / ch;
    let mono: Vec<f32> = (0..frames).map(|i| samples[i * ch]).collect();
    let fft_size = 1024usize;
    let hop = 512usize;
    let mut ltas = vec![-60.0_f32; LTAS_BANDS];
    if mono.len() < fft_size {
        return DialogueProfile { ltas_db: ltas, room_tone_rms: 0.001 };
    }

    let mut planner = FftPlanner::<f32>::new();
    let fwd = planner.plan_fft_forward(fft_size);
    let hann: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / fft_size as f32).cos()))
        .collect();
    let edges = band_edges_hz();

    let mut band_acc = vec![0.0_f64; LTAS_BANDS];
    let mut active_count = 0usize;
    let mut frame_rms_list: Vec<f32> = Vec::new();
    let mut spec = vec![Complex::new(0.0_f32, 0.0_f32); fft_size];

    let mut pos = 0;
    while pos + fft_size <= mono.len() {
        let slice = &mono[pos..pos + fft_size];
        let rms = (slice.iter().map(|&x| x * x).sum::<f32>() / fft_size as f32).sqrt();
        frame_rms_list.push(rms);

        if rms > 0.015 {
            for i in 0..fft_size {
                spec[i] = Complex::new(slice[i] * hann[i], 0.0);
            }
            fwd.process(&mut spec);
            for b_idx in 0..LTAS_BANDS {
                let lo = ((edges[b_idx] / sample_rate as f32) * fft_size as f32).floor() as usize;
                let hi = (((edges[b_idx + 1] / sample_rate as f32) * fft_size as f32).ceil() as usize)
                    .clamp(lo + 1, fft_size / 2);
                let mut e = 0.0_f64;
                for k in lo..hi {
                    e += spec[k].norm_sqr() as f64;
                }
                band_acc[b_idx] += e / (hi - lo).max(1) as f64;
            }
            active_count += 1;
        }
        pos += hop;
    }

    if active_count > 0 {
        for b_idx in 0..LTAS_BANDS {
            let avg = (band_acc[b_idx] / active_count as f64).max(1e-12);
            ltas[b_idx] = (10.0 * avg.log10()) as f32;
        }
    }

    frame_rms_list.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p10 = if frame_rms_list.is_empty() {
        0.001
    } else {
        frame_rms_list[(frame_rms_list.len() / 10).min(frame_rms_list.len() - 1)].clamp(0.0005, 0.03)
    };

    DialogueProfile {
        ltas_db: ltas,
        room_tone_rms: p10,
    }
}

/// Apply 32-band LTAS matching EQ (`strength` in 0..1, clamped to ±6 dB per band) and subtle
/// silent-frame room-tone continuity fill so multi-location / AI clips match seamlessly.
pub fn match_dialogue_interleaved(
    target_samples: &mut [f32],
    reference: &DialogueProfile,
    sample_rate: u32,
    channels: u32,
    eq_strength: f32,
    fill_room_tone: bool,
) {
    if target_samples.is_empty() {
        return;
    }
    let tgt_profile = compute_dialogue_profile(target_samples, sample_rate, channels);
    let ch = channels.max(1) as usize;
    let frames = target_samples.len() / ch;
    let fft_size = 1024usize;
    let hop = 512usize;
    if frames < fft_size {
        return;
    }

    // Compute smooth per-band delta EQ (normalized around mean difference so overall volume stays steady)
    let mut deltas = [0.0_f32; LTAS_BANDS];
    let mut mean_d = 0.0_f32;
    for i in 0..LTAS_BANDS {
        let r = reference.ltas_db.get(i).copied().unwrap_or(-40.0);
        let t = tgt_profile.ltas_db.get(i).copied().unwrap_or(-40.0);
        deltas[i] = (r - t).clamp(-12.0, 12.0);
        mean_d += deltas[i];
    }
    mean_d /= LTAS_BANDS as f32;

    let mut band_gain_lin = [1.0_f32; LTAS_BANDS];
    let s = eq_strength.clamp(0.0, 1.0);
    for i in 0..LTAS_BANDS {
        let eq_db = ((deltas[i] - mean_d) * s).clamp(-6.0, 6.0);
        band_gain_lin[i] = 10.0_f32.powf(eq_db / 20.0);
    }

    // Map 32 bands -> per-bin gain lookup table
    let edges = band_edges_hz();
    let bins = fft_size / 2 + 1;
    let mut bin_gain = vec![1.0_f32; bins];
    for b in 0..bins {
        let hz = (b as f32 / fft_size as f32) * sample_rate as f32;
        for i in 0..LTAS_BANDS {
            if hz >= edges[i] && hz <= edges[i + 1] {
                bin_gain[b] = band_gain_lin[i];
                break;
            }
        }
    }

    let mut planner = FftPlanner::<f32>::new();
    let fwd = planner.plan_fft_forward(fft_size);
    let inv = planner.plan_fft_inverse(fft_size);
    let hann: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / fft_size as f32).cos()))
        .collect();

    for c in 0..ch {
        let mono: Vec<f32> = (0..frames).map(|i| target_samples[i * ch + c]).collect();
        let mut out = vec![0.0_f32; frames];
        let mut norm = vec![0.0_f32; frames];
        let mut spec = vec![Complex::new(0.0_f32, 0.0_f32); fft_size];

        let mut pos = 0;
        while pos + fft_size <= frames {
            for i in 0..fft_size {
                spec[i] = Complex::new(mono[pos + i] * hann[i], 0.0);
            }
            fwd.process(&mut spec);
            for b in 0..bins {
                let g = bin_gain[b];
                spec[b] *= g;
                if b > 0 && b < fft_size / 2 {
                    spec[fft_size - b] *= g;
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

        // Apply optional pink-shaped room-tone fill ONLY inside dead-silent frames (< 0.002 RMS)
        let mut lp_state = 0.0_f32;
        let mut rng: u32 = 0x5A17_9C21 ^ (c as u32 * 0x9E37);
        let target_room = reference.room_tone_rms.clamp(0.0005, 0.006);

        for i in 0..frames {
            let mut v = if norm[i] > 1e-6 { out[i] / norm[i] } else { mono[i] };
            if fill_room_tone && v.abs() < 0.0018 {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                let white = ((rng >> 8) as f32 / 8_388_608.0) - 1.0;
                lp_state = 0.92 * lp_state + 0.08 * white;
                v += lp_state * target_room * 2.5;
            }
            target_samples[i * ch + c] = v;
        }
    }
}
