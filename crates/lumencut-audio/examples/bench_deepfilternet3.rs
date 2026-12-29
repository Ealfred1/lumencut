use lumencut_audio::{
    isolate_voice_interleaved_with_report, read_wav_f32, VoiceIsolationConfig,
};
use std::path::PathBuf;
use std::time::Instant;

fn snr_db(clean: &[f32], est: &[f32]) -> f64 {
    let n = clean.len().min(est.len());
    let sig_e: f64 = clean[..n].iter().map(|&x| (x as f64) * (x as f64)).sum();
    let err_e: f64 = clean[..n]
        .iter()
        .zip(&est[..n])
        .map(|(&c, &e)| {
            let d = (c as f64) - (e as f64);
            d * d
        })
        .sum();
    10.0 * (sig_e.max(1e-12) / err_e.max(1e-12)).log10()
}

/// Scale-Invariant Signal-to-Distortion Ratio (SI-SDR, Le Roux et al. 2019) in dB.
fn si_sdr_db(clean: &[f32], est: &[f32]) -> f64 {
    let n = clean.len().min(est.len());
    let dot: f64 = clean[..n]
        .iter()
        .zip(&est[..n])
        .map(|(&c, &e)| (c as f64) * (e as f64))
        .sum();
    let ref_e: f64 = clean[..n].iter().map(|&c| (c as f64) * (c as f64)).sum::<f64>().max(1e-12);
    let alpha = dot / ref_e;
    let target_e: f64 = clean[..n]
        .iter()
        .map(|&c| {
            let t = alpha * (c as f64);
            t * t
        })
        .sum();
    let noise_e: f64 = clean[..n]
        .iter()
        .zip(&est[..n])
        .map(|(&c, &e)| {
            let d = (e as f64) - alpha * (c as f64);
            d * d
        })
        .sum();
    10.0 * (target_e.max(1e-12) / noise_e.max(1e-12)).log10()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let clean_path = PathBuf::from(&args[1]);
    let noisy_path = PathBuf::from(&args[2]);

    let (clean, sr_c, ch_c) = read_wav_f32(&clean_path).expect("read clean wav");
    let (noisy, sr_n, ch_n) = read_wav_f32(&noisy_path).expect("read noisy wav");
    assert_eq!(sr_c, sr_n);
    assert_eq!(ch_c, ch_n);
    let dur_s = (noisy.len() as f64) / ((sr_n * ch_n) as f64);

    let cfg = VoiceIsolationConfig {
        enabled: true,
        attenuation_limit_db: 100.0,
        pause_gate_extra_db: 20.0,
        dry_wet_mix: 1.0,
    };

    let raw_snr = snr_db(&clean, &noisy);
    let raw_sisdr = si_sdr_db(&clean, &noisy);

    // 1. Pure-Rust STFT Wiener Fallback
    let mut wiener_buf = noisy.clone();
    let t_w = Instant::now();
    let rep_w = isolate_voice_interleaved_with_report(&mut wiener_buf, sr_n, ch_n, cfg, true);
    let wiener_s = t_w.elapsed().as_secs_f64();
    let wiener_snr = snr_db(&clean, &wiener_buf);
    let wiener_sisdr = si_sdr_db(&clean, &wiener_buf);

    // 2. Real DeepFilterNet3 ONNX (tract-onnx)
    let mut df3_buf = noisy.clone();
    let t_d = Instant::now();
    let rep_d = isolate_voice_interleaved_with_report(&mut df3_buf, sr_n, ch_n, cfg, false);
    let df3_s = t_d.elapsed().as_secs_f64();
    let df3_snr = snr_db(&clean, &df3_buf);
    let df3_sisdr = si_sdr_db(&clean, &df3_buf);

    println!(
        "VOICE_ISO_BENCH | sr={}Hz | ch={} | dur={:.2}s | resampled_to_48k={}",
        sr_n, ch_n, dur_s, rep_d.resampled_to_48khz
    );
    println!(
        "  RAW_NOISY          | SNR={:6.2} dB | SI-SDR={:6.2} dB",
        raw_snr, raw_sisdr
    );
    println!(
        "  STFT_WIENER_FALLBK | SNR={:6.2} dB ({:+5.2} dB) | SI-SDR={:6.2} dB ({:+5.2} dB) | time={:.3}s | RTF={:.4} | engine={}",
        wiener_snr,
        wiener_snr - raw_snr,
        wiener_sisdr,
        wiener_sisdr - raw_sisdr,
        wiener_s,
        wiener_s / dur_s,
        rep_w.engine_used
    );
    println!(
        "  DEEPFILTERNET3_ONX | SNR={:6.2} dB ({:+5.2} dB) | SI-SDR={:6.2} dB ({:+5.2} dB) | time={:.3}s | RTF={:.4} | engine={} | weights={} | delay={}samp | avg_lsnr={:?}",
        df3_snr,
        df3_snr - raw_snr,
        df3_sisdr,
        df3_sisdr - raw_sisdr,
        df3_s,
        df3_s / dur_s,
        rep_d.engine_used,
        rep_d.weights_source,
        rep_d.delay_compensated_samples,
        rep_d.avg_lsnr_db
    );
}
