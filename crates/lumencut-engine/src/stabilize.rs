use anyhow::{anyhow, Result};
use lumencut_scene::{AnimatedTransform, EasingKind, Keyframe, KeyframeTrack};
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone)]
pub struct StabilizationReport {
    pub frames_analyzed: usize,
    pub max_jitter_px: f32,
    pub adaptive_scale: f32,
    pub transform: AnimatedTransform,
}

/// Native Rust video camera-path stabilizer (DaVinci/CapCut parity):
/// Estimates frame-to-frame camera translation on low-res 160x90 luma proxies,
/// smooths the cumulative trajectory with a Gaussian low-pass filter, and builds
/// a smooth `AnimatedTransform` with adaptive overscan crop (`<= max_crop_pct`).
pub fn analyze_and_stabilize_clip(
    source_video: &Path,
    in_s: f64,
    duration_s: f64,
    smoothness: f32,
    max_crop_pct: f32,
    out_width: u32,
    out_height: u32,
) -> Result<StabilizationReport> {
    let pw: usize = 160;
    let ph: usize = 90;
    let sample_fps = 12.0_f64;

    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-ss",
            &format!("{in_s:.3}"),
            "-t",
            &format!("{:.3}", duration_s.max(0.5)),
            "-i",
            source_video.to_str().ok_or_else(|| anyhow!("Invalid video path"))?,
            "-vf",
            &format!("fps={sample_fps},scale={pw}:{ph}"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ])
        .output()?;

    let frame_bytes = pw * ph;
    let n_frames = out.stdout.len() / frame_bytes;
    if n_frames < 2 {
        return Ok(StabilizationReport {
            frames_analyzed: n_frames,
            max_jitter_px: 0.0,
            adaptive_scale: 1.0,
            transform: AnimatedTransform::default(),
        });
    }

    // Estimate per-step translation (dx, dy) via coarse-to-fine SAD block matching in center ROI
    let mut traj_x = vec![0.0_f32; n_frames];
    let mut traj_y = vec![0.0_f32; n_frames];
    let search_r: i32 = 8;

    for f in 1..n_frames {
        let prev = &out.stdout[(f - 1) * frame_bytes..f * frame_bytes];
        let curr = &out.stdout[f * frame_bytes..(f + 1) * frame_bytes];
        let mut best_dx = 0i32;
        let mut best_dy = 0i32;
        let mut best_sad = u64::MAX;

        for dy in -search_r..=search_r {
            for dx in -search_r..=search_r {
                let mut sad = 0u64;
                // Sample inner grid (stride 2) for speed
                for y in (16..(ph - 16)).step_by(2) {
                    let sy = (y as i32 + dy) as usize;
                    for x in (20..(pw - 20)).step_by(2) {
                        let sx = (x as i32 + dx) as usize;
                        let a = prev[y * pw + x] as i32;
                        let b = curr[sy * pw + sx] as i32;
                        sad += (a - b).unsigned_abs() as u64;
                    }
                }
                if sad < best_sad {
                    best_sad = sad;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }
        traj_x[f] = traj_x[f - 1] + best_dx as f32;
        traj_y[f] = traj_y[f - 1] + best_dy as f32;
    }

    // Smooth camera path with Gaussian kernel radius proportional to `smoothness`
    let radius = ((smoothness.clamp(0.1, 1.0) * 14.0).round() as usize).clamp(2, 16);
    let mut smooth_x = vec![0.0_f32; n_frames];
    let mut smooth_y = vec![0.0_f32; n_frames];
    let sigma = (radius as f32 * 0.45).max(1.0);

    for i in 0..n_frames {
        let lo = i.saturating_sub(radius);
        let hi = (i + radius).min(n_frames - 1);
        let mut wx = 0.0_f32;
        let mut wy = 0.0_f32;
        let mut wsum = 0.0_f32;
        for j in lo..=hi {
            let d = (j as f32 - i as f32) / sigma;
            let w = (-0.5 * d * d).exp();
            wx += traj_x[j] * w;
            wy += traj_y[j] * w;
            wsum += w;
        }
        smooth_x[i] = wx / wsum.max(1e-6);
        smooth_y[i] = wy / wsum.max(1e-6);
    }

    // Stabilization compensation in output pixels (clamped cleanly to max_crop_pct)
    let sx_to_out = out_width as f32 / pw as f32;
    let sy_to_out = out_height as f32 / ph as f32;
    let max_shift_x = out_width as f32 * (max_crop_pct.clamp(0.02, 0.20) * 0.45);
    let max_shift_y = out_height as f32 * (max_crop_pct.clamp(0.02, 0.20) * 0.45);

    let mut kf_x = Vec::with_capacity(n_frames);
    let mut kf_y = Vec::with_capacity(n_frames);
    let mut max_px = 0.0_f32;

    for i in 0..n_frames {
        let t_s = i as f64 / sample_fps;
        let cx = ((smooth_x[i] - traj_x[i]) * sx_to_out).clamp(-max_shift_x, max_shift_x);
        let cy = ((smooth_y[i] - traj_y[i]) * sy_to_out).clamp(-max_shift_y, max_shift_y);
        max_px = max_px.max(cx.abs()).max(cy.abs());
        kf_x.push(Keyframe { time_s: t_s, value: cx, easing: EasingKind::Linear });
        kf_y.push(Keyframe { time_s: t_s, value: cy, easing: EasingKind::Linear });
    }

    let req_crop = (2.0 * max_px / out_width.min(out_height).max(1) as f32).min(max_crop_pct.clamp(0.02, 0.20));
    let adaptive_scale = 1.0 + req_crop + 0.01;

    let transform = AnimatedTransform {
        x: KeyframeTrack { keyframes: kf_x },
        y: KeyframeTrack { keyframes: kf_y },
        scale: KeyframeTrack {
            keyframes: vec![Keyframe { time_s: 0.0, value: adaptive_scale, easing: EasingKind::Hold }],
        },
        ..Default::default()
    };

    Ok(StabilizationReport {
        frames_analyzed: n_frames,
        max_jitter_px: max_px,
        adaptive_scale,
        transform,
    })
}
