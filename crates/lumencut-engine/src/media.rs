use anyhow::{anyhow, Context, Result};
use image::RgbaImage;
use lumencut_scene::MediaAsset;
use std::path::{Path, PathBuf};
use std::process::Command;
use uuid::Uuid;

/// Probe any video/audio file using local `ffprobe` to populate MediaAsset metadata.
pub fn probe_media(path: &Path, is_reference: bool) -> Result<MediaAsset> {
    if !path.exists() {
        return Err(anyhow!("Media file not found: {}", path.display()));
    }
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .context("Failed to execute ffprobe (ensure ffmpeg/ffprobe is installed)")?;

    if !output.status.success() {
        return Err(anyhow!(
            "ffprobe failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let val: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let streams = val
        .get("streams")
        .and_then(|s| s.as_array())
        .ok_or_else(|| anyhow!("No streams in ffprobe output"))?;

    let vstream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("video"));
    let has_audio = streams
        .iter()
        .any(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("audio"));

    let width = vstream
        .and_then(|v| v.get("width"))
        .and_then(|x| x.as_u64())
        .unwrap_or(1920) as u32;
    let height = vstream
        .and_then(|v| v.get("height"))
        .and_then(|x| x.as_u64())
        .unwrap_or(1080) as u32;
    let fps = vstream
        .and_then(|v| v.get("avg_frame_rate"))
        .and_then(|x| x.as_str())
        .map(parse_fraction)
        .filter(|&f| f > 0.0)
        .unwrap_or(30.0);
    let duration_s = val
        .pointer("/format/duration")
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    let codec = vstream
        .and_then(|v| v.get("codec_name"))
        .and_then(|x| x.as_str())
        .unwrap_or("unknown")
        .to_string();
    let pix_fmt = vstream
        .and_then(|v| v.get("pix_fmt"))
        .and_then(|x| x.as_str())
        .unwrap_or("yuv420p");
    let bit_depth = if pix_fmt.contains("10") {
        10
    } else if pix_fmt.contains("12") {
        12
    } else {
        8
    };
    let color_primaries = vstream
        .and_then(|v| v.get("color_primaries"))
        .and_then(|x| x.as_str())
        .unwrap_or("bt709")
        .to_string();

    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "clip".to_string());

    Ok(MediaAsset {
        id: format!("asset_{}", &Uuid::new_v4().to_string()[..8]),
        name,
        source_path: path.to_string_lossy().to_string(),
        proxy_path: None,
        width,
        height,
        fps,
        duration_s,
        bit_depth,
        codec,
        color_primaries,
        has_audio,
        is_reference,
    })
}

/// Generate a fast 720p intraframe scrub proxy (instant random-access scrubbing on 8 GB laptops).
pub fn generate_scrub_proxy(source: &Path, proxy_dir: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(proxy_dir)?;
    let stem = source
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "clip".to_string());
    let out_path = proxy_dir.join(format!("{stem}_proxy720.mov"));

    // Intraframe MJPEG/ProRes proxy for zero-GOP scrub latency
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
        ])
        .arg(source)
        .args([
            "-vf",
            "scale='min(1280,iw)':-2",
            "-c:v",
            "mjpeg",
            "-q:v",
            "5",
            "-g",
            "1",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(&out_path)
        .status()
        .context("Failed to spawn ffmpeg for proxy generation")?;

    if !status.success() {
        return Err(anyhow!("Proxy generation failed for {}", source.display()));
    }
    Ok(out_path)
}

/// Extract a single RGBA frame at `time_s` using FFmpeg.
pub fn extract_frame_rgba(source: &Path, time_s: f64, max_width: u32) -> Result<RgbaImage> {
    let scale_filter = format!("scale='min({max_width},iw)':-2");
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-ss",
            &format!("{time_s:.3}"),
            "-i",
        ])
        .arg(source)
        .args([
            "-frames:v",
            "1",
            "-vf",
            &scale_filter,
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ])
        .output()
        .context("Failed to execute ffmpeg frame extract")?;

    if !output.status.success() || output.stdout.is_empty() {
        return Err(anyhow!(
            "FFmpeg frame extraction failed at {time_s:.3}s: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let img = image::load_from_memory(&output.stdout)?.to_rgba8();
    Ok(img)
}

/// Extract stereo 48 kHz 32-bit float WAV from a video/audio file for `lumencut-audio` analysis.
pub fn extract_audio_wav(source: &Path, out_wav: &Path) -> Result<()> {
    let status = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(source)
        .args(["-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_f32le"])
        .arg(out_wav)
        .status()
        .context("Failed to spawn ffmpeg for audio extraction")?;
    if !status.success() {
        return Err(anyhow!("FFmpeg audio extraction failed for {}", source.display()));
    }
    Ok(())
}

/// Export a graded/composited frame sequence or source clip to 10-bit H.265/HEVC or ProRes 422 HQ via native FFmpeg.
pub fn export_10bit_master_from_source(
    source: &Path,
    output_mp4: &Path,
    vf_chain: Option<&str>,
    af_chain: Option<&str>,
    use_10bit: bool,
) -> Result<()> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error", "-i"]).arg(source);
    if let Some(vf) = vf_chain {
        if !vf.is_empty() {
            cmd.args(["-vf", vf]);
        }
    }
    if let Some(af) = af_chain {
        if !af.is_empty() {
            cmd.args(["-af", af]);
        }
    }
    if use_10bit {
        cmd.args([
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv420p10le",
            "-crf",
            "18",
            "-tag:v",
            "hvc1",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
        ]);
    } else {
        cmd.args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]);
    }
    cmd.args(["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart"])
        .arg(output_mp4);

    let status = cmd.status().context("Failed to execute ffmpeg master export")?;
    if !status.success() {
        return Err(anyhow!("FFmpeg master export failed for {}", output_mp4.display()));
    }
    Ok(())
}

fn parse_fraction(s: &str) -> f64 {
    if let Some((a, b)) = s.split_once('/') {
        let num = a.parse::<f64>().unwrap_or(0.0);
        let den = b.parse::<f64>().unwrap_or(1.0);
        if den > 0.0 { num / den } else { 0.0 }
    } else {
        s.parse::<f64>().unwrap_or(0.0)
    }
}
