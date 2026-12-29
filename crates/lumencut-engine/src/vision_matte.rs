use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

const VISION_MATTE_SWIFT_SRC: &str = include_str!("vision_matte.swift");
const VISION_MATTE_VERSION: &str = "v1.4.0";

const VISION_LANDMARKS_SWIFT_SRC: &str = include_str!("vision_landmarks.swift");
const VISION_LANDMARKS_VERSION: &str = "v1.4.0";

fn compile_cached_swift_helper(name: &str, version: &str, src: &str) -> Result<PathBuf> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (name, version, src);
        return Err(anyhow!("Native Apple Vision helpers are macOS-only"));
    }

    #[cfg(target_os = "macos")]
    {
        let bin_dir = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".lumencut")
            .join("bin");
        std::fs::create_dir_all(&bin_dir)?;
        let bin_path = bin_dir.join(format!("{name}-{version}"));
        if bin_path.exists() {
            return Ok(bin_path);
        }

        let src_path = bin_dir.join(format!("{name}-{version}.swift"));
        std::fs::write(&src_path, src)
            .with_context(|| format!("Write {}", src_path.display()))?;

        let status = Command::new("swiftc")
            .args([
                "-O",
                src_path.to_str().unwrap_or(""),
                "-o",
                bin_path.to_str().unwrap_or(""),
            ])
            .status()
            .with_context(|| format!("Failed to launch swiftc for {name}"))?;
        if !status.success() {
            return Err(anyhow!("swiftc failed compiling {name} (exit {:?})", status.code()));
        }
        Ok(bin_path)
    }
}

/// Ensure the native macOS Apple Neural Engine foreground/person/hand-gated matte binary is compiled & cached.
pub fn ensure_vision_matte_binary() -> Result<PathBuf> {
    compile_cached_swift_helper("lumencut-vision-matte", VISION_MATTE_VERSION, VISION_MATTE_SWIFT_SRC)
}

/// Ensure the native macOS Apple Neural Engine 21-point hand & face landmark tracker binary is compiled & cached.
pub fn ensure_vision_landmarks_binary() -> Result<PathBuf> {
    compile_cached_swift_helper("lumencut-vision-landmarks", VISION_LANDMARKS_VERSION, VISION_LANDMARKS_SWIFT_SRC)
}

/// Generate a per-frame moving segmentation mask video (`.mp4`, intra-only H.264) on Apple Neural Engine.
/// Modes: `"person_accurate"` | `"foreground_instance"` (macOS 14+ top-down hands!) | `"hand_gated"` (hand+forearm hull intersected).
pub fn extract_foreground_matte(source_video: &Path, out_mask_mp4: &Path, mode: &str) -> Result<String> {
    let bin = ensure_vision_matte_binary()?;
    if let Some(parent) = out_mask_mp4.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let clean_mode = match mode {
        "foreground_instance" | "hand_gated" | "person_accurate" => mode,
        _ => "person_accurate",
    };
    let out = Command::new(&bin)
        .args([
            "video",
            source_video.to_str().ok_or_else(|| anyhow!("Invalid source video path"))?,
            out_mask_mp4.to_str().ok_or_else(|| anyhow!("Invalid mask output path"))?,
            clean_mode,
        ])
        .output()
        .context("Failed running lumencut-vision-matte video")?;
    if !out.status.success() {
        return Err(anyhow!(
            "lumencut-vision-matte video ({clean_mode}) failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Backwards-compatible helper defaulting to `person_accurate`.
pub fn generate_video_person_mask(source_video: &Path, out_mask_mp4: &Path) -> Result<PathBuf> {
    extract_foreground_matte(source_video, out_mask_mp4, "person_accurate")?;
    Ok(out_mask_mp4.to_path_buf())
}

/// Generate a single-frame high-accuracy mask PNG on Apple Neural Engine (`person_accurate` | `foreground_instance` | `hand_gated`).
pub fn extract_image_foreground_matte(source_img: &Path, out_mask_png: &Path, mode: &str) -> Result<String> {
    let bin = ensure_vision_matte_binary()?;
    if let Some(parent) = out_mask_png.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let clean_mode = match mode {
        "foreground_instance" | "hand_gated" | "person_accurate" => mode,
        _ => "person_accurate",
    };
    let out = Command::new(&bin)
        .args([
            "image",
            source_img.to_str().ok_or_else(|| anyhow!("Invalid source image path"))?,
            out_mask_png.to_str().ok_or_else(|| anyhow!("Invalid mask output path"))?,
            clean_mode,
        ])
        .output()
        .context("Failed running lumencut-vision-matte image")?;
    if !out.status.success() {
        return Err(anyhow!(
            "lumencut-vision-matte image ({clean_mode}) failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Backwards-compatible single-frame person mask helper.
pub fn generate_image_person_mask(source_img: &Path, out_mask_png: &Path) -> Result<PathBuf> {
    extract_image_foreground_matte(source_img, out_mask_png, "person_accurate")?;
    Ok(out_mask_png.to_path_buf())
}

/// Run single-pass Apple Neural Engine 21-point hand pose + face/pupil landmark detection with One-Euro smoothing
/// and automatic tap/swipe gesture event extraction, writing `.landmarks.json`.
pub fn detect_hand_and_face_landmarks(
    source_video: &Path,
    out_json: &Path,
    detect_hands: bool,
    detect_face: bool,
    smoothing_beta: f32,
) -> Result<serde_json::Value> {
    let bin = ensure_vision_landmarks_binary()?;
    if let Some(parent) = out_json.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let out = Command::new(&bin)
        .args([
            source_video.to_str().ok_or_else(|| anyhow!("Invalid source video path"))?,
            out_json.to_str().ok_or_else(|| anyhow!("Invalid output json path"))?,
            if detect_hands { "1" } else { "0" },
            if detect_face { "1" } else { "0" },
            &format!("{:.4}", smoothing_beta.max(0.0)),
        ])
        .output()
        .context("Failed running lumencut-vision-landmarks")?;
    if !out.status.success() {
        return Err(anyhow!(
            "lumencut-vision-landmarks failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let txt = std::fs::read_to_string(out_json)
        .with_context(|| format!("Read {}", out_json.display()))?;
    let val: serde_json::Value = serde_json::from_str(&txt)?;
    Ok(val)
}
