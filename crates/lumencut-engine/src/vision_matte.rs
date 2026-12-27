use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

const VISION_MATTE_SWIFT_SRC: &str = include_str!("vision_matte.swift");
const VISION_MATTE_VERSION: &str = "v1.2.0";

/// Ensure the native macOS Apple Neural Engine person segmentation binary is compiled and cached.
/// Zero downloads, zero Python deps, hardware-accelerated on Apple Silicon ANE via Vision.framework.
pub fn ensure_vision_matte_binary() -> Result<PathBuf> {
    #[cfg(not(target_os = "macos"))]
    {
        return Err(anyhow!("Native Apple Vision person matting is macOS-only"));
    }

    #[cfg(target_os = "macos")]
    {
        let bin_dir = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".lumencut")
            .join("bin");
        std::fs::create_dir_all(&bin_dir)?;
        let bin_path = bin_dir.join(format!("lumencut-vision-matte-{VISION_MATTE_VERSION}"));
        if bin_path.exists() {
            return Ok(bin_path);
        }

        let src_path = bin_dir.join(format!("lumencut-vision-matte-{VISION_MATTE_VERSION}.swift"));
        std::fs::write(&src_path, VISION_MATTE_SWIFT_SRC)
            .with_context(|| format!("Write {}", src_path.display()))?;

        let status = Command::new("swiftc")
            .args([
                "-O",
                src_path.to_str().unwrap_or(""),
                "-o",
                bin_path.to_str().unwrap_or(""),
            ])
            .status()
            .context("Failed to launch swiftc for native Apple Vision person matting")?;
        if !status.success() {
            return Err(anyhow!("swiftc failed compiling lumencut-vision-matte (exit {:?})", status.code()));
        }
        Ok(bin_path)
    }
}

/// Generate a per-frame moving person segmentation mask video (`.mp4`, intra-only H.264)
/// directly on Apple Neural Engine (`VNGeneratePersonSegmentationRequest(.accurate)`).
pub fn generate_video_person_mask(source_video: &Path, out_mask_mp4: &Path) -> Result<PathBuf> {
    let bin = ensure_vision_matte_binary()?;
    if let Some(parent) = out_mask_mp4.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let out = Command::new(&bin)
        .args([
            "video",
            source_video.to_str().ok_or_else(|| anyhow!("Invalid source video path"))?,
            out_mask_mp4.to_str().ok_or_else(|| anyhow!("Invalid mask output path"))?,
        ])
        .output()
        .context("Failed running lumencut-vision-matte video")?;
    if !out.status.success() {
        return Err(anyhow!(
            "lumencut-vision-matte video failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(out_mask_mp4.to_path_buf())
}

/// Generate a single-frame high-accuracy person segmentation mask PNG on Apple Neural Engine.
pub fn generate_image_person_mask(source_img: &Path, out_mask_png: &Path) -> Result<PathBuf> {
    let bin = ensure_vision_matte_binary()?;
    if let Some(parent) = out_mask_png.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let out = Command::new(&bin)
        .args([
            "image",
            source_img.to_str().ok_or_else(|| anyhow!("Invalid source image path"))?,
            out_mask_png.to_str().ok_or_else(|| anyhow!("Invalid mask output path"))?,
        ])
        .output()
        .context("Failed running lumencut-vision-matte image")?;
    if !out.status.success() {
        return Err(anyhow!(
            "lumencut-vision-matte image failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(out_mask_png.to_path_buf())
}
