use anyhow::{anyhow, Context, Result};
use image::{Rgba, RgbaImage};
use lumencut_scene::{GraphicLayer, GraphicLayerKind};
use std::path::Path;
use taffy::prelude::*;
use tiny_skia::{Color, FillRule, Paint, PathBuilder, Pixmap, PixmapPaint, Transform};

/// Native Rust GPU-ready graphic/vector/caption compositor using Taffy + tiny-skia + resvg.
/// Composites Illustrator SVGs, transparent PNG cutout stickers, and kinetic captions directly onto
/// an RGBA frame—either in front of or behind a masked foreground subject (`behind_subject: true`).
pub fn composite_graphic_layers(
    base_rgba: &mut RgbaImage,
    subject_mask: Option<&RgbaImage>,
    layers: &[GraphicLayer],
    current_time_s: f64,
) -> Result<()> {
    let w = base_rgba.width();
    let h = base_rgba.height();
    if w == 0 || h == 0 || layers.is_empty() {
        return Ok(());
    }

    // Snapshot original foreground if any layer sits behind the subject
    let needs_subject_sandwich = subject_mask.is_some()
        && layers
            .iter()
            .any(|l| l.enabled && l.behind_subject && current_time_s >= l.start_s && current_time_s <= l.start_s + l.duration_s);
    let fg_backup = if needs_subject_sandwich {
        Some(base_rgba.clone())
    } else {
        None
    };

    let mut active: Vec<&GraphicLayer> = layers
        .iter()
        .filter(|l| l.enabled && current_time_s >= l.start_s && current_time_s <= l.start_s + l.duration_s)
        .collect();
    active.sort_by_key(|l| l.z_index);

    // Compute Taffy layout bounds for caption safe container
    let mut taffy: TaffyTree<()> = TaffyTree::new();
    let caption_box = taffy
        .new_leaf(Style {
            size: Size {
                width: Dimension::percent(0.82),
                height: Dimension::length(h as f32 * 0.14),
            },
            ..Default::default()
        })
        .map_err(|e| anyhow!("Taffy leaf error: {e:?}"))?;
    let root = taffy
        .new_with_children(
            Style {
                size: Size {
                    width: Dimension::length(w as f32),
                    height: Dimension::length(h as f32),
                },
                ..Default::default()
            },
            &[caption_box],
        )
        .map_err(|e| anyhow!("Taffy root error: {e:?}"))?;
    taffy
        .compute_layout(
            root,
            Size {
                width: AvailableSpace::Definite(w as f32),
                height: AvailableSpace::Definite(h as f32),
            },
        )
        .map_err(|e| anyhow!("Taffy compute error: {e:?}"))?;
    let box_layout = *taffy
        .layout(caption_box)
        .map_err(|e| anyhow!("Taffy layout lookup error: {e:?}"))?;

    // Separate behind-subject vs in-front-of-subject layers
    for pass_behind in [true, false] {
        let mut pixmap = Pixmap::new(w, h).ok_or_else(|| anyhow!("Failed to allocate tiny-skia Pixmap"))?;
        let mut drew_any = false;

        for layer in &active {
            if layer.behind_subject != pass_behind {
                continue;
            }
            let progress = ((current_time_s - layer.start_s) / layer.duration_s.max(0.01)) as f32;
            // Subtle spring pop-in overshoot over first 140ms
            let elapsed = (current_time_s - layer.start_s) as f32;
            let spring_scale = if elapsed < 0.14 && layer.animation_preset != "none" {
                let t = elapsed / 0.14;
                0.84 + 0.16 * (1.0 - (1.0 - t).powi(3)) + (t * std::f32::consts::PI).sin() * 0.04
            } else {
                1.0
            };
            let eff_scale = (layer.scale * spring_scale).max(0.05);

            match layer.kind {
                GraphicLayerKind::SvgVector => {
                    if let Some(path) = &layer.asset_path {
                        if Path::new(path).exists() {
                            draw_svg_onto_pixmap(&mut pixmap, Path::new(path), layer.x_norm, layer.y_norm, eff_scale, layer.opacity)?;
                            drew_any = true;
                        }
                    }
                }
                GraphicLayerKind::CutoutSticker => {
                    if let Some(path) = &layer.asset_path {
                        if Path::new(path).exists() {
                            draw_png_sticker(&mut pixmap, Path::new(path), layer.x_norm, layer.y_norm, eff_scale, layer.opacity)?;
                            drew_any = true;
                        }
                    }
                }
                GraphicLayerKind::KineticCaption | GraphicLayerKind::MotionTemplate => {
                    draw_kinetic_caption_banner(
                        &mut pixmap,
                        layer,
                        box_layout.size.width,
                        box_layout.size.height,
                        eff_scale,
                        progress,
                    );
                    drew_any = true;
                }
            }
        }

        if drew_any {
            alpha_blend_pixmap_onto_rgba(base_rgba, &pixmap);
        }

        // After drawing behind-subject layers, restore foreground subject pixels via mask
        if pass_behind {
            if let (Some(fg), Some(mask)) = (&fg_backup, subject_mask) {
                for y in 0..h {
                    for x in 0..w {
                        let m = mask.get_pixel(x.min(mask.width() - 1), y.min(mask.height() - 1))[0] as f32 / 255.0;
                        if m > 0.02 {
                            let dst = base_rgba.get_pixel(x, y);
                            let src = fg.get_pixel(x, y);
                            let blended = Rgba([
                                lerp_u8(dst[0], src[0], m),
                                lerp_u8(dst[1], src[1], m),
                                lerp_u8(dst[2], src[2], m),
                                255,
                            ]);
                            base_rgba.put_pixel(x, y, blended);
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

fn draw_svg_onto_pixmap(
    pixmap: &mut Pixmap,
    svg_path: &Path,
    x_norm: f32,
    y_norm: f32,
    scale: f32,
    opacity: f32,
) -> Result<()> {
    let data = std::fs::read(svg_path).with_context(|| format!("Read SVG {}", svg_path.display()))?;
    let opt = resvg::usvg::Options::default();
    let tree = resvg::usvg::Tree::from_data(&data, &opt, &resvg::usvg::Resolvers::default())?;
    let sz = tree.size();
    let tx = x_norm * pixmap.width() as f32 - (sz.width() * scale) * 0.5;
    let ty = y_norm * pixmap.height() as f32 - (sz.height() * scale) * 0.5;
    let mut tmp = Pixmap::new(pixmap.width(), pixmap.height()).ok_or_else(|| anyhow!("SVG pixmap alloc"))?;
    resvg::render(&tree, Transform::from_scale(scale, scale).post_translate(tx, ty), &mut tmp.as_mut());
    let mut paint = PixmapPaint::default();
    paint.opacity = opacity.clamp(0.0, 1.0);
    pixmap.draw_pixmap(0, 0, tmp.as_ref(), &paint, Transform::identity(), None);
    Ok(())
}

fn draw_png_sticker(
    pixmap: &mut Pixmap,
    png_path: &Path,
    x_norm: f32,
    y_norm: f32,
    scale: f32,
    opacity: f32,
) -> Result<()> {
    let img = image::open(png_path)
        .with_context(|| format!("Open sticker {}", png_path.display()))?
        .to_rgba8();
    let mut sticker = Pixmap::new(img.width(), img.height()).ok_or_else(|| anyhow!("Sticker pixmap alloc"))?;
    for (dst, px) in sticker.pixels_mut().iter_mut().zip(img.pixels()) {
        if let Some(pm) = tiny_skia::PremultipliedColorU8::from_rgba(px[0], px[1], px[2], px[3]) {
            *dst = pm;
        }
    }
    let tx = x_norm * pixmap.width() as f32 - (img.width() as f32 * scale) * 0.5;
    let ty = y_norm * pixmap.height() as f32 - (img.height() as f32 * scale) * 0.5;
    let mut paint = PixmapPaint::default();
    paint.opacity = opacity.clamp(0.0, 1.0);
    pixmap.draw_pixmap(
        0,
        0,
        sticker.as_ref(),
        &paint,
        Transform::from_scale(scale, scale).post_translate(tx, ty),
        None,
    );
    Ok(())
}

fn draw_kinetic_caption_banner(
    pixmap: &mut Pixmap,
    layer: &GraphicLayer,
    box_w: f32,
    box_h: f32,
    scale: f32,
    progress: f32,
) {
    let w = (box_w * 0.72 * scale).clamp(120.0, pixmap.width() as f32 * 0.9);
    let h = (box_h * 0.65 * scale).clamp(36.0, pixmap.height() as f32 * 0.25);
    let cx = layer.x_norm * pixmap.width() as f32;
    let cy = layer.y_norm * pixmap.height() as f32;
    let x0 = (cx - w * 0.5).max(8.0);
    let y0 = (cy - h * 0.5).max(8.0);

    // Subtle dark editorial backplate
    let mut pb = PathBuilder::new();
    if let Some(rect) = tiny_skia::Rect::from_xywh(x0, y0, w, h) {
        pb.push_rect(rect);
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba(0.08, 0.09, 0.11, 0.82 * layer.opacity).unwrap());
            pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }
    }

    // Active word highlight accent bar along bottom edge
    let accent = parse_hex_color(&layer.accent_hex, 0.95 * layer.opacity);
    let bar_w = (w * progress.clamp(0.12, 1.0)).max(24.0);
    let mut bar_pb = PathBuilder::new();
    if let Some(rect) = tiny_skia::Rect::from_xywh(x0, y0 + h - 4.0, bar_w, 4.0) {
        bar_pb.push_rect(rect);
        if let Some(path) = bar_pb.finish() {
            let mut paint = Paint::default();
            paint.set_color(accent);
            pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }
    }
}

fn parse_hex_color(hex: &str, alpha: f32) -> Color {
    let h = hex.trim_start_matches('#');
    if h.len() >= 6 {
        let r = u8::from_str_radix(&h[0..2], 16).unwrap_or(245) as f32 / 255.0;
        let g = u8::from_str_radix(&h[2..4], 16).unwrap_or(158) as f32 / 255.0;
        let b = u8::from_str_radix(&h[4..6], 16).unwrap_or(11) as f32 / 255.0;
        Color::from_rgba(r, g, b, alpha.clamp(0.0, 1.0)).unwrap_or(Color::WHITE)
    } else {
        Color::from_rgba(0.96, 0.62, 0.04, alpha.clamp(0.0, 1.0)).unwrap()
    }
}

fn alpha_blend_pixmap_onto_rgba(dst: &mut RgbaImage, src: &Pixmap) {
    let w = dst.width().min(src.width());
    let h = dst.height().min(src.height());
    let src_px = src.pixels();
    for y in 0..h {
        for x in 0..w {
            let sp = src_px[(y * src.width() + x) as usize];
            let a = sp.alpha() as f32 / 255.0;
            if a <= 0.001 {
                continue;
            }
            let dp = dst.get_pixel(x, y);
            // tiny-skia stores premultiplied alpha
            let inv = 1.0 - a;
            let r = (sp.red() as f32 + dp[0] as f32 * inv).clamp(0.0, 255.0) as u8;
            let g = (sp.green() as f32 + dp[1] as f32 * inv).clamp(0.0, 255.0) as u8;
            let b = (sp.blue() as f32 + dp[2] as f32 * inv).clamp(0.0, 255.0) as u8;
            dst.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    ((a as f32) * (1.0 - t) + (b as f32) * t).clamp(0.0, 255.0) as u8
}
