use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use anyhow::{anyhow, Context, Result};
use image::{Rgba, RgbaImage};
use lumencut_scene::{GraphicLayer, GraphicLayerKind};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use taffy::prelude::*;
use tiny_skia::{Color, FillRule, Paint, PathBuilder, Pixmap, PixmapPaint, Transform};

static SYSTEM_BOLD_FONT: OnceLock<Option<FontVec>> = OnceLock::new();
static PNG_STICKER_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<RgbaImage>>>> = OnceLock::new();

fn load_system_bold_font() -> Option<&'static FontVec> {
    SYSTEM_BOLD_FONT
        .get_or_init(|| {
            let candidates = [
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
                "/System/Library/Fonts/Supplemental/Futura.ttc",
                "/Library/Fonts/Arial Bold.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ];
            for p in candidates {
                if let Ok(bytes) = std::fs::read(p) {
                    if let Ok(font) = FontVec::try_from_vec(bytes) {
                        return Some(font);
                    }
                }
            }
            None
        })
        .as_ref()
}

/// Native Rust GPU-ready graphic/vector/OpenType kinetic typography compositor using
/// `ab_glyph` + `taffy` + `tiny-skia` + `resvg`.
/// Supports word-by-word active-word kinetic captions, tilted brand callout pills, Illustrator SVGs,
/// transparent PNG cutout stickers, and behind-subject depth sandwiching (`behind_subject: true`).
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

    let needs_subject_sandwich = subject_mask.is_some()
        && layers.iter().any(|l| {
            l.enabled
                && l.behind_subject
                && current_time_s >= l.start_s
                && current_time_s <= l.start_s + l.duration_s
        });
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

    // Taffy safe container calculation
    let mut taffy: TaffyTree<()> = TaffyTree::new();
    let caption_box = taffy
        .new_leaf(Style {
            size: Size {
                width: Dimension::percent(0.84),
                height: Dimension::length(h as f32 * 0.16),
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
        .map_err(|e| anyhow!("Taffy layout error: {e:?}"))?;

    for pass_behind in [true, false] {
        let mut pixmap =
            Pixmap::new(w, h).ok_or_else(|| anyhow!("Failed to allocate tiny-skia Pixmap"))?;
        let mut drew_any = false;

        for layer in &active {
            if layer.behind_subject != pass_behind {
                continue;
            }
            let progress =
                ((current_time_s - layer.start_s) / layer.duration_s.max(0.01)).clamp(0.0, 1.0) as f32;
            let elapsed = (current_time_s - layer.start_s) as f32;
            let spring_scale = if elapsed < 0.18 && layer.animation_preset != "none" {
                let t = (elapsed / 0.18).clamp(0.0, 1.0);
                0.80 + 0.20 * (1.0 - (1.0 - t).powi(3)) + (t * std::f32::consts::PI).sin() * 0.06
            } else {
                1.0
            };
            let eff_scale = (layer.scale * spring_scale).max(0.05);

            match layer.kind {
                GraphicLayerKind::SvgVector => {
                    if let Some(path) = &layer.asset_path {
                        if Path::new(path).exists() {
                            draw_svg_onto_pixmap(
                                &mut pixmap,
                                Path::new(path),
                                layer.x_norm,
                                layer.y_norm,
                                eff_scale,
                                layer.opacity,
                            )?;
                            drew_any = true;
                        }
                    }
                }
                GraphicLayerKind::CutoutSticker => {
                    if let Some(path) = &layer.asset_path {
                        if Path::new(path).exists() {
                            if layer.animation_preset == "phone_card_spring" || layer.animation_preset == "slide_up_spring" {
                                draw_phone_ui_card(
                                    &mut pixmap,
                                    Path::new(path),
                                    layer,
                                    elapsed,
                                    (layer.duration_s as f32 - elapsed).max(0.0),
                                )?;
                            } else {
                                draw_png_sticker(
                                    &mut pixmap,
                                    Path::new(path),
                                    layer.x_norm,
                                    layer.y_norm,
                                    eff_scale,
                                    layer.opacity,
                                )?;
                            }
                            drew_any = true;
                        }
                    }
                }
                GraphicLayerKind::MotionTemplate => {
                    draw_tilted_pill_template(&mut pixmap, layer, eff_scale);
                    drew_any = true;
                }
                GraphicLayerKind::KineticCaption => {
                    draw_kinetic_caption_opentype(
                        &mut pixmap,
                        layer,
                        box_layout.size.width,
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

        // Restore foreground subject pixels on top of behind-subject layers
        if pass_behind {
            if let (Some(fg), Some(mask)) = (&fg_backup, subject_mask) {
                for y in 0..h {
                    for x in 0..w {
                        let m = mask.get_pixel(
                            x.min(mask.width().saturating_sub(1)),
                            y.min(mask.height().saturating_sub(1)),
                        )[0] as f32
                            / 255.0;
                        if m > 0.02 {
                            let dst = base_rgba.get_pixel(x, y);
                            let src = fg.get_pixel(x, y);
                            base_rgba.put_pixel(
                                x,
                                y,
                                Rgba([
                                    lerp_u8(dst[0], src[0], m),
                                    lerp_u8(dst[1], src[1], m),
                                    lerp_u8(dst[2], src[2], m),
                                    255,
                                ]),
                            );
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Draw crisp rotated callout pill (Instagram/TikTok brand hook pill like `HireStackJobs`) with OpenType text.
fn draw_tilted_pill_template(pixmap: &mut Pixmap, layer: &GraphicLayer, eff_scale: f32) {
    let text = layer.text.as_deref().unwrap_or(&layer.label);
    let w = pixmap.width() as f32;
    let h = pixmap.height() as f32;
    let font_px = (layer.font_size_px * (w / 1080.0).max(0.45) * eff_scale).clamp(18.0, 140.0);
    let pad_x = font_px * 0.55;
    let pad_y = font_px * 0.30;

    let text_w = measure_text_width(text, font_px);
    let pill_w = (text_w + pad_x * 2.0).clamp(100.0, w * 0.88);
    let pill_h = font_px + pad_y * 2.0;

    // Render onto an offscreen horizontal pixmap, then draw rotated onto main canvas
    let tw = (pill_w.ceil() as u32 + 12).max(32);
    let th = (pill_h.ceil() as u32 + 12).max(32);
    let Some(mut tmp) = Pixmap::new(tw, th) else {
        return;
    };

    let bg_color = parse_hex_color(&layer.accent_hex, 0.96 * layer.opacity);
    let mut pb = PathBuilder::new();
    if let Some(rect) = tiny_skia::Rect::from_xywh(6.0, 6.0, pill_w, pill_h) {
        pb.push_rect(rect);
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color(bg_color);
            tmp.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }
    }

    let ink = parse_hex_rgba8(&layer.color_hex);
    draw_text_glyphs(
        &mut tmp,
        text,
        6.0 + pad_x,
        6.0 + pad_y + font_px * 0.80,
        font_px,
        ink,
        false,
        layer.opacity,
    );

    let cx = layer.x_norm * w;
    let cy = layer.y_norm * h;
    let xform = Transform::from_translate(-(tw as f32) * 0.5, -(th as f32) * 0.5)
        .post_rotate(layer.rotation_deg)
        .post_translate(cx, cy);
    pixmap.draw_pixmap(0, 0, tmp.as_ref(), &PixmapPaint::default(), xform, None);
}

/// Draw crisp word-by-word active-word highlighted kinetic captions with dark outline & shadow.
fn draw_kinetic_caption_opentype(
    pixmap: &mut Pixmap,
    layer: &GraphicLayer,
    max_width: f32,
    eff_scale: f32,
    progress: f32,
) {
    let text = layer.text.as_deref().unwrap_or("");
    if text.trim().is_empty() {
        return;
    }
    let w = pixmap.width() as f32;
    let h = pixmap.height() as f32;
    let font_px = (layer.font_size_px * (w / 1080.0).max(0.45) * eff_scale).clamp(20.0, 160.0);

    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return;
    }
    let active_idx = ((progress * words.len() as f32).floor() as usize).min(words.len() - 1);

    // Measure total line width (clamped to max_width)
    let space_w = font_px * 0.28;
    let word_widths: Vec<f32> = words.iter().map(|wd| measure_text_width(wd, font_px)).collect();
    let total_w: f32 =
        word_widths.iter().sum::<f32>() + space_w * (words.len().saturating_sub(1) as f32);
    let fit_scale = if total_w > max_width && total_w > 1.0 {
        max_width / total_w
    } else {
        1.0
    };
    let final_px = font_px * fit_scale;
    let scaled_space = space_w * fit_scale;
    let scaled_total = total_w * fit_scale;

    let start_x = (layer.x_norm * w - scaled_total * 0.5).clamp(12.0, (w - scaled_total - 12.0).max(12.0));
    let baseline_y = (layer.y_norm * h + final_px * 0.32).clamp(final_px + 8.0, h - 12.0);

    let base_ink = parse_hex_rgba8(&layer.color_hex);
    let accent_ink = parse_hex_rgba8(&layer.accent_hex);

    let mut cursor_x = start_x;
    for (idx, wd) in words.iter().enumerate() {
        let is_active = idx == active_idx && layer.animation_preset.contains("karaoke");
        let color = if is_active { accent_ink } else { base_ink };
        let w_px = if is_active { final_px * 1.08 } else { final_px };
        draw_text_glyphs(
            pixmap,
            wd,
            cursor_x,
            baseline_y,
            w_px,
            color,
            true,
            layer.opacity,
        );
        cursor_x += word_widths[idx] * fit_scale + scaled_space;
    }
}

fn measure_text_width(text: &str, font_px: f32) -> f32 {
    if let Some(font) = load_system_bold_font() {
        let scaled = font.as_scaled(PxScale::from(font_px));
        let mut w = 0.0_f32;
        for ch in text.chars() {
            let gid = scaled.glyph_id(ch);
            w += scaled.h_advance(gid);
        }
        w.max(font_px * 0.5)
    } else {
        text.len() as f32 * font_px * 0.56
    }
}

fn draw_text_glyphs(
    pixmap: &mut Pixmap,
    text: &str,
    start_x: f32,
    baseline_y: f32,
    font_px: f32,
    color_rgb: [u8; 3],
    with_outline: bool,
    opacity: f32,
) {
    let Some(font) = load_system_bold_font() else {
        return;
    };
    let scaled = font.as_scaled(PxScale::from(font_px));
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let pixels = pixmap.pixels_mut();

    // Pass 1: crisp dark outline/drop shadow for legibility over bright footage
    let offsets: &[(f32, f32, [u8; 3], f32)] = if with_outline {
        &[
            (-2.0, 2.0, [10, 12, 16], 0.82),
            (2.0, 2.0, [10, 12, 16], 0.82),
            (-2.0, -2.0, [10, 12, 16], 0.72),
            (2.0, -2.0, [10, 12, 16], 0.72),
            (0.0, 3.0, [8, 10, 14], 0.85),
            (0.0, 0.0, color_rgb, 1.0),
        ]
    } else {
        &[(0.0, 0.0, color_rgb, 1.0)]
    };

    for &(ox, oy, rgb, alpha_mul) in offsets {
        let mut cursor = start_x + ox;
        for ch in text.chars() {
            let gid = scaled.glyph_id(ch);
            let glyph = gid.with_scale_and_position(
                PxScale::from(font_px),
                ab_glyph::point(cursor, baseline_y + oy),
            );
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                outlined.draw(|gx, gy, cov| {
                    let px = bounds.min.x as i32 + gx as i32;
                    let py = bounds.min.y as i32 + gy as i32;
                    if px >= 0 && px < pw && py >= 0 && py < ph {
                        let a = (cov * opacity * alpha_mul).clamp(0.0, 1.0);
                        if a > 0.01 {
                            let idx = (py * pw + px) as usize;
                            let dst = pixels[idx];
                            let inv = 1.0 - a;
                            let nr = (rgb[0] as f32 * a + dst.red() as f32 * inv).clamp(0.0, 255.0) as u8;
                            let ng = (rgb[1] as f32 * a + dst.green() as f32 * inv).clamp(0.0, 255.0) as u8;
                            let nb = (rgb[2] as f32 * a + dst.blue() as f32 * inv).clamp(0.0, 255.0) as u8;
                            let na = ((a + (dst.alpha() as f32 / 255.0) * inv).clamp(0.0, 1.0) * 255.0) as u8;
                            if let Some(pm) = tiny_skia::PremultipliedColorU8::from_rgba(
                                ((nr as f32 / (na.max(1) as f32 / 255.0)).min(255.0)) as u8,
                                ((ng as f32 / (na.max(1) as f32 / 255.0)).min(255.0)) as u8,
                                ((nb as f32 / (na.max(1) as f32 / 255.0)).min(255.0)) as u8,
                                na,
                            ) {
                                pixels[idx] = pm;
                            }
                        }
                    }
                });
            }
            cursor += scaled.h_advance(gid);
        }
    }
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

fn load_cached_rgba(png_path: &Path) -> Result<Arc<RgbaImage>> {
    let cache = PNG_STICKER_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(found) = guard.get(png_path) {
            return Ok(Arc::clone(found));
        }
    }
    let img = Arc::new(
        image::open(png_path)
            .with_context(|| format!("Open sticker {}", png_path.display()))?
            .to_rgba8(),
    );
    if let Ok(mut guard) = cache.lock() {
        guard.insert(png_path.to_path_buf(), Arc::clone(&img));
    }
    Ok(img)
}

fn push_rounded_rect(pb: &mut PathBuilder, x: f32, y: f32, w: f32, h: f32, r_in: f32) {
    let r = r_in.min(w * 0.48).min(h * 0.48).max(1.0);
    let k = r * 0.55228475;
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
}

/// Draw a sleek titanium iPhone-bezel floating UI mockup with rounded clipping, soft 3D drop shadow,
/// Dynamic Island pill, and spring slide-in / ease-out exit animation (100% native Rust tiny-skia).
fn draw_phone_ui_card(
    pixmap: &mut Pixmap,
    png_path: &Path,
    layer: &GraphicLayer,
    elapsed_s: f32,
    remaining_s: f32,
) -> Result<()> {
    let img = load_cached_rgba(png_path)?;
    let cw = pixmap.width() as f32;
    let ch = pixmap.height() as f32;

    // Spring slide-in (0..0.32s) & smooth ease-out exit (last 0.24s)
    let enter_t = (elapsed_s / 0.32).clamp(0.0, 1.0);
    let enter_ease = 1.0 - (1.0 - enter_t).powi(3);
    let enter_overshoot = (enter_t * std::f32::consts::PI).sin() * 0.025 * (1.0 - enter_t);
    let exit_t = (remaining_s / 0.24).clamp(0.0, 1.0);
    let exit_ease = exit_t * exit_t * (3.0 - 2.0 * exit_t);

    let eff_alpha = (layer.opacity * enter_ease * exit_ease).clamp(0.0, 1.0);
    if eff_alpha <= 0.01 {
        return Ok(());
    }
    let slide_y = (1.0 - enter_ease) * ch * 0.08 + (1.0 - exit_ease) * ch * 0.05;
    let eff_scale = (layer.scale * (0.92 + 0.08 * enter_ease + enter_overshoot)).max(0.05);

    // Target phone width = eff_scale * canvas_width (e.g. scale=0.44 => 44% of 1080p frame width)
    let target_screen_w = (cw * eff_scale).clamp(140.0, cw * 0.84);
    let aspect = (img.height() as f32) / (img.width().max(1) as f32);
    let target_screen_h = (target_screen_w * aspect).min(ch * 0.72);
    let screen_w = (target_screen_h / aspect).min(target_screen_w);
    let screen_h = screen_w * aspect;

    let bezel = (screen_w * 0.032).clamp(6.0, 18.0);
    let outer_w = screen_w + bezel * 2.0;
    let outer_h = screen_h + bezel * 2.0;
    let outer_r = (outer_w * 0.11).clamp(18.0, 52.0);
    let inner_r = (outer_r - bezel * 0.85).max(10.0);

    let cx = layer.x_norm * cw;
    let cy = layer.y_norm * ch + slide_y;
    let ox = cx - outer_w * 0.5;
    let oy = cy - outer_h * 0.5;

    // 1. Multi-layer soft 3D elevation drop shadow
    for (step, (spread, dy, a)) in [(22.0f32, 24.0f32, 0.16f32), (12.0, 14.0, 0.22), (5.0, 6.0, 0.28)].iter().enumerate() {
        let _ = step;
        let mut spb = PathBuilder::new();
        push_rounded_rect(&mut spb, ox - spread, oy - spread * 0.4 + dy, outer_w + spread * 2.0, outer_h + spread * 1.4, outer_r + spread * 0.4);
        if let Some(sp) = spb.finish() {
            let mut spaint = Paint::default();
            spaint.set_color(Color::from_rgba(0.02, 0.03, 0.06, a * eff_alpha).unwrap());
            pixmap.fill_path(&sp, &spaint, FillRule::Winding, Transform::identity(), None);
        }
    }

    // 2. Titanium outer metallic rim + matte obsidian phone body
    let mut rim_pb = PathBuilder::new();
    push_rounded_rect(&mut rim_pb, ox - 2.0, oy - 2.0, outer_w + 4.0, outer_h + 4.0, outer_r + 2.0);
    if let Some(p) = rim_pb.finish() {
        let mut paint = Paint::default();
        paint.set_color(Color::from_rgba(0.36, 0.39, 0.46, 0.90 * eff_alpha).unwrap());
        pixmap.fill_path(&p, &paint, FillRule::Winding, Transform::identity(), None);
    }
    let mut body_pb = PathBuilder::new();
    push_rounded_rect(&mut body_pb, ox, oy, outer_w, outer_h, outer_r);
    if let Some(p) = body_pb.finish() {
        let mut paint = Paint::default();
        paint.set_color(Color::from_rgba(0.06, 0.07, 0.09, 0.98 * eff_alpha).unwrap());
        pixmap.fill_path(&p, &paint, FillRule::Winding, Transform::identity(), None);
    }

    // 3. Resize & clip the actual SOAVerify screenshot cleanly to inner rounded corners
    let sw = screen_w.round().max(16.0) as u32;
    let sh = screen_h.round().max(16.0) as u32;
    let resized = image::imageops::resize(&*img, sw, sh, image::imageops::FilterType::Triangle);
    let mut screen_pm = Pixmap::new(sw, sh).ok_or_else(|| anyhow!("Phone screen pixmap alloc"))?;
    let sx_f = sw as f32;
    let sy_f = sh as f32;
    for y in 0..sh {
        for x in 0..sw {
            // Analytical rounded-rectangle AA corner alpha
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;
            let dx = (inner_r - fx).max(fx - (sx_f - inner_r)).max(0.0);
            let dy = (inner_r - fy).max(fy - (sy_f - inner_r)).max(0.0);
            let corner_d = (dx * dx + dy * dy).sqrt();
            let corner_a = (inner_r - corner_d + 0.5).clamp(0.0, 1.0);
            if corner_a <= 0.01 {
                continue;
            }
            let px = resized.get_pixel(x, y);
            let a_u8 = ((px[3] as f32) * corner_a).round().clamp(0.0, 255.0) as u8;
            let af = a_u8 as f32 / 255.0;
            if let Some(pm) = tiny_skia::PremultipliedColorU8::from_rgba(
                (px[0] as f32 * af) as u8,
                (px[1] as f32 * af) as u8,
                (px[2] as f32 * af) as u8,
                a_u8,
            ) {
                screen_pm.pixels_mut()[(y * sw + x) as usize] = pm;
            }
        }
    }

    let mut paint = PixmapPaint::default();
    paint.opacity = eff_alpha;
    pixmap.draw_pixmap(
        0,
        0,
        screen_pm.as_ref(),
        &paint,
        Transform::from_translate(ox + bezel, oy + bezel),
        None,
    );

    // 4. Subtle top Dynamic Island speaker pill for realistic phone framing
    let pill_w = screen_w * 0.24;
    let pill_h = (screen_w * 0.048).clamp(8.0, 20.0);
    let mut dp = PathBuilder::new();
    push_rounded_rect(
        &mut dp,
        cx - pill_w * 0.5,
        oy + bezel + pill_h * 0.45,
        pill_w,
        pill_h,
        pill_h * 0.5,
    );
    if let Some(p) = dp.finish() {
        let mut dpaint = Paint::default();
        dpaint.set_color(Color::from_rgba(0.04, 0.05, 0.07, 0.94 * eff_alpha).unwrap());
        pixmap.fill_path(&p, &dpaint, FillRule::Winding, Transform::identity(), None);
    }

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
    let img = load_cached_rgba(png_path)?;
    let mut sticker = Pixmap::new(img.width(), img.height()).ok_or_else(|| anyhow!("Sticker pixmap alloc"))?;
    for (dst, px) in sticker.pixels_mut().iter_mut().zip(img.pixels()) {
        let af = px[3] as f32 / 255.0;
        if let Some(pm) = tiny_skia::PremultipliedColorU8::from_rgba(
            (px[0] as f32 * af) as u8,
            (px[1] as f32 * af) as u8,
            (px[2] as f32 * af) as u8,
            px[3],
        ) {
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

fn parse_hex_rgba8(hex: &str) -> [u8; 3] {
    let h = hex.trim_start_matches('#');
    if h.len() >= 6 {
        [
            u8::from_str_radix(&h[0..2], 16).unwrap_or(245),
            u8::from_str_radix(&h[2..4], 16).unwrap_or(244),
            u8::from_str_radix(&h[4..6], 16).unwrap_or(240),
        ]
    } else {
        [245, 244, 240]
    }
}

fn parse_hex_color(hex: &str, alpha: f32) -> Color {
    let [r, g, b] = parse_hex_rgba8(hex);
    Color::from_rgba(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, alpha.clamp(0.0, 1.0))
        .unwrap_or(Color::WHITE)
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
