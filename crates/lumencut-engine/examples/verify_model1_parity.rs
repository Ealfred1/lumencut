use image::{Rgba, RgbaImage};
use lumencut_engine::{GpuRenderer, GuideNetWeights, NeuralLookPayload, RenderViewMode};
use lumencut_scene::ColorDag;
use std::path::PathBuf;

fn read_f32_bin(p: &PathBuf) -> Vec<f32> {
    let bytes = std::fs::read(p).expect("read f32 bin");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    let dir = PathBuf::from(std::env::args().nth(1).expect("pass unpacked parity dir"));
    let src_bytes = std::fs::read(dir.join("src_rgb_u8.bin")).expect("src_rgb_u8.bin");
    let mut src_img = RgbaImage::new(256, 256);
    for y in 0..256u32 {
        for x in 0..256u32 {
            let i = ((y * 256 + x) * 3) as usize;
            src_img.put_pixel(x, y, Rgba([src_bytes[i], src_bytes[i + 1], src_bytes[i + 2], 255]));
        }
    }

    let id_lut = read_f32_bin(&dir.join("identity_lut_f32.bin"));
    let basis_delta = read_f32_bin(&dir.join("basis_delta_f32.bin"));
    let ane_lut_w = read_f32_bin(&dir.join("ane_lut_w_f32.bin"));
    let ane_grid = read_f32_bin(&dir.join("ane_grid_3d_f32.bin"));
    let gn_w1 = read_f32_bin(&dir.join("guide_w1_f32.bin"));
    let gn_b1 = read_f32_bin(&dir.join("guide_b1_f32.bin"));
    let gn_w2 = read_f32_bin(&dir.join("guide_w2_f32.bin"));
    let gn_b2 = read_f32_bin(&dir.join("guide_b2_f32.bin"));
    let pt_out = read_f32_bin(&dir.join("pytorch_out_guide_f32.bin"));

    // 1. Fuse K=12 basis 3D LUTs in Rust using CoreML ANE predicted weights
    let fused_lut = NeuralLookPayload::fuse_basis_luts_from_pytorch_layout(&id_lut, &basis_delta, &ane_lut_w)
        .expect("fuse 12-basis 3D LUT");
    let packed_grid = NeuralLookPayload::pack_bilateral_grid_from_cdhw(&ane_grid)
        .expect("pack 16x16x8 bilateral grid");

    let mut w1_b1 = [[0.0f32; 4]; 16];
    let mut w2 = [0.0f32; 16];
    for i in 0..16 {
        w1_b1[i] = [gn_w1[i * 3], gn_w1[i * 3 + 1], gn_w1[i * 3 + 2], gn_b1[i]];
        w2[i] = gn_w2[i];
    }
    let payload = NeuralLookPayload {
        lut_3d_rgb: Some(fused_lut),
        lut_strength: 1.0,
        bilateral_grid: Some(packed_grid),
        bilateral_strength: 1.0,
        guide_net: Some(GuideNetWeights { w1_b1, w2, b2: gn_b2[0] }),
    };

    // 2. Execute live on Apple M1 Metal (`primary_grade.wgsl`)
    let gpu = GpuRenderer::new_headless().expect("Metal GPU");
    let dag = ColorDag::default();
    let metal_out = gpu
        .process_frame_with_neural_look(&src_img, None, None, &dag, Some(&payload), &[], &[], RenderViewMode::Graded, 1.0)
        .expect("Metal neural grade render");

    // 3. Pixel-by-pixel parity vs PyTorch ground truth
    let mut mse_sum = 0.0f64;
    let mut mae_sum = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut n = 0usize;
    for y in 0..256u32 {
        for x in 0..256u32 {
            let mp = metal_out.image.get_pixel(x, y);
            let i = ((y * 256 + x) * 3) as usize;
            for c in 0..3 {
                let m_f = mp[c] as f32 / 255.0;
                let p_f = pt_out[i + c];
                let d = (m_f - p_f).abs();
                if d > max_abs {
                    max_abs = d;
                }
                mae_sum += d as f64;
                mse_sum += (d as f64) * (d as f64);
                n += 1;
            }
        }
    }
    let mse = mse_sum / n as f64;
    let psnr = -10.0 * mse.max(1e-12).log10();
    let mae = mae_sum / n as f64;
    println!(
        "END_TO_END_PARITY | adapter={} | psnr_db={:.2} | max_abs_err={:.5} ({:.2}/255) | mean_abs_err={:.5} | gate_gt_45db={}",
        gpu.adapter_name(),
        psnr,
        max_abs,
        max_abs * 255.0,
        mae,
        psnr > 45.0
    );
}
