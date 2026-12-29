use std::f32::consts::PI;

/// Casiez et al. (2012) One-Euro Filter for low-latency jitter rejection on
/// CoTracker3 point tracks and Apple Vision hand/face landmarks.
#[derive(Debug, Clone)]
pub struct OneEuroFilter1D {
    pub min_cutoff: f32,
    pub beta: f32,
    pub d_cutoff: f32,
    x_prev: Option<f32>,
    dx_prev: f32,
}

impl OneEuroFilter1D {
    pub fn new(min_cutoff: f32, beta: f32) -> Self {
        Self {
            min_cutoff: min_cutoff.max(0.01),
            beta: beta.max(0.0),
            d_cutoff: 1.0,
            x_prev: None,
            dx_prev: 0.0,
        }
    }

    fn alpha(cutoff: f32, dt: f32) -> f32 {
        let tau = 1.0 / (2.0 * PI * cutoff.max(1e-4));
        1.0 / (1.0 + tau / dt.max(1e-5))
    }

    pub fn filter(&mut self, x: f32, dt: f32) -> f32 {
        let Some(prev) = self.x_prev else {
            self.x_prev = Some(x);
            self.dx_prev = 0.0;
            return x;
        };
        let dt = dt.max(1e-4);
        let dx = (x - prev) / dt;
        let a_d = Self::alpha(self.d_cutoff, dt);
        let edx = a_d * dx + (1.0 - a_d) * self.dx_prev;
        let cutoff = self.min_cutoff + self.beta * edx.abs();
        let a = Self::alpha(cutoff, dt);
        let out = a * x + (1.0 - a) * prev;
        self.x_prev = Some(out);
        self.dx_prev = edx;
        out
    }
}

#[derive(Debug, Clone)]
pub struct OneEuroFilter2D {
    fx: OneEuroFilter1D,
    fy: OneEuroFilter1D,
}

impl OneEuroFilter2D {
    pub fn new(min_cutoff: f32, beta: f32) -> Self {
        Self {
            fx: OneEuroFilter1D::new(min_cutoff, beta),
            fy: OneEuroFilter1D::new(min_cutoff, beta),
        }
    }

    pub fn filter(&mut self, p: [f32; 2], dt: f32) -> [f32; 2] {
        [self.fx.filter(p[0], dt), self.fy.filter(p[1], dt)]
    }
}

/// Smooth an entire 2D point trajectory with a One-Euro filter (kills 5+ px CoTracker3 jitter while preserving snappy taps/swipes).
pub fn smooth_track_points_2d(pts: &[[f32; 2]], fps: f32, min_cutoff: f32, beta: f32) -> Vec<[f32; 2]> {
    let dt = 1.0 / fps.max(1.0);
    let mut f = OneEuroFilter2D::new(min_cutoff, beta);
    pts.iter().map(|&p| f.filter(p, dt)).collect()
}

/// Exact 3x3 inverse homography `H^-1` mapping screen UV `[0..1]^2` -> local plane UV `[0..1]^2`
/// from a 3D perspective layer transform (`x, y` screen offset in `[-1..1]`, `z` depth where `0.0` is focal plane,
/// `rx, ry, rz` Euler degrees, `sx, sy` plane scale fraction of screen, `fov_deg`, `aspect = w/h`).
/// Returns row-major `[h00, h01, h02, h10, h11, h12, h20, h21, h22]` or identity if singular.
pub fn compute_plane_inv_homography_3x3(
    x_ndc: f32,
    y_ndc: f32,
    z_depth: f32,
    rx_deg: f32,
    ry_deg: f32,
    rz_deg: f32,
    sx: f32,
    sy: f32,
    fov_deg: f32,
    aspect: f32,
) -> [f32; 9] {
    let rx = rx_deg.to_radians();
    let ry = ry_deg.to_radians();
    let rz = rz_deg.to_radians();
    let (srx, crx) = rx.sin_cos();
    let (sry, cry) = ry.sin_cos();
    let (srz, crz) = rz.sin_cos();

    // Rotation R = Rz * Ry * Rx
    let r00 = crz * cry;
    let r01 = crz * sry * srx - srz * crx;
    let r10 = srz * cry;
    let r11 = srz * sry * srx + crz * crx;
    let r20 = -sry;
    let r21 = cry * srx;

    // Perspective camera at origin looking along +Z, plane centered at Z = d + z_depth
    let f = 1.0 / (0.5 * fov_deg.clamp(15.0, 120.0).to_radians()).tan();
    let d_cam = f; // At z_depth = 0, scale = 1.0 fills NDC [-1..1]
    let zc = (d_cam + z_depth).max(0.15);

    // Local card coords u,v in [0..1] -> centered card coords (2u-1)*sx*aspect, (2v-1)*sy
    // Wait: work in NDC [-1..1] first then map NDC <-> screen UV [0..1]:
    // Plane point in camera space:
    //   X = (2u - 1) * (sx * aspect) * r00 + (2v - 1) * sy * r01 + x_ndc * aspect * (zc / d_cam)
    //   Y = (2u - 1) * (sx * aspect) * r10 + (2v - 1) * sy * r11 + y_ndc * (zc / d_cam)
    //   Z = (2u - 1) * (sx * aspect) * r20 + (2v - 1) * sy * r21 + zc
    // Screen UV:
    //   su = 0.5 + 0.5 * (f * X) / (aspect * Z)
    //   sv = 0.5 + 0.5 * (f * Y) / Z
    // Let's build forward 3x3 homography H mapping [u, v, 1]^T -> [su * w, sv * w, w]^T directly!
    let wx = sx.max(1e-4) * aspect;
    let wy = sy.max(1e-4);
    let tx = x_ndc * aspect * (zc / d_cam);
    let ty = y_ndc * (zc / d_cam);

    // X(u, v, 1) = ax * u + bx * v + cx
    let ax = 2.0 * wx * r00;
    let bx = 2.0 * wy * r01;
    let cx = tx - wx * r00 - wy * r01;

    let ay = 2.0 * wx * r10;
    let by = 2.0 * wy * r11;
    let cy = ty - wx * r10 - wy * r11;

    let az = 2.0 * wx * r20;
    let bz = 2.0 * wy * r21;
    let cz = zc - wx * r20 - wy * r21;

    let k_x = 0.5 * f / aspect.max(1e-4);
    let k_y = 0.5 * f;

    // su*Z = k_x * X + 0.5 * Z
    // sv*Z = k_y * Y + 0.5 * Z
    // w    = Z
    let h = [
        k_x * ax + 0.5 * az, k_x * bx + 0.5 * bz, k_x * cx + 0.5 * cz,
        k_y * ay + 0.5 * az, k_y * by + 0.5 * bz, k_y * cy + 0.5 * cz,
        az,                  bz,                  cz,
    ];

    invert_3x3(h).unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
}

pub fn invert_3x3(m: [f32; 9]) -> Option<[f32; 9]> {
    let [a, b, c, d, e, f, g, h, i] = m;
    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;
    let det = a * c00 + b * c01 + c * c02;
    if det.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        c00 * inv, c10 * inv, c20 * inv,
        c01 * inv, c11 * inv, c21 * inv,
        c02 * inv, c12 * inv, c22 * inv,
    ])
}
