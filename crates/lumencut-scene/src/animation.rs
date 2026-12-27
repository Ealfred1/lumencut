use crate::ir::Transform2D;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EasingKind {
    Linear,
    EaseInOut,
    EaseOutCubic,
    Spring { stiffness: f32, damping: f32 },
    Hold,
}

impl Default for EasingKind {
    fn default() -> Self {
        Self::EaseInOut
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Keyframe {
    pub time_s: f64,
    pub value: f32,
    #[serde(default)]
    pub easing: EasingKind,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KeyframeTrack {
    pub keyframes: Vec<Keyframe>,
}

impl KeyframeTrack {
    pub fn evaluate(&self, t_s: f64, default_val: f32) -> f32 {
        if self.keyframes.is_empty() {
            return default_val;
        }
        if self.keyframes.len() == 1 || t_s <= self.keyframes[0].time_s {
            return self.keyframes[0].value;
        }
        let last = self.keyframes.last().unwrap();
        if t_s >= last.time_s {
            return last.value;
        }
        for pair in self.keyframes.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if t_s >= a.time_s && t_s <= b.time_s {
                let dt = (b.time_s - a.time_s).max(1e-6);
                let u = ((t_s - a.time_s) / dt).clamp(0.0, 1.0) as f32;
                let eased = apply_easing(u, b.easing);
                return a.value + (b.value - a.value) * eased;
            }
        }
        last.value
    }
}

pub fn apply_easing(u: f32, easing: EasingKind) -> f32 {
    let t = u.clamp(0.0, 1.0);
    match easing {
        EasingKind::Linear => t,
        EasingKind::Hold => {
            if t >= 1.0 { 1.0 } else { 0.0 }
        }
        EasingKind::EaseInOut => {
            if t < 0.5 {
                4.0 * t * t * t
            } else {
                1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
            }
        }
        EasingKind::EaseOutCubic => 1.0 - (1.0 - t).powi(3),
        EasingKind::Spring { stiffness, damping } => {
            // Physically inspired underdamped spring response mapped over [0..1]
            let omega = stiffness.clamp(4.0, 40.0);
            let zeta = (damping / (2.0 * omega.sqrt())).clamp(0.18, 0.95);
            let decay = (-zeta * omega * t * 0.45).exp();
            let osc = (omega * (1.0 - zeta * zeta).sqrt() * t * 0.45).cos();
            let raw = 1.0 - decay * osc;
            // Pin endpoints smoothly so t=1.0 lands cleanly on target value
            let tail = 1.0 - (-zeta * omega * 0.45).exp() * (omega * (1.0 - zeta * zeta).sqrt() * 0.45).cos();
            if tail.abs() > 1e-4 {
                raw / tail
            } else {
                t
            }
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AnimatedTransform {
    #[serde(default)]
    pub x: KeyframeTrack,
    #[serde(default)]
    pub y: KeyframeTrack,
    #[serde(default)]
    pub scale: KeyframeTrack,
    #[serde(default)]
    pub rotation_deg: KeyframeTrack,
    #[serde(default)]
    pub opacity: KeyframeTrack,
}

impl AnimatedTransform {
    pub fn sample(&self, local_t_s: f64, base: &Transform2D) -> Transform2D {
        let s = self.scale.evaluate(local_t_s, base.scale_x);
        Transform2D {
            x: self.x.evaluate(local_t_s, base.x),
            y: self.y.evaluate(local_t_s, base.y),
            scale_x: s,
            scale_y: s * (base.scale_y / base.scale_x.max(0.001)),
            rotation_deg: self.rotation_deg.evaluate(local_t_s, base.rotation_deg),
            opacity: self.opacity.evaluate(local_t_s, base.opacity).clamp(0.0, 1.0),
        }
    }

    pub fn spring_zoom_punch(peak_scale: f32, punch_dur_s: f64) -> Self {
        Self {
            scale: KeyframeTrack {
                keyframes: vec![
                    Keyframe { time_s: 0.0, value: 1.0, easing: EasingKind::Linear },
                    Keyframe {
                        time_s: punch_dur_s,
                        value: peak_scale,
                        easing: EasingKind::Spring { stiffness: 18.0, damping: 4.5 },
                    },
                ],
            },
            ..Default::default()
        }
    }

    /// Subtle organic cinema handheld camera breathing (breaks static AI tripod lock with zero edge clipping).
    /// Note: x/y are in output pixel offsets (scaled safely inside `base_scale >= 1.045` overscan margin).
    pub fn handheld_drift(base_scale: f32, amp: f32, duration_s: f64) -> Self {
        let d = duration_s.max(1.5);
        let s0 = base_scale.max(1.045);
        let a = amp.clamp(0.2, 2.0);
        Self {
            scale: KeyframeTrack {
                keyframes: vec![
                    Keyframe { time_s: 0.0,      value: s0,             easing: EasingKind::Linear },
                    Keyframe { time_s: d * 0.42, value: s0 + 0.012 * a, easing: EasingKind::EaseInOut },
                    Keyframe { time_s: d * 0.80, value: s0 + 0.006 * a, easing: EasingKind::EaseInOut },
                    Keyframe { time_s: d,        value: s0 + 0.018 * a, easing: EasingKind::EaseInOut },
                ],
            },
            x: KeyframeTrack {
                keyframes: vec![
                    Keyframe { time_s: 0.0,      value: -4.5 * a, easing: EasingKind::Linear },
                    Keyframe { time_s: d * 0.30, value:  7.0 * a, easing: EasingKind::EaseInOut },
                    Keyframe { time_s: d * 0.68, value: -6.5 * a, easing: EasingKind::EaseInOut },
                    Keyframe { time_s: d,        value:  4.0 * a, easing: EasingKind::EaseInOut },
                ],
            },
            y: KeyframeTrack {
                keyframes: vec![
                    Keyframe { time_s: 0.0,      value:  3.5 * a, easing: EasingKind::Linear },
                    Keyframe { time_s: d * 0.35, value: -5.5 * a, easing: EasingKind::EaseInOut },
                    Keyframe { time_s: d * 0.72, value:  4.5 * a, easing: EasingKind::EaseInOut },
                    Keyframe { time_s: d,        value: -2.5 * a, easing: EasingKind::EaseInOut },
                ],
            },
            rotation_deg: KeyframeTrack {
                keyframes: vec![
                    Keyframe { time_s: 0.0,      value: -0.22 * a, easing: EasingKind::Linear },
                    Keyframe { time_s: d * 0.45, value:  0.26 * a, easing: EasingKind::EaseInOut },
                    Keyframe { time_s: d,        value: -0.12 * a, easing: EasingKind::EaseInOut },
                ],
            },
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuTransitionKind {
    CrossDissolve,
    FilmBurn,
    WhipPan,
    ZoomPunch,
    PaperRip,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipTransition {
    pub kind: GpuTransitionKind,
    pub duration_s: f64,
}
