#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{
    self, pos2, vec2, Align2, Color32, FontId, Painter, Pos2, Rect, RichText, Rounding, Stroke,
};
use image::imageops::FilterType;
use rfd::FileDialog;
use serde::{Deserialize, Serialize};

// ============================================================================
// 1. KONSTANTA & MODEL EMBEDDED
// ============================================================================
const EMBEDDED_RCNN_BYTES: &[u8] = include_bytes!("../model_intel.rcnn");

const NUM_CLASSES: usize = 6;
const DISPLAY_NAMES: [&str; NUM_CLASSES] = [
    "Buildings",
    "Forest",
    "Glacier",
    "Mountain",
    "Sea",
    "Street",
];

const BG_DARK: Color32 = Color32::from_rgb(18, 22, 30);
const PANEL_BG: Color32 = Color32::from_rgb(26, 32, 44);
const CARD_BG: Color32 = Color32::from_rgb(33, 41, 56);
const BORDER_DIM: Color32 = Color32::from_rgb(56, 70, 94);
const CYAN: Color32 = Color32::from_rgb(56, 189, 248);
const EMERALD: Color32 = Color32::from_rgb(129, 199, 132);
const AMBER: Color32 = Color32::from_rgb(255, 183, 77);
const GOLD: Color32 = Color32::from_rgb(255, 213, 79);
const CORAL: Color32 = Color32::from_rgb(255, 112, 67);
const BLUE_SOFT: Color32 = Color32::from_rgb(100, 181, 246);
const PURPLE_ACCENT: Color32 = Color32::from_rgb(126, 87, 194);

const VIRIDIS_STOPS: [[u8; 3]; 33] = [
    [68, 1, 84],
    [71, 13, 96],
    [72, 24, 106],
    [72, 35, 116],
    [71, 45, 123],
    [69, 55, 129],
    [66, 64, 134],
    [62, 73, 137],
    [59, 82, 139],
    [55, 91, 141],
    [51, 99, 141],
    [47, 107, 142],
    [44, 114, 142],
    [41, 122, 142],
    [38, 130, 142],
    [35, 137, 142],
    [33, 145, 140],
    [31, 152, 139],
    [31, 160, 136],
    [34, 167, 133],
    [40, 174, 128],
    [50, 182, 122],
    [63, 188, 115],
    [78, 195, 107],
    [94, 201, 98],
    [112, 207, 87],
    [132, 212, 75],
    [152, 216, 62],
    [173, 220, 48],
    [194, 223, 35],
    [216, 226, 25],
    [236, 229, 27],
    [253, 231, 37],
];

const PLASMA_STOPS: [[u8; 3]; 33] = [
    [13, 8, 135],
    [34, 6, 144],
    [49, 5, 151],
    [63, 4, 156],
    [76, 2, 161],
    [89, 1, 165],
    [102, 0, 167],
    [114, 1, 168],
    [126, 3, 168],
    [138, 9, 165],
    [149, 17, 161],
    [160, 26, 156],
    [170, 35, 149],
    [179, 44, 142],
    [188, 53, 135],
    [196, 62, 127],
    [204, 71, 120],
    [211, 81, 113],
    [218, 90, 106],
    [224, 99, 99],
    [230, 108, 92],
    [235, 118, 85],
    [240, 128, 78],
    [245, 139, 71],
    [248, 149, 64],
    [251, 161, 57],
    [253, 172, 51],
    [254, 184, 44],
    [253, 197, 39],
    [252, 210, 37],
    [248, 223, 37],
    [244, 237, 39],
    [240, 249, 33],
];

#[inline]
fn mk_stroke(width: f32, color: Color32) -> Stroke {
    Stroke::new(width, color)
}

fn format_duration_hms(secs: f32) -> String {
    let total = secs.max(0.0).round() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{:02}:{:02}:{:02}", h, m, s)
    } else {
        format!("{:02}:{:02}", m, s)
    }
}

// ============================================================================
// 2. STRUKTUR MODEL .RCNN & ENGINE CNN PURE RUST + REPLAY + PERSISTENT ADAM
// ============================================================================
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum RcnnLayerSpec {
    Rescaling {
        name: String,
        scale: f32,
        offset: f32,
    },
    ZeroPadding2d {
        name: String,
        pad_top: usize,
        pad_bottom: usize,
        pad_left: usize,
        pad_right: usize,
    },
    Conv2d {
        name: String,
        in_c: usize,
        out_c: usize,
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        padding: String,
        activation: String,
        w_offset: usize,
        w_len: usize,
        b_offset: usize,
        b_len: usize,
    },
    DepthwiseConv2d {
        name: String,
        in_c: usize,
        depth_mult: usize,
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        padding: String,
        activation: String,
        w_offset: usize,
        w_len: usize,
        b_offset: usize,
        b_len: usize,
    },
    BatchNorm {
        name: String,
        channels: usize,
        scale_offset: usize,
        shift_offset: usize,
    },
    Activation {
        name: String,
        activation: String,
        alpha: f32,
    },
    MaxPool2d {
        name: String,
        ph: usize,
        pw: usize,
        sh: usize,
        sw: usize,
        padding: String,
    },
    AvgPool2d {
        name: String,
        ph: usize,
        pw: usize,
        sh: usize,
        sw: usize,
        padding: String,
    },
    GlobalAvgPool2d {
        name: String,
    },
    GlobalMaxPool2d {
        name: String,
    },
    Flatten {
        name: String,
    },
    Dense {
        name: String,
        in_units: usize,
        out_units: usize,
        activation: String,
        w_offset: usize,
        w_len: usize,
        b_offset: usize,
        b_len: usize,
    },
}

impl RcnnLayerSpec {
    fn summary(&self) -> (&str, &str) {
        match self {
            RcnnLayerSpec::Rescaling { name, .. } => (name, "Rescaling"),
            RcnnLayerSpec::ZeroPadding2d { name, .. } => (name, "ZeroPadding2D"),
            RcnnLayerSpec::Conv2d { name, .. } => (name, "Conv2D"),
            RcnnLayerSpec::DepthwiseConv2d { name, .. } => (name, "DepthwiseConv2D"),
            RcnnLayerSpec::BatchNorm { name, .. } => (name, "BatchNormalization"),
            RcnnLayerSpec::Activation { name, activation, .. } => (name, activation),
            RcnnLayerSpec::MaxPool2d { name, .. } => (name, "MaxPooling2D"),
            RcnnLayerSpec::AvgPool2d { name, .. } => (name, "AveragePooling2D"),
            RcnnLayerSpec::GlobalAvgPool2d { name } => (name, "GlobalAveragePooling2D"),
            RcnnLayerSpec::GlobalMaxPool2d { name } => (name, "GlobalMaxPooling2D"),
            RcnnLayerSpec::Flatten { name } => (name, "Flatten"),
            RcnnLayerSpec::Dense { name, .. } => (name, "Dense"),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RcnnHeader {
    version: u32,
    input_shape: [usize; 3],
    num_classes: usize,
    layers: Vec<RcnnLayerSpec>,
}

#[derive(Clone, Default)]
struct PersistentAdamState {
    step: i32,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl PersistentAdamState {
    fn ensure_len(&mut self, len: usize) {
        if self.m.len() != len {
            self.step = 0;
            self.m = vec![0.0; len];
            self.v = vec![0.0; len];
        }
    }
}

#[derive(Clone)]
struct ReplaySample {
    tensor_bgr_f32: Vec<f32>,
    conv_tail_input: Option<(Vec<f32>, usize, usize, usize)>,
    head_features: Option<Vec<f32>>,
    label: usize,
    was_misclassified: bool,
}

#[derive(Clone, Default)]
struct ReplayBuffer {
    per_class: [Vec<ReplaySample>; NUM_CLASSES],
    replace_cursor: [usize; NUM_CLASSES],
}

impl ReplayBuffer {
    const MAX_PER_CLASS: usize = 40;

    fn clear(&mut self) {
        for v in &mut self.per_class {
            v.clear();
        }
        self.replace_cursor = [0; NUM_CLASSES];
    }

    fn push(&mut self, sample: ReplaySample) {
        let c = sample.label;
        if c >= NUM_CLASSES {
            return;
        }
        let bucket = &mut self.per_class[c];
        if bucket.len() < Self::MAX_PER_CLASS {
            bucket.push(sample);
            return;
        }
        // Pertahankan sampel sulit lebih lama: cari sampel mudah terlebih dahulu untuk diganti
        let len = bucket.len();
        let start = self.replace_cursor[c] % len;
        let mut chosen_slot = start;
        for offset in 0..len {
            let idx = (start + offset) % len;
            if !bucket[idx].was_misclassified {
                chosen_slot = idx;
                break;
            }
        }
        bucket[chosen_slot] = sample;
        self.replace_cursor[c] = (chosen_slot + 1) % len;
    }

    fn sample_balanced(&self, max_per_class: usize) -> Vec<&ReplaySample> {
        let mut out = Vec::new();
        for bucket in &self.per_class {
            if bucket.is_empty() {
                continue;
            }
            // Ambil seluruh hard samples terlebih dahulu (hingga kuota), sisanya sampel terbaru
            let mut added = 0usize;
            for item in bucket.iter().rev() {
                if item.was_misclassified && added < max_per_class {
                    out.push(item);
                    added += 1;
                }
            }
            for item in bucket.iter().rev() {
                if !item.was_misclassified && added < max_per_class {
                    out.push(item);
                    added += 1;
                }
            }
        }
        out
    }
}

struct TrainItem<'a> {
    input_vec: Vec<f32>,
    in_h: usize,
    in_w: usize,
    in_c: usize,
    label: usize,
    sample_weight: f32,
    _marker: std::marker::PhantomData<&'a ()>,
}

enum LayerCache {
    Conv2d {
        input: Vec<f32>,
        in_h: usize,
        in_w: usize,
        pre_act: Vec<f32>,
    },
    MaxPool2d {
        in_len: usize,
        argmax: Vec<isize>,
    },
    AvgPool2d {
        in_h: usize,
        in_w: usize,
        in_c: usize,
        out_h: usize,
        out_w: usize,
    },
    GlobalAvgPool2d {
        in_h: usize,
        in_w: usize,
        in_c: usize,
    },
    GlobalMaxPool2d {
        in_len: usize,
        argmax: Vec<isize>,
    },
    ZeroPadding2d {
        in_h: usize,
        in_w: usize,
        in_c: usize,
    },
    Activation {
        pre_act: Vec<f32>,
    },
    Dense {
        input: Vec<f32>,
        pre_act: Vec<f32>,
    },
    Passthrough,
}

#[derive(Clone)]
struct RcnnModel {
    header: RcnnHeader,
    weights: Vec<f32>,
}

impl RcnnModel {
    fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 || &bytes[0..4] != b"RCNN" {
            return Err("Format file .rcnn tidak valid (magic header salah).".to_string());
        }
        let hlen = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if bytes.len() < 8 + hlen {
            return Err("Header file .rcnn terpotong.".to_string());
        }
        let header: RcnnHeader = serde_json::from_slice(&bytes[8..8 + hlen])
            .map_err(|e| format!("Gagal membaca header JSON .rcnn: {}", e))?;

        let w_bytes = &bytes[8 + hlen..];
        if w_bytes.len() % 4 != 0 {
            return Err("Panjang blok bobot float32 tidak valid.".to_string());
        }
        let mut weights = Vec::with_capacity(w_bytes.len() / 4);
        for chunk in w_bytes.chunks_exact(4) {
            weights.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        Ok(Self { header, weights })
    }

    fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let header_bytes = serde_json::to_vec(&self.header)
            .map_err(|e| format!("Gagal serialisasi header .rcnn: {}", e))?;
        let mut out = Vec::with_capacity(8 + header_bytes.len() + self.weights.len() * 4);
        out.extend_from_slice(b"RCNN");
        out.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        for &w in &self.weights {
            out.extend_from_slice(&w.to_le_bytes());
        }
        Ok(out)
    }

    fn save_to_file(&self, path: &Path) -> Result<(), String> {
        let bytes = self.to_bytes()?;
        std::fs::write(path, bytes).map_err(|e| format!("Gagal menyimpan '{}': {}", path.display(), e))
    }

    fn apply_scalar_act(x: f32, act: &str, alpha: f32) -> f32 {
        match act {
            "relu" => x.max(0.0),
            "relu6" => x.clamp(0.0, 6.0),
            "leaky_relu" => {
                if x >= 0.0 {
                    x
                } else {
                    x * alpha
                }
            }
            "sigmoid" => 1.0 / (1.0 + (-x).exp()),
            "tanh" => x.tanh(),
            "silu" | "swish" => x / (1.0 + (-x).exp()),
            _ => x,
        }
    }

    fn act_derivative(pre_act: f32, act: &str, alpha: f32) -> f32 {
        match act {
            "relu" => {
                if pre_act > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            "relu6" => {
                if pre_act > 0.0 && pre_act < 6.0 {
                    1.0
                } else {
                    0.0
                }
            }
            "leaky_relu" => {
                if pre_act >= 0.0 {
                    1.0
                } else {
                    alpha
                }
            }
            "sigmoid" => {
                let s = 1.0 / (1.0 + (-pre_act).exp());
                s * (1.0 - s)
            }
            "tanh" => {
                let t = pre_act.tanh();
                1.0 - t * t
            }
            "silu" | "swish" => {
                let s = 1.0 / (1.0 + (-pre_act).exp());
                s + pre_act * s * (1.0 - s)
            }
            _ => 1.0,
        }
    }

    fn softmax_inplace(v: &mut [f32]) {
        if v.is_empty() {
            return;
        }
        let max_v = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for x in v.iter_mut() {
            *x = (*x - max_v).exp();
            sum += *x;
        }
        let denom = sum.max(1e-12);
        for x in v.iter_mut() {
            *x /= denom;
        }
    }

    fn conv_out_dim(in_len: usize, k: usize, s: usize, padding: &str) -> (usize, usize) {
        if padding == "same" {
            let out_len = (in_len + s - 1) / s;
            let pad_total = ((out_len.saturating_sub(1)) * s + k).saturating_sub(in_len);
            (out_len, pad_total / 2)
        } else {
            let out_len = (in_len.saturating_sub(k)) / s + 1;
            (out_len.max(1), 0)
        }
    }

    fn last_conv2d_index(&self) -> Option<usize> {
        self.header
            .layers
            .iter()
            .rposition(|l| matches!(l, RcnnLayerSpec::Conv2d { .. }))
    }

    fn first_dense_index(&self) -> Option<usize> {
        self.header
            .layers
            .iter()
            .position(|l| matches!(l, RcnnLayerSpec::Dense { .. }))
    }

    fn forward_spatial_step(
        &self,
        layer: &RcnnLayerSpec,
        cur: &[f32],
        cur_h: usize,
        cur_w: usize,
        cur_c: usize,
    ) -> (Vec<f32>, usize, usize, usize) {
        match layer {
            RcnnLayerSpec::Rescaling { scale, offset, .. } => {
                let next = cur.iter().map(|&v| v * scale + offset).collect();
                (next, cur_h, cur_w, cur_c)
            }
            RcnnLayerSpec::ZeroPadding2d {
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                ..
            } => {
                let nh = cur_h + pad_top + pad_bottom;
                let nw = cur_w + pad_left + pad_right;
                let mut next = vec![0.0f32; nh * nw * cur_c];
                for y in 0..cur_h {
                    for x in 0..cur_w {
                        let src_off = (y * cur_w + x) * cur_c;
                        let dst_off = ((y + pad_top) * nw + (x + pad_left)) * cur_c;
                        next[dst_off..dst_off + cur_c].copy_from_slice(&cur[src_off..src_off + cur_c]);
                    }
                }
                (next, nh, nw, cur_c)
            }
            RcnnLayerSpec::Conv2d {
                in_c,
                out_c,
                kh,
                kw,
                sh,
                sw,
                padding,
                activation,
                w_offset,
                w_len,
                b_offset,
                b_len,
                ..
            } => {
                let (oh, pad_t) = Self::conv_out_dim(cur_h, *kh, *sh, padding);
                let (ow, pad_l) = Self::conv_out_dim(cur_w, *kw, *sw, padding);
                let kernel = &self.weights[*w_offset..*w_offset + *w_len];
                let bias = &self.weights[*b_offset..*b_offset + *b_len];
                let mut out = vec![0.0f32; oh * ow * *out_c];

                let k_stride_oc = *kh * *kw * *in_c;
                for oy in 0..oh {
                    for ox in 0..ow {
                        let out_pix = (oy * ow + ox) * *out_c;
                        for oc in 0..*out_c {
                            let mut sum = bias[oc];
                            let k_oc = oc * k_stride_oc;
                            for ky in 0..*kh {
                                let iy = oy as isize * *sh as isize + ky as isize - pad_t as isize;
                                if iy < 0 || iy >= cur_h as isize {
                                    continue;
                                }
                                for kx in 0..*kw {
                                    let ix =
                                        ox as isize * *sw as isize + kx as isize - pad_l as isize;
                                    if ix < 0 || ix >= cur_w as isize {
                                        continue;
                                    }
                                    let in_off = (iy as usize * cur_w + ix as usize) * *in_c;
                                    let k_off = k_oc + (ky * *kw + kx) * *in_c;
                                    let in_slice = &cur[in_off..in_off + *in_c];
                                    let k_slice = &kernel[k_off..k_off + *in_c];
                                    for ic in 0..*in_c {
                                        sum += in_slice[ic] * k_slice[ic];
                                    }
                                }
                            }
                            out[out_pix + oc] = Self::apply_scalar_act(sum, activation, 0.01);
                        }
                    }
                }
                (out, oh, ow, *out_c)
            }
            RcnnLayerSpec::DepthwiseConv2d {
                in_c,
                depth_mult,
                kh,
                kw,
                sh,
                sw,
                padding,
                activation,
                w_offset,
                w_len,
                b_offset,
                b_len,
                ..
            } => {
                let (oh, pad_t) = Self::conv_out_dim(cur_h, *kh, *sh, padding);
                let (ow, pad_l) = Self::conv_out_dim(cur_w, *kw, *sw, padding);
                let out_c = *in_c * *depth_mult;
                let kernel = &self.weights[*w_offset..*w_offset + *w_len];
                let bias = &self.weights[*b_offset..*b_offset + *b_len];
                let mut out = vec![0.0f32; oh * ow * out_c];

                for oy in 0..oh {
                    for ox in 0..ow {
                        let out_pix = (oy * ow + ox) * out_c;
                        for ic in 0..*in_c {
                            for dm in 0..*depth_mult {
                                let oc = ic * *depth_mult + dm;
                                let mut sum = bias[oc];
                                for ky in 0..*kh {
                                    let iy =
                                        oy as isize * *sh as isize + ky as isize - pad_t as isize;
                                    if iy < 0 || iy >= cur_h as isize {
                                        continue;
                                    }
                                    for kx in 0..*kw {
                                        let ix = ox as isize * *sw as isize + kx as isize
                                            - pad_l as isize;
                                        if ix < 0 || ix >= cur_w as isize {
                                            continue;
                                        }
                                        let in_val =
                                            cur[(iy as usize * cur_w + ix as usize) * *in_c + ic];
                                        let k_val = kernel
                                            [((ky * *kw + kx) * *in_c + ic) * *depth_mult + dm];
                                        sum += in_val * k_val;
                                    }
                                }
                                out[out_pix + oc] = Self::apply_scalar_act(sum, activation, 0.01);
                            }
                        }
                    }
                }
                (out, oh, ow, out_c)
            }
            RcnnLayerSpec::BatchNorm {
                channels,
                scale_offset,
                shift_offset,
                ..
            } => {
                let scale = &self.weights[*scale_offset..*scale_offset + *channels];
                let shift = &self.weights[*shift_offset..*shift_offset + *channels];
                let mut out = cur.to_vec();
                for (idx, val) in out.iter_mut().enumerate() {
                    let c = idx % *channels;
                    *val = *val * scale[c] + shift[c];
                }
                (out, cur_h, cur_w, cur_c)
            }
            RcnnLayerSpec::Activation {
                activation, alpha, ..
            } => {
                let mut out = cur.to_vec();
                if activation == "softmax" {
                    Self::softmax_inplace(&mut out);
                } else {
                    for val in &mut out {
                        *val = Self::apply_scalar_act(*val, activation, *alpha);
                    }
                }
                (out, cur_h, cur_w, cur_c)
            }
            RcnnLayerSpec::MaxPool2d {
                ph,
                pw,
                sh,
                sw,
                padding,
                ..
            } => {
                let (oh, pad_t) = Self::conv_out_dim(cur_h, *ph, *sh, padding);
                let (ow, pad_l) = Self::conv_out_dim(cur_w, *pw, *sw, padding);
                let mut out = vec![0.0f32; oh * ow * cur_c];
                for oy in 0..oh {
                    for ox in 0..ow {
                        let out_pix = (oy * ow + ox) * cur_c;
                        for c in 0..cur_c {
                            let mut max_v = f32::NEG_INFINITY;
                            let mut found = false;
                            for py in 0..*ph {
                                let iy = oy as isize * *sh as isize + py as isize - pad_t as isize;
                                if iy < 0 || iy >= cur_h as isize {
                                    continue;
                                }
                                for px in 0..*pw {
                                    let ix =
                                        ox as isize * *sw as isize + px as isize - pad_l as isize;
                                    if ix < 0 || ix >= cur_w as isize {
                                        continue;
                                    }
                                    let v = cur[(iy as usize * cur_w + ix as usize) * cur_c + c];
                                    if !found || v > max_v {
                                        max_v = v;
                                        found = true;
                                    }
                                }
                            }
                            out[out_pix + c] = if found { max_v } else { 0.0 };
                        }
                    }
                }
                (out, oh, ow, cur_c)
            }
            RcnnLayerSpec::AvgPool2d {
                ph,
                pw,
                sh,
                sw,
                padding,
                ..
            } => {
                let (oh, pad_t) = Self::conv_out_dim(cur_h, *ph, *sh, padding);
                let (ow, pad_l) = Self::conv_out_dim(cur_w, *pw, *sw, padding);
                let mut out = vec![0.0f32; oh * ow * cur_c];
                for oy in 0..oh {
                    for ox in 0..ow {
                        let out_pix = (oy * ow + ox) * cur_c;
                        for c in 0..cur_c {
                            let mut sum = 0.0f32;
                            let mut count = 0usize;
                            for py in 0..*ph {
                                let iy = oy as isize * *sh as isize + py as isize - pad_t as isize;
                                if iy < 0 || iy >= cur_h as isize {
                                    continue;
                                }
                                for px in 0..*pw {
                                    let ix =
                                        ox as isize * *sw as isize + px as isize - pad_l as isize;
                                    if ix < 0 || ix >= cur_w as isize {
                                        continue;
                                    }
                                    sum += cur[(iy as usize * cur_w + ix as usize) * cur_c + c];
                                    count += 1;
                                }
                            }
                            out[out_pix + c] = if count > 0 { sum / count as f32 } else { 0.0 };
                        }
                    }
                }
                (out, oh, ow, cur_c)
            }
            RcnnLayerSpec::GlobalAvgPool2d { .. } => {
                let mut out = vec![0.0f32; cur_c];
                let n = (cur_h * cur_w).max(1) as f32;
                for y in 0..cur_h {
                    for x in 0..cur_w {
                        let off = (y * cur_w + x) * cur_c;
                        for c in 0..cur_c {
                            out[c] += cur[off + c];
                        }
                    }
                }
                for v in &mut out {
                    *v /= n;
                }
                (out, 1, 1, cur_c)
            }
            RcnnLayerSpec::GlobalMaxPool2d { .. } => {
                let mut out = vec![f32::NEG_INFINITY; cur_c];
                for y in 0..cur_h {
                    for x in 0..cur_w {
                        let off = (y * cur_w + x) * cur_c;
                        for c in 0..cur_c {
                            out[c] = out[c].max(cur[off + c]);
                        }
                    }
                }
                for v in &mut out {
                    if !v.is_finite() {
                        *v = 0.0;
                    }
                }
                (out, 1, 1, cur_c)
            }
            RcnnLayerSpec::Flatten { .. } => (cur.to_vec(), 1, 1, cur.len()),
            RcnnLayerSpec::Dense {
                in_units,
                out_units,
                activation,
                w_offset,
                w_len,
                b_offset,
                b_len,
                ..
            } => {
                let kernel = &self.weights[*w_offset..*w_offset + *w_len];
                let bias = &self.weights[*b_offset..*b_offset + *b_len];
                let mut out = vec![0.0f32; *out_units];
                for o in 0..*out_units {
                    let row = &kernel[o * *in_units..(o + 1) * *in_units];
                    let mut sum = bias[o];
                    for i in 0..(*in_units).min(cur.len()) {
                        sum += cur[i] * row[i];
                    }
                    out[o] = sum;
                }
                if activation == "softmax" {
                    Self::softmax_inplace(&mut out);
                } else {
                    for v in &mut out {
                        *v = Self::apply_scalar_act(*v, activation, 0.01);
                    }
                }
                (out, 1, 1, *out_units)
            }
        }
    }

    fn predict_with_stages(&self, tensor_bgr: &[f32]) -> InferenceResult {
        let mut cur = tensor_bgr.to_vec();
        let mut cur_h = self.header.input_shape[0];
        let mut cur_w = self.header.input_shape[1];
        let mut cur_c = self.header.input_shape[2];
        let mut is_spatial = true;

        let last_conv_idx = self.last_conv2d_index();
        let mut conv_tail_input: Option<(Vec<f32>, usize, usize, usize)> = None;

        let mut cnn_steps: Vec<CnnStepData> = Vec::new();
        let mut conv_counter = 0usize;
        let mut last_top_indices: Option<Vec<usize>> = None;

        let mut flatten_info: Option<FlattenData> = None;
        let mut prev_indices: Vec<usize> = Vec::new();
        let mut dense_entries: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut head_features: Option<Vec<f32>> = None;

        let conv_subtitles = [
            "Deteksi Tepi & Warna",
            "Tekstur & Bentuk Dasar",
            "Fitur Objek Kompleks",
            "Representasi Fitur Tinggi",
        ];

        let total_layers = self.header.layers.len();
        let mut i = 0usize;

        while i < total_layers {
            if last_conv_idx == Some(i) {
                conv_tail_input = Some((cur.clone(), cur_h, cur_w, cur_c));
            }
            let layer = &self.header.layers[i];

            match layer {
                RcnnLayerSpec::Rescaling { .. } | RcnnLayerSpec::ZeroPadding2d { .. } => {
                    let (nx, nh, nw, nc) = self.forward_spatial_step(layer, &cur, cur_h, cur_w, cur_c);
                    cur = nx;
                    cur_h = nh;
                    cur_w = nw;
                    cur_c = nc;
                    i += 1;
                }

                RcnnLayerSpec::Conv2d {
                    name,
                    in_c,
                    out_c,
                    kh,
                    kw,
                    w_offset,
                    w_len,
                    b_offset,
                    b_len,
                    ..
                } => {
                    let src_slice = cur.clone();
                    let (src_h, src_w, src_c) = (cur_h, cur_w, cur_c);

                    let (mut next, nh, nw, nc) =
                        self.forward_spatial_step(layer, &cur, cur_h, cur_w, cur_c);

                    let mut j = i + 1;
                    while j < total_layers {
                        match &self.header.layers[j] {
                            RcnnLayerSpec::BatchNorm { .. } | RcnnLayerSpec::Activation { .. } => {
                                let (nnx, _, _, _) =
                                    self.forward_spatial_step(&self.header.layers[j], &next, nh, nw, nc);
                                next = nnx;
                                j += 1;
                            }
                            _ => break,
                        }
                    }

                    if conv_counter < 4 {
                        let means = compute_channel_means(&next, nh, nw, nc);
                        let top_k = nc.min(16);
                        let top_indices = top_k_indices(&means, top_k);
                        last_top_indices = Some(top_indices.clone());

                        let map_h = nh.min(48);
                        let map_w = nw.min(48);
                        let mut packed = Vec::with_capacity(top_k * map_h * map_w);
                        let mut top_means = Vec::with_capacity(top_k);
                        for &f_idx in &top_indices {
                            top_means.push(means[f_idx]);
                            packed.extend(downsample_channel_u8(&next, nh, nw, nc, f_idx, map_h, map_w));
                        }

                        let micro_src_sz = src_h.clamp(16, 36);
                        let micro_out_sz = nh.clamp(16, 36);
                        let primary_src_u8 = if conv_counter == 0 && src_c == 3 {
                            downsample_bgr_luma_u8(&src_slice, src_h, src_w, micro_src_sz, micro_src_sz)
                        } else {
                            let prev_means = compute_channel_means(&src_slice, src_h, src_w, src_c);
                            let best_prev = top_k_indices(&prev_means, 1).first().copied().unwrap_or(0);
                            downsample_channel_u8(
                                &src_slice,
                                src_h,
                                src_w,
                                src_c,
                                best_prev,
                                micro_src_sz,
                                micro_src_sz,
                            )
                        };
                        let best_out_f = top_indices.first().copied().unwrap_or(0);
                        let primary_map_u8 = downsample_channel_u8(
                            &next,
                            nh,
                            nw,
                            nc,
                            best_out_f,
                            micro_out_sz,
                            micro_out_sz,
                        );

                        let kernel = &self.weights[*w_offset..*w_offset + *w_len];
                        let bias = &self.weights[*b_offset..*b_offset + *b_len];
                        let k_oc = best_out_f * (*kh * *kw * *in_c);
                        let mut k_weights_2d = Vec::with_capacity(*kh * *kw);
                        for p in 0..(*kh * *kw) {
                            let mut avg = 0.0f32;
                            for ic in 0..*in_c {
                                avg += kernel[k_oc + p * *in_c + ic];
                            }
                            k_weights_2d.push(avg / (*in_c).max(1) as f32);
                        }
                        let bias_val = bias.get(best_out_f).copied().unwrap_or(0.0);

                        cnn_steps.push(CnnStepData {
                            kind: CnnStepKind::Conv,
                            layer_name: name.clone(),
                            subtitle: conv_subtitles[conv_counter.min(conv_subtitles.len() - 1)]
                                .to_string(),
                            input_hw: [src_h, src_w],
                            output_hw: [nh, nw],
                            channels: *out_c,
                            kernel_or_pool_size: [*kh, *kw],
                            kernel_weights: k_weights_2d,
                            bias_val,
                            top_indices,
                            mean_activations: top_means,
                            montage_maps_u8: packed,
                            map_w,
                            map_h,
                            num_maps: top_k,
                            primary_source_u8: primary_src_u8,
                            source_w: micro_src_sz,
                            source_h: micro_src_sz,
                            primary_map_u8,
                            primary_w: micro_out_sz,
                            primary_h: micro_out_sz,
                        });
                    }

                    conv_counter += 1;
                    cur = next;
                    cur_h = nh;
                    cur_w = nw;
                    cur_c = nc;
                    i = j;
                }

                RcnnLayerSpec::DepthwiseConv2d {
                    name,
                    kh,
                    kw,
                    w_offset,
                    w_len,
                    b_offset,
                    b_len,
                    in_c,
                    depth_mult,
                    ..
                } => {
                    let src_slice = cur.clone();
                    let (src_h, src_w, src_c) = (cur_h, cur_w, cur_c);
                    let (mut next, nh, nw, nc) =
                        self.forward_spatial_step(layer, &cur, cur_h, cur_w, cur_c);

                    let mut j = i + 1;
                    while j < total_layers {
                        match &self.header.layers[j] {
                            RcnnLayerSpec::BatchNorm { .. } | RcnnLayerSpec::Activation { .. } => {
                                let (nnx, _, _, _) =
                                    self.forward_spatial_step(&self.header.layers[j], &next, nh, nw, nc);
                                next = nnx;
                                j += 1;
                            }
                            _ => break,
                        }
                    }

                    if conv_counter < 4 {
                        let means = compute_channel_means(&next, nh, nw, nc);
                        let top_k = nc.min(16);
                        let top_indices = top_k_indices(&means, top_k);
                        last_top_indices = Some(top_indices.clone());
                        let map_h = nh.min(48);
                        let map_w = nw.min(48);
                        let mut packed = Vec::with_capacity(top_k * map_h * map_w);
                        let mut top_means = Vec::with_capacity(top_k);
                        for &f_idx in &top_indices {
                            top_means.push(means[f_idx]);
                            packed.extend(downsample_channel_u8(&next, nh, nw, nc, f_idx, map_h, map_w));
                        }
                        let micro_src_sz = src_h.clamp(16, 36);
                        let micro_out_sz = nh.clamp(16, 36);
                        let prev_means = compute_channel_means(&src_slice, src_h, src_w, src_c);
                        let best_prev = top_k_indices(&prev_means, 1).first().copied().unwrap_or(0);
                        let primary_src_u8 = downsample_channel_u8(
                            &src_slice,
                            src_h,
                            src_w,
                            src_c,
                            best_prev,
                            micro_src_sz,
                            micro_src_sz,
                        );
                        let best_out_f = top_indices.first().copied().unwrap_or(0);
                        let primary_map_u8 = downsample_channel_u8(
                            &next,
                            nh,
                            nw,
                            nc,
                            best_out_f,
                            micro_out_sz,
                            micro_out_sz,
                        );
                        let kernel = &self.weights[*w_offset..*w_offset + *w_len];
                        let bias = &self.weights[*b_offset..*b_offset + *b_len];
                        let ic_f = best_out_f / (*depth_mult).max(1);
                        let dm_f = best_out_f % (*depth_mult).max(1);
                        let mut k_weights_2d = Vec::with_capacity(*kh * *kw);
                        for p in 0..(*kh * *kw) {
                            k_weights_2d.push(kernel[(p * *in_c + ic_f) * *depth_mult + dm_f]);
                        }
                        cnn_steps.push(CnnStepData {
                            kind: CnnStepKind::Conv,
                            layer_name: name.clone(),
                            subtitle: conv_subtitles[conv_counter.min(conv_subtitles.len() - 1)]
                                .to_string(),
                            input_hw: [src_h, src_w],
                            output_hw: [nh, nw],
                            channels: nc,
                            kernel_or_pool_size: [*kh, *kw],
                            kernel_weights: k_weights_2d,
                            bias_val: bias.get(best_out_f).copied().unwrap_or(0.0),
                            top_indices,
                            mean_activations: top_means,
                            montage_maps_u8: packed,
                            map_w,
                            map_h,
                            num_maps: top_k,
                            primary_source_u8: primary_src_u8,
                            source_w: micro_src_sz,
                            source_h: micro_src_sz,
                            primary_map_u8,
                            primary_w: micro_out_sz,
                            primary_h: micro_out_sz,
                        });
                    }
                    conv_counter += 1;
                    cur = next;
                    cur_h = nh;
                    cur_w = nw;
                    cur_c = nc;
                    i = j;
                }

                RcnnLayerSpec::MaxPool2d { name, ph, pw, .. }
                | RcnnLayerSpec::AvgPool2d { name, ph, pw, .. } => {
                    let is_max = matches!(layer, RcnnLayerSpec::MaxPool2d { .. });
                    let src_slice = cur.clone();
                    let (src_h, src_w, src_c) = (cur_h, cur_w, cur_c);
                    let (next, nh, nw, nc) =
                        self.forward_spatial_step(layer, &cur, cur_h, cur_w, cur_c);

                    if cnn_steps.len() < 8 {
                        let means = compute_channel_means(&next, nh, nw, nc);
                        let top_indices = match &last_top_indices {
                            Some(prev) if !prev.is_empty() && prev.iter().all(|&x| x < nc) => {
                                prev.clone()
                            }
                            _ => top_k_indices(&means, nc.min(16)),
                        };

                        let map_h = nh.min(48);
                        let map_w = nw.min(48);
                        let mut packed = Vec::with_capacity(top_indices.len() * map_h * map_w);
                        let mut top_means = Vec::with_capacity(top_indices.len());
                        for &f_idx in &top_indices {
                            top_means.push(means[f_idx]);
                            packed.extend(downsample_channel_u8(&next, nh, nw, nc, f_idx, map_h, map_w));
                        }

                        let micro_out_sz = nh.clamp(8, 16);
                        let micro_src_sz = micro_out_sz * 2;
                        let best_ch = top_indices.first().copied().unwrap_or(0);
                        let src_ch = if best_ch < src_c { best_ch } else { 0 };
                        let primary_src_u8 = downsample_channel_u8(
                            &src_slice,
                            src_h,
                            src_w,
                            src_c,
                            src_ch,
                            micro_src_sz,
                            micro_src_sz,
                        );
                        let primary_map_u8 = downsample_channel_u8(
                            &next,
                            nh,
                            nw,
                            nc,
                            best_ch,
                            micro_out_sz,
                            micro_out_sz,
                        );

                        cnn_steps.push(CnnStepData {
                            kind: CnnStepKind::Pool,
                            layer_name: name.clone(),
                            subtitle: format!(
                                "Reduksi {} {}x{}",
                                if is_max { "MaxPool" } else { "AvgPool" },
                                ph,
                                pw
                            ),
                            input_hw: [src_h, src_w],
                            output_hw: [nh, nw],
                            channels: nc,
                            kernel_or_pool_size: [*ph, *pw],
                            kernel_weights: Vec::new(),
                            bias_val: 0.0,
                            top_indices: top_indices.clone(),
                            mean_activations: top_means,
                            montage_maps_u8: packed,
                            map_w,
                            map_h,
                            num_maps: top_indices.len(),
                            primary_source_u8: primary_src_u8,
                            source_w: micro_src_sz,
                            source_h: micro_src_sz,
                            primary_map_u8,
                            primary_w: micro_out_sz,
                            primary_h: micro_out_sz,
                        });
                    }

                    cur = next;
                    cur_h = nh;
                    cur_w = nw;
                    cur_c = nc;
                    i += 1;
                }

                RcnnLayerSpec::GlobalAvgPool2d { name }
                | RcnnLayerSpec::GlobalMaxPool2d { name }
                | RcnnLayerSpec::Flatten { name } => {
                    let (next, _, _, _) =
                        self.forward_spatial_step(layer, &cur, cur_h, cur_w, cur_c);
                    is_spatial = false;
                    let total_dims = next.len();
                    prev_indices = pick_representative_indices(&next, 16, false);
                    let raw_values: Vec<f32> = prev_indices.iter().map(|&idx| next[idx]).collect();
                    let max_v = raw_values
                        .iter()
                        .map(|v| v.abs())
                        .fold(1e-6f32, f32::max);
                    let activations = raw_values
                        .iter()
                        .map(|&v| (v.max(0.0) / max_v).clamp(0.0, 1.0))
                        .collect();

                    flatten_info = Some(FlattenData {
                        layer_name: name.clone(),
                        total_dims,
                        activations,
                        raw_values,
                    });
                    cur = next;
                    cur_h = 1;
                    cur_w = 1;
                    cur_c = total_dims;
                    i += 1;
                }

                RcnnLayerSpec::Dense { .. } => {
                    if head_features.is_none() {
                        head_features = Some(cur.clone());
                    }
                    if is_spatial {
                        is_spatial = false;
                        let total_dims = cur.len();
                        prev_indices = pick_representative_indices(&cur, 16, false);
                        let raw_values: Vec<f32> =
                            prev_indices.iter().map(|&idx| cur[idx]).collect();
                        let max_v = raw_values
                            .iter()
                            .map(|v| v.abs())
                            .fold(1e-6f32, f32::max);
                        let activations = raw_values
                            .iter()
                            .map(|&v| (v.max(0.0) / max_v).clamp(0.0, 1.0))
                            .collect();
                        flatten_info = Some(FlattenData {
                            layer_name: "Flatten".to_string(),
                            total_dims,
                            activations,
                            raw_values,
                        });
                    }

                    let (mut next, _, _, nc) =
                        self.forward_spatial_step(layer, &cur, 1, 1, cur.len());
                    let mut j = i + 1;
                    while j < total_layers {
                        match &self.header.layers[j] {
                            RcnnLayerSpec::BatchNorm { .. } | RcnnLayerSpec::Activation { .. } => {
                                let (nnx, _, _, _) = self.forward_spatial_step(
                                    &self.header.layers[j],
                                    &next,
                                    1,
                                    1,
                                    nc,
                                );
                                next = nnx;
                                j += 1;
                            }
                            _ => break,
                        }
                    }

                    dense_entries.push((i, next.clone()));
                    cur = next;
                    cur_h = 1;
                    cur_w = 1;
                    cur_c = nc;
                    i = j;
                }

                RcnnLayerSpec::BatchNorm { .. } | RcnnLayerSpec::Activation { .. } => {
                    let (next, nh, nw, nc) =
                        self.forward_spatial_step(layer, &cur, cur_h, cur_w, cur_c);
                    cur = next;
                    cur_h = nh;
                    cur_w = nw;
                    cur_c = nc;
                    i += 1;
                }
            }
        }

        let mut final_probs = cur.clone();
        if final_probs.len() == NUM_CLASSES {
            let sum: f32 = final_probs.iter().sum();
            let has_neg = final_probs.iter().any(|&v| v < -1e-4);
            if has_neg || (sum - 1.0).abs() > 0.05 {
                Self::softmax_inplace(&mut final_probs);
            }
        }
        let mut predictions = [0.0f32; NUM_CLASSES];
        for (k, &v) in final_probs.iter().take(NUM_CLASSES).enumerate() {
            predictions[k] = v;
        }

        let flatten = flatten_info.unwrap_or_else(|| {
            prev_indices = pick_representative_indices(&cur, 16, false);
            let raw_values: Vec<f32> = prev_indices.iter().map(|&idx| cur[idx]).collect();
            let max_v = raw_values
                .iter()
                .map(|v| v.abs())
                .fold(1e-6f32, f32::max);
            FlattenData {
                layer_name: "Flatten".to_string(),
                total_dims: cur.len(),
                activations: raw_values
                    .iter()
                    .map(|&v| (v.max(0.0) / max_v).clamp(0.0, 1.0))
                    .collect(),
                raw_values,
            }
        });

        let mut dense_layers = Vec::with_capacity(dense_entries.len());
        let mut cur_prev_indices = prev_indices;

        for (d_idx, (layer_idx, d_vec)) in dense_entries.iter().enumerate() {
            let is_output = d_idx + 1 == dense_entries.len();
            if let RcnnLayerSpec::Dense {
                name,
                in_units,
                out_units,
                w_offset,
                w_len,
                ..
            } = &self.header.layers[*layer_idx]
            {
                let (unit_indices, raw_values, activations) = if is_output {
                    let ui: Vec<usize> = (0..NUM_CLASSES).collect();
                    let rv = predictions.to_vec();
                    (ui, rv.clone(), rv)
                } else {
                    let ui = pick_representative_indices(d_vec, 14, true);
                    let rv: Vec<f32> = ui.iter().map(|&u| d_vec[u]).collect();
                    let max_v = rv.iter().map(|v| v.max(0.0)).fold(1e-6f32, f32::max);
                    let acts = rv.iter().map(|&v| (v.max(0.0) / max_v).clamp(0.0, 1.0)).collect();
                    (ui, rv, acts)
                };

                let w_full = &self.weights[*w_offset..*w_offset + *w_len];
                let mut weights_matrix = Vec::with_capacity(cur_prev_indices.len());
                for &pi in &cur_prev_indices {
                    let mut row = Vec::with_capacity(unit_indices.len());
                    for &ui in &unit_indices {
                        if ui < *out_units && pi < *in_units {
                            row.push(w_full[ui * *in_units + pi]);
                        } else {
                            row.push(0.0);
                        }
                    }
                    weights_matrix.push(row);
                }

                dense_layers.push(DenseLayerData {
                    layer_name: name.clone(),
                    total_units: *out_units,
                    is_output,
                    activations,
                    raw_values,
                    unit_indices: unit_indices.clone(),
                    weights_matrix,
                });
                cur_prev_indices = unit_indices;
            }
        }

        InferenceResult {
            predictions,
            cnn_steps,
            flatten,
            dense_layers,
            head_features: head_features.unwrap_or_default(),
            conv_tail_input,
        }
    }

    fn extract_spatial_until(&self, tensor_bgr: &[f32], stop_idx: usize) -> (Vec<f32>, usize, usize, usize) {
        let mut cur = tensor_bgr.to_vec();
        let mut cur_h = self.header.input_shape[0];
        let mut cur_w = self.header.input_shape[1];
        let mut cur_c = self.header.input_shape[2];

        for layer in &self.header.layers[..stop_idx] {
            let (nx, nh, nw, nc) = self.forward_spatial_step(layer, &cur, cur_h, cur_w, cur_c);
            cur = nx;
            cur_h = nh;
            cur_w = nw;
            cur_c = nc;
        }
        (cur, cur_h, cur_w, cur_c)
    }

    /// Forward & Backward satu sampel pada sub-jaringan [train_start..=last_dense]
    /// dengan dukungan penuh Conv2D, MaxPool2D, AvgPool2D, GAP, Flatten, BatchNorm, Activation, Dense.
    fn accumulate_sample_gradients(
        &self,
        train_start: usize,
        last_dense_idx: usize,
        trainable_indices: &[usize],
        item: &TrainItem<'_>,
        grad_w: &mut [Vec<f32>],
        grad_b: &mut [Vec<f32>],
    ) {
        let mut cur = item.input_vec.clone();
        let mut cur_h = item.in_h;
        let mut cur_w = item.in_w;
        let mut cur_c = item.in_c;
        let mut caches: Vec<LayerCache> = Vec::with_capacity(last_dense_idx - train_start + 1);

        for l_idx in train_start..=last_dense_idx {
            let is_final_dense = l_idx == last_dense_idx;
            match &self.header.layers[l_idx] {
                RcnnLayerSpec::ZeroPadding2d {
                    pad_top,
                    pad_bottom,
                    pad_left,
                    pad_right,
                    ..
                } => {
                    caches.push(LayerCache::ZeroPadding2d {
                        in_h: cur_h,
                        in_w: cur_w,
                        in_c: cur_c,
                    });
                    let nh = cur_h + pad_top + pad_bottom;
                    let nw = cur_w + pad_left + pad_right;
                    let mut next = vec![0.0f32; nh * nw * cur_c];
                    for y in 0..cur_h {
                        for x in 0..cur_w {
                            let src_off = (y * cur_w + x) * cur_c;
                            let dst_off = ((y + pad_top) * nw + (x + pad_left)) * cur_c;
                            next[dst_off..dst_off + cur_c]
                                .copy_from_slice(&cur[src_off..src_off + cur_c]);
                        }
                    }
                    cur = next;
                    cur_h = nh;
                    cur_w = nw;
                }

                RcnnLayerSpec::Conv2d {
                    in_c,
                    out_c,
                    kh,
                    kw,
                    sh,
                    sw,
                    padding,
                    activation,
                    w_offset,
                    w_len,
                    b_offset,
                    b_len,
                    ..
                } => {
                    let (oh, pad_t) = Self::conv_out_dim(cur_h, *kh, *sh, padding);
                    let (ow, pad_l) = Self::conv_out_dim(cur_w, *kw, *sw, padding);
                    let kernel = &self.weights[*w_offset..*w_offset + *w_len];
                    let bias = &self.weights[*b_offset..*b_offset + *b_len];
                    let mut pre_act = vec![0.0f32; oh * ow * *out_c];
                    let mut out = vec![0.0f32; oh * ow * *out_c];

                    let k_stride_oc = *kh * *kw * *in_c;
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let out_pix = (oy * ow + ox) * *out_c;
                            for oc in 0..*out_c {
                                let mut sum = bias[oc];
                                let k_oc = oc * k_stride_oc;
                                for ky in 0..*kh {
                                    let iy =
                                        oy as isize * *sh as isize + ky as isize - pad_t as isize;
                                    if iy < 0 || iy >= cur_h as isize {
                                        continue;
                                    }
                                    for kx in 0..*kw {
                                        let ix = ox as isize * *sw as isize + kx as isize
                                            - pad_l as isize;
                                        if ix < 0 || ix >= cur_w as isize {
                                            continue;
                                        }
                                        let in_off = (iy as usize * cur_w + ix as usize) * *in_c;
                                        let k_off = k_oc + (ky * *kw + kx) * *in_c;
                                        let in_slice = &cur[in_off..in_off + *in_c];
                                        let k_slice = &kernel[k_off..k_off + *in_c];
                                        for ic in 0..*in_c {
                                            sum += in_slice[ic] * k_slice[ic];
                                        }
                                    }
                                }
                                pre_act[out_pix + oc] = sum;
                                out[out_pix + oc] = Self::apply_scalar_act(sum, activation, 0.01);
                            }
                        }
                    }
                    caches.push(LayerCache::Conv2d {
                        input: cur,
                        in_h: cur_h,
                        in_w: cur_w,
                        pre_act,
                    });
                    cur = out;
                    cur_h = oh;
                    cur_w = ow;
                    cur_c = *out_c;
                }

                RcnnLayerSpec::MaxPool2d {
                    ph,
                    pw,
                    sh,
                    sw,
                    padding,
                    ..
                } => {
                    let (oh, pad_t) = Self::conv_out_dim(cur_h, *ph, *sh, padding);
                    let (ow, pad_l) = Self::conv_out_dim(cur_w, *pw, *sw, padding);
                    let mut out = vec![0.0f32; oh * ow * cur_c];
                    let mut argmax = vec![-1isize; oh * ow * cur_c];
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let out_pix = (oy * ow + ox) * cur_c;
                            for c in 0..cur_c {
                                let mut max_v = f32::NEG_INFINITY;
                                let mut best_i = -1isize;
                                for py in 0..*ph {
                                    let iy =
                                        oy as isize * *sh as isize + py as isize - pad_t as isize;
                                    if iy < 0 || iy >= cur_h as isize {
                                        continue;
                                    }
                                    for px in 0..*pw {
                                        let ix = ox as isize * *sw as isize + px as isize
                                            - pad_l as isize;
                                        if ix < 0 || ix >= cur_w as isize {
                                            continue;
                                        }
                                        let idx = (iy as usize * cur_w + ix as usize) * cur_c + c;
                                        let v = cur[idx];
                                        if best_i < 0 || v > max_v {
                                            max_v = v;
                                            best_i = idx as isize;
                                        }
                                    }
                                }
                                out[out_pix + c] = if best_i >= 0 { max_v } else { 0.0 };
                                argmax[out_pix + c] = best_i;
                            }
                        }
                    }
                    caches.push(LayerCache::MaxPool2d {
                        in_len: cur.len(),
                        argmax,
                    });
                    cur = out;
                    cur_h = oh;
                    cur_w = ow;
                }

                RcnnLayerSpec::AvgPool2d {
                    ph,
                    pw,
                    sh,
                    sw,
                    padding,
                    ..
                } => {
                    let (oh, pad_t) = Self::conv_out_dim(cur_h, *ph, *sh, padding);
                    let (ow, pad_l) = Self::conv_out_dim(cur_w, *pw, *sw, padding);
                    let mut out = vec![0.0f32; oh * ow * cur_c];
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let out_pix = (oy * ow + ox) * cur_c;
                            for c in 0..cur_c {
                                let mut sum = 0.0f32;
                                let mut count = 0usize;
                                for py in 0..*ph {
                                    let iy =
                                        oy as isize * *sh as isize + py as isize - pad_t as isize;
                                    if iy < 0 || iy >= cur_h as isize {
                                        continue;
                                    }
                                    for px in 0..*pw {
                                        let ix = ox as isize * *sw as isize + px as isize
                                            - pad_l as isize;
                                        if ix < 0 || ix >= cur_w as isize {
                                            continue;
                                        }
                                        sum += cur[(iy as usize * cur_w + ix as usize) * cur_c + c];
                                        count += 1;
                                    }
                                }
                                out[out_pix + c] = if count > 0 { sum / count as f32 } else { 0.0 };
                            }
                        }
                    }
                    caches.push(LayerCache::AvgPool2d {
                        in_h: cur_h,
                        in_w: cur_w,
                        in_c: cur_c,
                        out_h: oh,
                        out_w: ow,
                    });
                    cur = out;
                    cur_h = oh;
                    cur_w = ow;
                }

                RcnnLayerSpec::GlobalAvgPool2d { .. } => {
                    let mut out = vec![0.0f32; cur_c];
                    let n = (cur_h * cur_w).max(1) as f32;
                    for y in 0..cur_h {
                        for x in 0..cur_w {
                            let off = (y * cur_w + x) * cur_c;
                            for c in 0..cur_c {
                                out[c] += cur[off + c];
                            }
                        }
                    }
                    for v in &mut out {
                        *v /= n;
                    }
                    caches.push(LayerCache::GlobalAvgPool2d {
                        in_h: cur_h,
                        in_w: cur_w,
                        in_c: cur_c,
                    });
                    cur = out;
                    cur_h = 1;
                    cur_w = 1;
                }

                RcnnLayerSpec::GlobalMaxPool2d { .. } => {
                    let mut out = vec![f32::NEG_INFINITY; cur_c];
                    let mut argmax = vec![-1isize; cur_c];
                    for y in 0..cur_h {
                        for x in 0..cur_w {
                            let off = (y * cur_w + x) * cur_c;
                            for c in 0..cur_c {
                                let v = cur[off + c];
                                if argmax[c] < 0 || v > out[c] {
                                    out[c] = v;
                                    argmax[c] = (off + c) as isize;
                                }
                            }
                        }
                    }
                    for v in &mut out {
                        if !v.is_finite() {
                            *v = 0.0;
                        }
                    }
                    caches.push(LayerCache::GlobalMaxPool2d {
                        in_len: cur.len(),
                        argmax,
                    });
                    cur = out;
                    cur_h = 1;
                    cur_w = 1;
                }

                RcnnLayerSpec::Flatten { .. } => {
                    caches.push(LayerCache::Passthrough);
                    cur_c = cur.len();
                    cur_h = 1;
                    cur_w = 1;
                }

                RcnnLayerSpec::BatchNorm {
                    channels,
                    scale_offset,
                    shift_offset,
                    ..
                } => {
                    caches.push(LayerCache::Passthrough);
                    let scale = &self.weights[*scale_offset..*scale_offset + *channels];
                    let shift = &self.weights[*shift_offset..*shift_offset + *channels];
                    for (idx, v) in cur.iter_mut().enumerate() {
                        let c = idx % *channels;
                        *v = *v * scale[c] + shift[c];
                    }
                }

                RcnnLayerSpec::Activation {
                    activation, alpha, ..
                } => {
                    caches.push(LayerCache::Activation {
                        pre_act: cur.clone(),
                    });
                    if activation != "softmax" {
                        for v in &mut cur {
                            *v = Self::apply_scalar_act(*v, activation, *alpha);
                        }
                    }
                }

                RcnnLayerSpec::Dense {
                    in_units,
                    out_units,
                    activation,
                    w_offset,
                    w_len,
                    b_offset,
                    b_len,
                    ..
                } => {
                    let w = &self.weights[*w_offset..*w_offset + *w_len];
                    let b = &self.weights[*b_offset..*b_offset + *b_len];
                    let mut pre = vec![0.0f32; *out_units];
                    for o in 0..*out_units {
                        let row = &w[o * *in_units..(o + 1) * *in_units];
                        let mut s = b[o];
                        for i in 0..(*in_units).min(cur.len()) {
                            s += cur[i] * row[i];
                        }
                        pre[o] = s;
                    }
                    let pre_copy = pre.clone();
                    if !is_final_dense {
                        for v in &mut pre {
                            *v = Self::apply_scalar_act(*v, activation, 0.01);
                        }
                    }
                    caches.push(LayerCache::Dense {
                        input: cur,
                        pre_act: pre_copy,
                    });
                    cur = pre;
                    cur_h = 1;
                    cur_w = 1;
                    cur_c = *out_units;
                }

                _ => {
                    caches.push(LayerCache::Passthrough);
                }
            }
        }

        // Loss: Softmax Cross-Entropy berbobot (Hard-Example Weighting)
        let mut probs = cur;
        Self::softmax_inplace(&mut probs);
        let mut d_cur = probs;
        if item.label < d_cur.len() {
            d_cur[item.label] -= 1.0;
        }
        for v in &mut d_cur {
            *v *= item.sample_weight;
        }

        // Backward pass berurutan terbalik
        let mut train_pos = trainable_indices.len();
        for rel_idx in (0..=(last_dense_idx - train_start)).rev() {
            let l_idx = train_start + rel_idx;
            let need_d_input = rel_idx > 0;
            let is_final_dense = l_idx == last_dense_idx;

            match (&self.header.layers[l_idx], &caches[rel_idx]) {
                (
                    RcnnLayerSpec::Dense {
                        in_units,
                        out_units,
                        activation,
                        w_offset,
                        w_len,
                        ..
                    },
                    LayerCache::Dense { input, pre_act },
                ) => {
                    train_pos -= 1;
                    let mut d_pre = d_cur;
                    if !is_final_dense {
                        for o in 0..*out_units {
                            d_pre[o] *= Self::act_derivative(pre_act[o], activation, 0.01);
                        }
                    }

                    let gw = &mut grad_w[train_pos];
                    let gb = &mut grad_b[train_pos];
                    for o in 0..*out_units {
                        let dp = d_pre[o];
                        gb[o] += dp;
                        let row_g = &mut gw[o * *in_units..(o + 1) * *in_units];
                        for i in 0..(*in_units).min(input.len()) {
                            row_g[i] += dp * input[i];
                        }
                    }

                    if need_d_input {
                        let w = &self.weights[*w_offset..*w_offset + *w_len];
                        let mut d_inp = vec![0.0f32; *in_units];
                        for o in 0..*out_units {
                            let row = &w[o * *in_units..(o + 1) * *in_units];
                            let dp = d_pre[o];
                            for i in 0..*in_units {
                                d_inp[i] += dp * row[i];
                            }
                        }
                        d_cur = d_inp;
                    } else {
                        d_cur = Vec::new();
                    }
                }

                (
                    RcnnLayerSpec::Conv2d {
                        in_c,
                        out_c,
                        kh,
                        kw,
                        sh,
                        sw,
                        padding,
                        activation,
                        w_offset,
                        w_len,
                        ..
                    },
                    LayerCache::Conv2d {
                        input,
                        in_h,
                        in_w,
                        pre_act,
                    },
                ) => {
                    train_pos -= 1;
                    let (oh, pad_t) = Self::conv_out_dim(*in_h, *kh, *sh, padding);
                    let (ow, pad_l) = Self::conv_out_dim(*in_w, *kw, *sw, padding);

                    let mut d_pre = d_cur;
                    for (idx, dp) in d_pre.iter_mut().enumerate() {
                        *dp *= Self::act_derivative(pre_act[idx], activation, 0.01);
                    }

                    let gw = &mut grad_w[train_pos];
                    let gb = &mut grad_b[train_pos];
                    let k_stride_oc = *kh * *kw * *in_c;

                    for oy in 0..oh {
                        for ox in 0..ow {
                            let out_pix = (oy * ow + ox) * *out_c;
                            for oc in 0..*out_c {
                                let g = d_pre[out_pix + oc];
                                if g.abs() < 1e-12 {
                                    continue;
                                }
                                gb[oc] += g;
                                let k_oc = oc * k_stride_oc;
                                for ky in 0..*kh {
                                    let iy =
                                        oy as isize * *sh as isize + ky as isize - pad_t as isize;
                                    if iy < 0 || iy >= *in_h as isize {
                                        continue;
                                    }
                                    for kx in 0..*kw {
                                        let ix = ox as isize * *sw as isize + kx as isize
                                            - pad_l as isize;
                                        if ix < 0 || ix >= *in_w as isize {
                                            continue;
                                        }
                                        let in_off = (iy as usize * *in_w + ix as usize) * *in_c;
                                        let k_off = k_oc + (ky * *kw + kx) * *in_c;
                                        let in_slice = &input[in_off..in_off + *in_c];
                                        let gw_slice = &mut gw[k_off..k_off + *in_c];
                                        for ic in 0..*in_c {
                                            gw_slice[ic] += g * in_slice[ic];
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if need_d_input {
                        let kernel = &self.weights[*w_offset..*w_offset + *w_len];
                        let mut d_inp = vec![0.0f32; *in_h * *in_w * *in_c];
                        for oy in 0..oh {
                            for ox in 0..ow {
                                let out_pix = (oy * ow + ox) * *out_c;
                                for oc in 0..*out_c {
                                    let g = d_pre[out_pix + oc];
                                    if g.abs() < 1e-12 {
                                        continue;
                                    }
                                    let k_oc = oc * k_stride_oc;
                                    for ky in 0..*kh {
                                        let iy = oy as isize * *sh as isize + ky as isize
                                            - pad_t as isize;
                                        if iy < 0 || iy >= *in_h as isize {
                                            continue;
                                        }
                                        for kx in 0..*kw {
                                            let ix = ox as isize * *sw as isize + kx as isize
                                                - pad_l as isize;
                                            if ix < 0 || ix >= *in_w as isize {
                                                continue;
                                            }
                                            let in_off =
                                                (iy as usize * *in_w + ix as usize) * *in_c;
                                            let k_off = k_oc + (ky * *kw + kx) * *in_c;
                                            let k_slice = &kernel[k_off..k_off + *in_c];
                                            let d_slice = &mut d_inp[in_off..in_off + *in_c];
                                            for ic in 0..*in_c {
                                                d_slice[ic] += g * k_slice[ic];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        d_cur = d_inp;
                    } else {
                        d_cur = Vec::new();
                    }
                }

                (RcnnLayerSpec::MaxPool2d { .. }, LayerCache::MaxPool2d { in_len, argmax }) => {
                    if need_d_input {
                        let mut d_inp = vec![0.0f32; *in_len];
                        for (k, &a_idx) in argmax.iter().enumerate() {
                            if a_idx >= 0 {
                                d_inp[a_idx as usize] += d_cur[k];
                            }
                        }
                        d_cur = d_inp;
                    }
                }

                (
                    RcnnLayerSpec::AvgPool2d {
                        ph,
                        pw,
                        sh,
                        sw,
                        padding,
                        ..
                    },
                    LayerCache::AvgPool2d {
                        in_h,
                        in_w,
                        in_c,
                        out_h,
                        out_w,
                    },
                ) => {
                    if need_d_input {
                        let (_, pad_t) = Self::conv_out_dim(*in_h, *ph, *sh, padding);
                        let (_, pad_l) = Self::conv_out_dim(*in_w, *pw, *sw, padding);
                        let mut d_inp = vec![0.0f32; *in_h * *in_w * *in_c];
                        for oy in 0..*out_h {
                            for ox in 0..*out_w {
                                let out_pix = (oy * *out_w + ox) * *in_c;
                                for c in 0..*in_c {
                                    let mut count = 0usize;
                                    for py in 0..*ph {
                                        let iy = oy as isize * *sh as isize + py as isize
                                            - pad_t as isize;
                                        if iy < 0 || iy >= *in_h as isize {
                                            continue;
                                        }
                                        for px in 0..*pw {
                                            let ix = ox as isize * *sw as isize + px as isize
                                                - pad_l as isize;
                                            if ix >= 0 && ix < *in_w as isize {
                                                count += 1;
                                            }
                                        }
                                    }
                                    if count == 0 {
                                        continue;
                                    }
                                    let share = d_cur[out_pix + c] / count as f32;
                                    for py in 0..*ph {
                                        let iy = oy as isize * *sh as isize + py as isize
                                            - pad_t as isize;
                                        if iy < 0 || iy >= *in_h as isize {
                                            continue;
                                        }
                                        for px in 0..*pw {
                                            let ix = ox as isize * *sw as isize + px as isize
                                                - pad_l as isize;
                                            if ix < 0 || ix >= *in_w as isize {
                                                continue;
                                            }
                                            d_inp[(iy as usize * *in_w + ix as usize) * *in_c + c] +=
                                                share;
                                        }
                                    }
                                }
                            }
                        }
                        d_cur = d_inp;
                    }
                }

                (
                    RcnnLayerSpec::GlobalAvgPool2d { .. },
                    LayerCache::GlobalAvgPool2d { in_h, in_w, in_c },
                ) => {
                    if need_d_input {
                        let hw = (*in_h * *in_w).max(1) as f32;
                        let mut d_inp = vec![0.0f32; *in_h * *in_w * *in_c];
                        for y in 0..*in_h {
                            for x in 0..*in_w {
                                let off = (y * *in_w + x) * *in_c;
                                for c in 0..*in_c {
                                    d_inp[off + c] = d_cur[c] / hw;
                                }
                            }
                        }
                        d_cur = d_inp;
                    }
                }

                (
                    RcnnLayerSpec::GlobalMaxPool2d { .. },
                    LayerCache::GlobalMaxPool2d { in_len, argmax },
                ) => {
                    if need_d_input {
                        let mut d_inp = vec![0.0f32; *in_len];
                        for (c, &a_idx) in argmax.iter().enumerate() {
                            if a_idx >= 0 {
                                d_inp[a_idx as usize] += d_cur[c];
                            }
                        }
                        d_cur = d_inp;
                    }
                }

                (
                    RcnnLayerSpec::ZeroPadding2d {
                        pad_top, pad_left, ..
                    },
                    LayerCache::ZeroPadding2d { in_h, in_w, in_c },
                ) => {
                    if need_d_input {
                        let nw = *in_w + *pad_left + *pad_left;
                        let mut d_inp = vec![0.0f32; *in_h * *in_w * *in_c];
                        for y in 0..*in_h {
                            for x in 0..*in_w {
                                let src_off = ((y + *pad_top) * nw + (x + *pad_left)) * *in_c;
                                let dst_off = (y * *in_w + x) * *in_c;
                                if src_off + *in_c <= d_cur.len() {
                                    d_inp[dst_off..dst_off + *in_c]
                                        .copy_from_slice(&d_cur[src_off..src_off + *in_c]);
                                }
                            }
                        }
                        d_cur = d_inp;
                    }
                }

                (
                    RcnnLayerSpec::BatchNorm {
                        channels,
                        scale_offset,
                        ..
                    },
                    _,
                ) => {
                    let scale = &self.weights[*scale_offset..*scale_offset + *channels];
                    for (idx, dv) in d_cur.iter_mut().enumerate() {
                        *dv *= scale[idx % *channels];
                    }
                }

                (
                    RcnnLayerSpec::Activation {
                        activation, alpha, ..
                    },
                    LayerCache::Activation { pre_act },
                ) => {
                    if activation != "softmax" {
                        for (idx, dv) in d_cur.iter_mut().enumerate() {
                            *dv *= Self::act_derivative(pre_act[idx], activation, *alpha);
                        }
                    }
                }

                _ => {}
            }
        }
    }

    /// Metode Training Baru:
    /// 1. Experience Replay Buffer seimbang
    /// 2. Hard-Example Weighting (2.5x untuk tebakan salah)
    /// 3. Persistent Adam Optimizer (momentum tetap terjaga antar-tahap)
    /// 4. Opsi Fine-Tune Layer Conv2D Terakhir (diparalelkan lintas CPU cores)
    fn fine_tune_advanced(
        &mut self,
        samples_x: &[Vec<f32>],
        cached_conv_tails: &[Option<(Vec<f32>, usize, usize, usize)>],
        cached_feats: &[Option<Vec<f32>>],
        labels_y: &[usize],
        was_misclassified: &[bool],
        replay: &mut ReplayBuffer,
        adam: &mut PersistentAdamState,
        fine_tune_last_conv: bool,
    ) -> Result<(), String> {
        if samples_x.is_empty() || samples_x.len() != labels_y.len() {
            return Err("Data latih tidak valid.".to_string());
        }

        let Some(head_start) = self.first_dense_index() else {
            return Err("Model tidak memiliki layer Dense untuk dilatih.".to_string());
        };
        let Some(last_dense_idx) = self
            .header
            .layers
            .iter()
            .rposition(|l| matches!(l, RcnnLayerSpec::Dense { .. }))
        else {
            return Err("Layer Dense output tidak ditemukan.".to_string());
        };

        let last_conv_idx = self.last_conv2d_index();
        let use_conv_tune = fine_tune_last_conv
            && last_conv_idx.map(|c| c < head_start).unwrap_or(false);
        let train_start = if use_conv_tune {
            last_conv_idx.unwrap()
        } else {
            head_start
        };

        let expected_head_in = match &self.header.layers[head_start] {
            RcnnLayerSpec::Dense { in_units, .. } => *in_units,
            _ => 0,
        };

        adam.ensure_len(self.weights.len());

        // Kumpulkan daftar layer yang bobotnya akan diupdate (Conv2D terakhir + seluruh Dense)
        let trainable_indices: Vec<usize> = (train_start..=last_dense_idx)
            .filter(|&idx| {
                matches!(
                    self.header.layers[idx],
                    RcnnLayerSpec::Conv2d { .. } | RcnnLayerSpec::Dense { .. }
                )
            })
            .collect();

        // 1. Bangun dataset gabungan: Batch Saat Ini + Experience Replay Seimbang
        let replay_quota_per_class = if use_conv_tune { 20 } else { 40 };
        let replay_refs = replay.sample_balanced(replay_quota_per_class);

        let mut train_items: Vec<TrainItem<'_>> =
            Vec::with_capacity(samples_x.len() + replay_refs.len());

        // Jika batch terlalu besar saat Conv2D aktif, pastikan seluruh sampel salah tetap masuk + sampel benar seimbang
        for idx in 0..samples_x.len() {
            let is_hard = was_misclassified.get(idx).copied().unwrap_or(false);
            let sw = if is_hard { 2.5 } else { 1.0 };

            if use_conv_tune {
                let (inp, ih, iw, ic) = match cached_conv_tails.get(idx) {
                    Some(Some((v, h, w, c))) => (v.clone(), *h, *w, *c),
                    _ => self.extract_spatial_until(&samples_x[idx], train_start),
                };
                train_items.push(TrainItem {
                    input_vec: inp,
                    in_h: ih,
                    in_w: iw,
                    in_c: ic,
                    label: labels_y[idx],
                    sample_weight: sw,
                    _marker: std::marker::PhantomData,
                });
            } else {
                let feat = match cached_feats.get(idx) {
                    Some(Some(cf)) if cf.len() == expected_head_in => cf.clone(),
                    _ => self.extract_spatial_until(&samples_x[idx], head_start).0,
                };
                let len = feat.len();
                train_items.push(TrainItem {
                    input_vec: feat,
                    in_h: 1,
                    in_w: 1,
                    in_c: len,
                    label: labels_y[idx],
                    sample_weight: sw,
                    _marker: std::marker::PhantomData,
                });
            }
        }

        for rep in &replay_refs {
            let sw = if rep.was_misclassified { 1.5 } else { 0.85 };
            if use_conv_tune {
                let (inp, ih, iw, ic) = match &rep.conv_tail_input {
                    Some((v, h, w, c)) => (v.clone(), *h, *w, *c),
                    None => self.extract_spatial_until(&rep.tensor_bgr_f32, train_start),
                };
                train_items.push(TrainItem {
                    input_vec: inp,
                    in_h: ih,
                    in_w: iw,
                    in_c: ic,
                    label: rep.label,
                    sample_weight: sw,
                    _marker: std::marker::PhantomData,
                });
            } else {
                let feat = match &rep.head_features {
                    Some(hf) if hf.len() == expected_head_in => hf.clone(),
                    _ => self.extract_spatial_until(&rep.tensor_bgr_f32, head_start).0,
                };
                let len = feat.len();
                train_items.push(TrainItem {
                    input_vec: feat,
                    in_h: 1,
                    in_w: 1,
                    in_c: len,
                    label: rep.label,
                    sample_weight: sw,
                    _marker: std::marker::PhantomData,
                });
            }
        }

        // 2. Siapkan ukuran buffer gradien per trainable layer
        let mut w_sizes = Vec::with_capacity(trainable_indices.len());
        let mut b_sizes = Vec::with_capacity(trainable_indices.len());
        for &l_idx in &trainable_indices {
            match &self.header.layers[l_idx] {
                RcnnLayerSpec::Conv2d { w_len, b_len, .. }
                | RcnnLayerSpec::Dense { w_len, b_len, .. } => {
                    w_sizes.push(*w_len);
                    b_sizes.push(*b_len);
                }
                _ => {
                    w_sizes.push(0);
                    b_sizes.push(0);
                }
            }
        }

        let n = train_items.len();
        let batch_size = if use_conv_tune { n.min(16) } else { n.min(16) };
        let epochs = if use_conv_tune { 5usize } else { 10usize };
        let lr_dense = 0.00025f32;
        let lr_conv = 0.00006f32;
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let l2_decay = 1e-4f32;

        let num_threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .clamp(1, 12);

        let mut order: Vec<usize> = (0..n).collect();
        let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15 ^ (adam.step as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);

        for _epoch in 0..epochs {
            for i in (1..n).rev() {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                let j = (rng_state as usize) % (i + 1);
                order.swap(i, j);
            }

            for batch_start in (0..n).step_by(batch_size) {
                let batch_end = (batch_start + batch_size).min(n);
                let batch_slice = &order[batch_start..batch_end];
                let total_w_sum: f32 = batch_slice
                    .iter()
                    .map(|&idx| train_items[idx].sample_weight)
                    .sum::<f32>()
                    .max(1e-6);

                let mut accum_gw: Vec<Vec<f32>> = w_sizes.iter().map(|&s| vec![0.0; s]).collect();
                let mut accum_gb: Vec<Vec<f32>> = b_sizes.iter().map(|&s| vec![0.0; s]).collect();

                let workers = num_threads.min(batch_slice.len()).max(1);
                if workers <= 1 {
                    for &s_idx in batch_slice {
                        self.accumulate_sample_gradients(
                            train_start,
                            last_dense_idx,
                            &trainable_indices,
                            &train_items[s_idx],
                            &mut accum_gw,
                            &mut accum_gb,
                        );
                    }
                } else {
                    let chunk_size = (batch_slice.len() + workers - 1) / workers;
                    let model_ref = &*self;
                    let items_ref = &train_items;
                    let tr_idx_ref = &trainable_indices;
                    let w_sz_ref = &w_sizes;
                    let b_sz_ref = &b_sizes;

                    let partials = std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(workers);
                        for chunk in batch_slice.chunks(chunk_size) {
                            handles.push(s.spawn(move || {
                                let mut lgw: Vec<Vec<f32>> =
                                    w_sz_ref.iter().map(|&sz| vec![0.0; sz]).collect();
                                let mut lgb: Vec<Vec<f32>> =
                                    b_sz_ref.iter().map(|&sz| vec![0.0; sz]).collect();
                                for &s_idx in chunk {
                                    model_ref.accumulate_sample_gradients(
                                        train_start,
                                        last_dense_idx,
                                        tr_idx_ref,
                                        &items_ref[s_idx],
                                        &mut lgw,
                                        &mut lgb,
                                    );
                                }
                                (lgw, lgb)
                            }));
                        }
                        handles
                            .into_iter()
                            .map(|h| h.join().expect("Worker gradient thread panic"))
                            .collect::<Vec<_>>()
                    });

                    for (lgw, lgb) in partials {
                        for pos in 0..trainable_indices.len() {
                            for (dst, &src) in accum_gw[pos].iter_mut().zip(lgw[pos].iter()) {
                                *dst += src;
                            }
                            for (dst, &src) in accum_gb[pos].iter_mut().zip(lgb[pos].iter()) {
                                *dst += src;
                            }
                        }
                    }
                }

                // Update bobot memakai Persistent Adam + Gradient Clipping
                adam.step += 1;
                let b1_corr = 1.0 - beta1.powi(adam.step);
                let b2_corr = 1.0 - beta2.powi(adam.step);

                for (pos, &l_idx) in trainable_indices.iter().enumerate() {
                    let (w_offset, w_len, b_offset, b_len, lr) = match &self.header.layers[l_idx] {
                        RcnnLayerSpec::Conv2d {
                            w_offset,
                            w_len,
                            b_offset,
                            b_len,
                            ..
                        } => (*w_offset, *w_len, *b_offset, *b_len, lr_conv),
                        RcnnLayerSpec::Dense {
                            w_offset,
                            w_len,
                            b_offset,
                            b_len,
                            ..
                        } => (*w_offset, *w_len, *b_offset, *b_len, lr_dense),
                        _ => continue,
                    };

                    for k in 0..w_len {
                        let wi = w_offset + k;
                        let g = ((accum_gw[pos][k] / total_w_sum) + l2_decay * self.weights[wi])
                            .clamp(-5.0, 5.0);
                        adam.m[wi] = beta1 * adam.m[wi] + (1.0 - beta1) * g;
                        adam.v[wi] = beta2 * adam.v[wi] + (1.0 - beta2) * g * g;
                        let mh = adam.m[wi] / b1_corr;
                        let vh = adam.v[wi] / b2_corr;
                        self.weights[wi] -= lr * mh / (vh.sqrt() + eps);
                    }
                    for k in 0..b_len {
                        let bi = b_offset + k;
                        let g = (accum_gb[pos][k] / total_w_sum).clamp(-5.0, 5.0);
                        adam.m[bi] = beta1 * adam.m[bi] + (1.0 - beta1) * g;
                        adam.v[bi] = beta2 * adam.v[bi] + (1.0 - beta2) * g * g;
                        let mh = adam.m[bi] / b1_corr;
                        let vh = adam.v[bi] / b2_corr;
                        self.weights[bi] -= lr * mh / (vh.sqrt() + eps);
                    }
                }
            }
        }

        // 3. Masukkan sampel tahap ini ke Experience Replay Buffer (maks 40 per kelas)
        for idx in 0..samples_x.len() {
            let conv_tail = cached_conv_tails.get(idx).cloned().flatten().or_else(|| {
                last_conv_idx.map(|c| self.extract_spatial_until(&samples_x[idx], c))
            });
            let head_feat = if !use_conv_tune {
                cached_feats.get(idx).cloned().flatten().or_else(|| {
                    Some(self.extract_spatial_until(&samples_x[idx], head_start).0)
                })
            } else {
                None
            };
            replay.push(ReplaySample {
                tensor_bgr_f32: samples_x[idx].clone(),
                conv_tail_input: conv_tail,
                head_features: head_feat,
                label: labels_y[idx],
                was_misclassified: was_misclassified.get(idx).copied().unwrap_or(false),
            });
        }

        Ok(())
    }
}

// ============================================================================
// 3. TIPE VISUALISASI, PREPROCESSING, PENGATURAN BULK & LAPORAN
// ============================================================================
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CnnStepKind {
    Conv,
    Pool,
}

#[derive(Clone, Debug)]
struct CnnStepData {
    kind: CnnStepKind,
    layer_name: String,
    subtitle: String,
    input_hw: [usize; 2],
    output_hw: [usize; 2],
    channels: usize,
    kernel_or_pool_size: [usize; 2],
    kernel_weights: Vec<f32>,
    bias_val: f32,
    top_indices: Vec<usize>,
    #[allow(dead_code)]
    mean_activations: Vec<f32>,
    montage_maps_u8: Vec<u8>,
    map_w: usize,
    map_h: usize,
    num_maps: usize,
    primary_source_u8: Vec<u8>,
    source_w: usize,
    source_h: usize,
    primary_map_u8: Vec<u8>,
    primary_w: usize,
    primary_h: usize,
}

#[derive(Clone, Debug)]
struct FlattenData {
    layer_name: String,
    total_dims: usize,
    activations: Vec<f32>,
    raw_values: Vec<f32>,
}

#[derive(Clone, Debug)]
struct DenseLayerData {
    layer_name: String,
    total_units: usize,
    is_output: bool,
    activations: Vec<f32>,
    raw_values: Vec<f32>,
    unit_indices: Vec<usize>,
    weights_matrix: Vec<Vec<f32>>,
}

#[derive(Clone, Debug)]
struct InferenceResult {
    predictions: [f32; NUM_CLASSES],
    cnn_steps: Vec<CnnStepData>,
    flatten: FlattenData,
    dense_layers: Vec<DenseLayerData>,
    head_features: Vec<f32>,
    conv_tail_input: Option<(Vec<f32>, usize, usize, usize)>,
}

#[derive(Clone)]
struct ProcessedImage {
    orig_w: u32,
    orig_h: u32,
    file_name: String,
    rgb_150: Vec<u8>,
    tensor_bgr_f32: Vec<f32>,
}

struct StepTextures {
    montage_tex: egui::TextureHandle,
    primary_source_tex: egui::TextureHandle,
    primary_map_tex: egui::TextureHandle,
}

struct InferenceTextures {
    steps: Vec<StepTextures>,
}

#[derive(Clone, Debug)]
struct AnimState {
    progress: f32,
    is_playing: bool,
    speed: f32,
    idle_time: f32,
    auto_follow: bool,
    selected_step: Option<usize>,
}

impl Default for AnimState {
    fn default() -> Self {
        Self {
            progress: 0.0,
            is_playing: false,
            speed: 1.0,
            idle_time: 0.0,
            auto_follow: true,
            selected_step: None,
        }
    }
}

#[derive(Clone)]
struct BulkItem {
    path: PathBuf,
    class_idx: usize,
    folder_name: String,
    file_name: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BulkPhase {
    LoadNext,
    WaitingPrediction,
    Animating,
    Validating { timer: f32, target_class: usize },
    UpdatingModel,
}

#[derive(Clone, Debug, Serialize)]
struct StageReport {
    tahap: usize,
    jumlah_uji: usize,
    benar: usize,
    salah: usize,
    akurasi_persen: f32,
    kumulatif_uji: usize,
    kumulatif_benar: usize,
    kumulatif_salah: usize,
    akurasi_kumulatif_persen: f32,
    durasi_detik: f32,
}

#[derive(Clone, Debug, Serialize)]
struct ClassSummaryReport {
    kelas: String,
    jumlah_uji: usize,
    benar: usize,
    salah: usize,
    akurasi_persen: f32,
}

#[derive(Clone, Debug, Serialize)]
struct BulkReport {
    status: String,
    folder_sumber: String,
    iterasi_kustom_per_kelas: usize,
    total_antrean_foto: usize,
    total_uji: usize,
    total_benar: usize,
    total_salah: usize,
    akurasi_keseluruhan_persen: f32,
    total_kali_dilatih: usize,
    waktu_dihabiskan_detik: f32,
    waktu_dihabiskan_format: String,
    ringkasan_per_kelas: Vec<ClassSummaryReport>,
    tahapan_tes: Vec<StageReport>,
}

struct BulkSettingsModal {
    open: bool,
    selected_folder: Option<PathBuf>,
    resolved_root: Option<PathBuf>,
    scanned_queue: Vec<BulkItem>,
    per_class_counts: [usize; NUM_CLASSES],
    scan_error: Option<String>,
    iter_input_str: String,
    batch_target_per_class: usize,
    speed: f32,
    auto_update_balanced: bool,
    train_leftover_at_end: bool,
    fine_tune_last_conv: bool,
}

impl Default for BulkSettingsModal {
    fn default() -> Self {
        Self {
            open: false,
            selected_folder: None,
            resolved_root: None,
            scanned_queue: Vec::new(),
            per_class_counts: [0; NUM_CLASSES],
            scan_error: None,
            iter_input_str: "3".to_string(),
            batch_target_per_class: 3,
            speed: 6.0,
            auto_update_balanced: true,
            train_leftover_at_end: true,
            fine_tune_last_conv: true,
        }
    }
}

struct BulkTrainState {
    root_folder: String,
    queue: Vec<BulkItem>,
    current_idx: usize,
    phase: BulkPhase,
    paused: bool,
    speed: f32,
    batch_target_per_class: usize,
    auto_update_balanced: bool,
    train_leftover_at_end: bool,
    fine_tune_last_conv: bool,

    checked_count: usize,
    correct_count: usize,
    per_class_checked: [usize; NUM_CLASSES],
    per_class_correct: [usize; NUM_CLASSES],
    updates_done: usize,

    stage_checked: usize,
    stage_correct: usize,
    stage_started_elapsed: f32,
    stage_reports: Vec<StageReport>,

    started_at: Instant,
    paused_accumulated: Duration,
    pause_started_at: Option<Instant>,
    item_started_elapsed: f32,
    ema_secs_per_item: Option<f32>,

    last_pred_idx: Option<usize>,
    last_pred_conf: f32,
    last_true_idx: Option<usize>,
    last_file_label: String,
    highlighted_btn: Option<usize>,
}

impl BulkTrainState {
    fn effective_elapsed_secs(&self) -> f32 {
        let total = Instant::now().duration_since(self.started_at);
        let cur_pause = self
            .pause_started_at
            .map(|p| Instant::now().duration_since(p))
            .unwrap_or(Duration::ZERO);
        total
            .saturating_sub(self.paused_accumulated + cur_pause)
            .as_secs_f32()
    }

    fn toggle_pause(&mut self) {
        self.paused = !self.paused;
        if self.paused {
            self.pause_started_at = Some(Instant::now());
        } else if let Some(p) = self.pause_started_at.take() {
            self.paused_accumulated += Instant::now().duration_since(p);
        }
    }

    fn eta_secs(&self) -> f32 {
        let remaining = self.queue.len().saturating_sub(self.checked_count) as f32;
        if remaining <= 0.0 {
            return 0.0;
        }
        let sec_per_item = self.ema_secs_per_item.unwrap_or_else(|| {
            if self.checked_count > 0 {
                self.effective_elapsed_secs() / self.checked_count as f32
            } else {
                (7.5 / self.speed.max(0.5)) + 0.25
            }
        });
        remaining * sec_per_item
    }
}

fn map_subfolder_to_class(name: &str) -> Option<usize> {
    match name.trim().to_lowercase().as_str() {
        "buildings" | "buldings" => Some(0),
        "forest" => Some(1),
        "glacier" => Some(2),
        "mountain" => Some(3),
        "sea" => Some(4),
        "street" => Some(5),
        _ => None,
    }
}

fn is_image_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_lowercase().as_str(),
        "jpg" | "jpeg" | "png" | "bmp" | "webp"
    )
}

fn has_class_subfolders(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if map_subfolder_to_class(name).is_some() {
                    return true;
                }
            }
        }
    }
    false
}

fn scan_seg_test_folder(chosen: &Path) -> Result<(PathBuf, Vec<BulkItem>, [usize; NUM_CLASSES]), String> {
    let target_root = if has_class_subfolders(chosen) {
        chosen.to_path_buf()
    } else if chosen.join("seg_test").is_dir() && has_class_subfolders(&chosen.join("seg_test")) {
        chosen.join("seg_test")
    } else {
        return Err(
            "Subfolder kelas (buildings, forest, glacier, mountain, sea, street) tidak ditemukan di folder yang dipilih."
                .to_string(),
        );
    };

    let mut buckets: [Vec<BulkItem>; NUM_CLASSES] = Default::default();
    let entries = std::fs::read_dir(&target_root)
        .map_err(|e| format!("Gagal membaca folder '{}': {}", target_root.display(), e))?;

    for entry in entries.flatten() {
        let sub_path = entry.path();
        if !sub_path.is_dir() {
            continue;
        }
        let Some(folder_name) = sub_path
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string())
        else {
            continue;
        };
        let Some(cls_idx) = map_subfolder_to_class(&folder_name) else {
            continue;
        };

        if let Ok(files) = std::fs::read_dir(&sub_path) {
            for f_entry in files.flatten() {
                let fp = f_entry.path();
                if fp.is_file() && is_image_ext(&fp) {
                    let file_name = fp
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| "img".to_string());
                    buckets[cls_idx].push(BulkItem {
                        path: fp,
                        class_idx: cls_idx,
                        folder_name: folder_name.clone(),
                        file_name,
                    });
                }
            }
        }
        buckets[cls_idx].sort_by(|a, b| a.file_name.cmp(&b.file_name));
    }

    let mut counts = [0usize; NUM_CLASSES];
    for c in 0..NUM_CLASSES {
        counts[c] = buckets[c].len();
    }

    let max_len = buckets.iter().map(|b| b.len()).max().unwrap_or(0);
    let mut queue = Vec::new();
    for idx in 0..max_len {
        for cls in 0..NUM_CLASSES {
            if let Some(item) = buckets[cls].get(idx) {
                queue.push(item.clone());
            }
        }
    }

    if queue.is_empty() {
        return Err("Tidak ada file gambar valid di dalam subfolder seg_test.".to_string());
    }

    Ok((target_root, queue, counts))
}

fn format_report_txt(rep: &BulkReport) -> String {
    let mut s = String::new();
    s.push_str("========================================================================\n");
    s.push_str("               LAPORAN HASIL AUTO BULK TRAINING (CNN)                   \n");
    s.push_str("========================================================================\n");
    s.push_str(&format!("Status                 : {}\n", rep.status));
    s.push_str(&format!("Folder Sumber          : {}\n", rep.folder_sumber));
    s.push_str(&format!(
        "Iterasi Kustom / Kelas : {} iterasi ({} foto/siklus seimbang)\n",
        rep.iterasi_kustom_per_kelas,
        rep.iterasi_kustom_per_kelas * NUM_CLASSES
    ));
    s.push_str(&format!(
        "Waktu Dihabiskan       : {} ({:.2} detik)\n",
        rep.waktu_dihabiskan_format, rep.waktu_dihabiskan_detik
    ));
    s.push_str(&format!(
        "Total Foto Diuji       : {} / {}\n",
        rep.total_uji, rep.total_antrean_foto
    ));
    s.push_str(&format!("Total Tebakan Benar    : {}\n", rep.total_benar));
    s.push_str(&format!("Total Tebakan Salah    : {}\n", rep.total_salah));
    s.push_str(&format!(
        "Akurasi Keseluruhan    : {:.2}%\n",
        rep.akurasi_keseluruhan_persen
    ));
    s.push_str(&format!(
        "Total Model Dilatih    : {} kali\n\n",
        rep.total_kali_dilatih
    ));

    s.push_str("--- RINGKASAN PER KELAS ---\n");
    s.push_str(&format!(
        "{:<12} | {:>7} | {:>7} | {:>7} | {:>10}\n",
        "Kelas", "Diuji", "Benar", "Salah", "Akurasi"
    ));
    s.push_str("-------------+---------+---------+---------+-----------\n");
    for c in &rep.ringkasan_per_kelas {
        s.push_str(&format!(
            "{:<12} | {:>7} | {:>7} | {:>7} | {:>9.2}%\n",
            c.kelas, c.jumlah_uji, c.benar, c.salah, c.akurasi_persen
        ));
    }

    s.push_str("\n--- LAPORAN TIAP TAHAP TEST (SETIAP KALI MODEL DILATIH) ---\n");
    if rep.tahapan_tes.is_empty() {
        s.push_str("(Belum ada siklus Update Model yang selesai pada sesi ini.)\n");
    } else {
        s.push_str(&format!(
            "{:<7} | {:>6} | {:>6} | {:>6} | {:>10} | {:>12} | {:>9}\n",
            "Tahap", "Diuji", "Benar", "Salah", "Akurasi", "Kumulatif", "Durasi"
        ));
        s.push_str("--------+--------+--------+--------+------------+--------------+----------\n");
        for st in &rep.tahapan_tes {
            s.push_str(&format!(
                "#{:<6} | {:>6} | {:>6} | {:>6} | {:>9.2}% | {:>11.2}% | {:>8.2}s\n",
                st.tahap,
                st.jumlah_uji,
                st.benar,
                st.salah,
                st.akurasi_persen,
                st.akurasi_kumulatif_persen,
                st.durasi_detik
            ));
        }
    }
    s
}

fn format_report_csv(rep: &BulkReport) -> String {
    let mut s = String::from(
        "tahap,jumlah_uji,benar,salah,akurasi_persen,kumulatif_uji,kumulatif_benar,kumulatif_salah,akurasi_kumulatif_persen,durasi_detik\n",
    );
    for st in &rep.tahapan_tes {
        s.push_str(&format!(
            "{},{},{},{},{:.4},{},{},{},{:.4},{:.3}\n",
            st.tahap,
            st.jumlah_uji,
            st.benar,
            st.salah,
            st.akurasi_persen,
            st.kumulatif_uji,
            st.kumulatif_benar,
            st.kumulatif_salah,
            st.akurasi_kumulatif_persen,
            st.durasi_detik
        ));
    }
    s
}

struct TimelineSlices {
    input_range: (f32, f32),
    step_ranges: Vec<(f32, f32)>,
    flatten_range: (f32, f32),
    dense_ranges: Vec<(f32, f32)>,
    output_range: (f32, f32),
}

impl TimelineSlices {
    fn compute(steps: &[CnnStepData], num_dense: usize) -> Self {
        let input_range = (0.0, 0.08);
        let cnn_span = 0.54;
        let weights: Vec<f32> = steps
            .iter()
            .map(|s| match s.kind {
                CnnStepKind::Conv => 1.5,
                CnnStepKind::Pool => 1.0,
            })
            .collect();
        let total_w: f32 = weights.iter().sum::<f32>().max(1.0);

        let mut step_ranges = Vec::with_capacity(steps.len());
        let mut cur = 0.08;
        for w in weights {
            let dur = cnn_span * (w / total_w);
            step_ranges.push((cur, cur + dur));
            cur += dur;
        }

        let flatten_range = (0.62, 0.70);
        let mut dense_ranges = Vec::with_capacity(num_dense);
        if num_dense > 0 {
            let d_span = 0.20 / num_dense as f32;
            for idx in 0..num_dense {
                let s = 0.70 + idx as f32 * d_span;
                dense_ranges.push((s, s + d_span));
            }
        }
        let output_range = (0.90, 1.00);

        Self {
            input_range,
            step_ranges,
            flatten_range,
            dense_ranges,
            output_range,
        }
    }

    fn local_t(progress: f32, range: (f32, f32)) -> f32 {
        ((progress - range.0) / (range.1 - range.0).max(1e-5)).clamp(0.0, 1.0)
    }

    fn active_cnn_step(&self, progress: f32) -> Option<usize> {
        for (idx, &(s, e)) in self.step_ranges.iter().enumerate() {
            if progress >= s && progress < e {
                return Some(idx);
            }
        }
        None
    }
}

fn compute_channel_means(data: &[f32], h: usize, w: usize, c: usize) -> Vec<f32> {
    let mut means = vec![0.0f32; c];
    let n = (h * w).max(1) as f32;
    for px in data.chunks_exact(c) {
        for ch in 0..c {
            means[ch] += px[ch];
        }
    }
    for m in &mut means {
        *m /= n;
    }
    means
}

fn top_k_indices(vals: &[f32], k: usize) -> Vec<usize> {
    let mut idxs: Vec<usize> = (0..vals.len()).collect();
    idxs.sort_by(|&a, &b| {
        vals[b]
            .partial_cmp(&vals[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idxs.truncate(k);
    idxs
}

fn pick_representative_indices(vec: &[f32], count: usize, include_low: bool) -> Vec<usize> {
    let n = vec.len();
    if n == 0 {
        return Vec::new();
    }
    if n <= count {
        return (0..n).collect();
    }
    let max_abs = vec.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if max_abs < 1e-8 {
        return (0..count)
            .map(|i| ((i as f32 / (count.max(2) - 1) as f32) * (n - 1) as f32).round() as usize)
            .collect();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        vec[b]
            .abs()
            .partial_cmp(&vec[a].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut chosen = if include_low && count >= 6 {
        let top_k = count - 3;
        let mut c: Vec<usize> = order[..top_k].to_vec();
        let low_start = n - (n / 4).max(6).min(n);
        let low_slice = &order[low_start..];
        let step = (low_slice.len() / 3).max(1);
        for &idx in low_slice.iter().step_by(step) {
            if c.len() >= count {
                break;
            }
            if !c.contains(&idx) {
                c.push(idx);
            }
        }
        c.truncate(count);
        c
    } else {
        order[..count].to_vec()
    };
    chosen.sort_unstable();
    chosen
}

fn downsample_channel_u8(
    data: &[f32],
    h: usize,
    w: usize,
    c: usize,
    ch: usize,
    th: usize,
    tw: usize,
) -> Vec<u8> {
    let mut c_min = f32::INFINITY;
    let mut c_max = f32::NEG_INFINITY;
    for y in 0..h {
        for x in 0..w {
            let v = data[(y * w + x) * c + ch];
            if v < c_min {
                c_min = v;
            }
            if v > c_max {
                c_max = v;
            }
        }
    }
    let span = c_max - c_min;
    let mut out = vec![0u8; th * tw];
    if span <= 1e-6 {
        return out;
    }
    for ty in 0..th {
        let sy = if th > 1 {
            ((ty as f32 / (th - 1) as f32) * (h.saturating_sub(1)) as f32).round() as usize
        } else {
            0
        };
        for tx in 0..tw {
            let sx = if tw > 1 {
                ((tx as f32 / (tw - 1) as f32) * (w.saturating_sub(1)) as f32).round() as usize
            } else {
                0
            };
            let v = data[(sy * w + sx) * c + ch];
            out[ty * tw + tx] = (((v - c_min) / span) * 255.0).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn downsample_bgr_luma_u8(data: &[f32], h: usize, w: usize, th: usize, tw: usize) -> Vec<u8> {
    let mut out = vec![0u8; th * tw];
    for ty in 0..th {
        let sy = if th > 1 {
            ((ty as f32 / (th - 1) as f32) * (h.saturating_sub(1)) as f32).round() as usize
        } else {
            0
        };
        for tx in 0..tw {
            let sx = if tw > 1 {
                ((tx as f32 / (tw - 1) as f32) * (w.saturating_sub(1)) as f32).round() as usize
            } else {
                0
            };
            let off = (sy * w + sx) * 3;
            let luma = 0.114 * data[off] + 0.587 * data[off + 1] + 0.299 * data[off + 2];
            out[ty * tw + tx] = (luma * 255.0).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn sample_lut(lut: &[[u8; 3]; 33], val: u8) -> [u8; 3] {
    let scaled = (val as f32 / 255.0) * 32.0;
    let idx = (scaled.floor() as usize).min(31);
    let frac = scaled - idx as f32;
    let c0 = lut[idx];
    let c1 = lut[idx + 1];
    [
        (c0[0] as f32 + (c1[0] as f32 - c0[0] as f32) * frac).round() as u8,
        (c0[1] as f32 + (c1[1] as f32 - c0[1] as f32) * frac).round() as u8,
        (c0[2] as f32 + (c1[2] as f32 - c0[2] as f32) * frac).round() as u8,
    ]
}

fn build_montage_color_image(
    maps_u8: &[u8],
    map_w: usize,
    map_h: usize,
    num_maps: usize,
    use_plasma: bool,
) -> egui::ColorImage {
    let grid_n = 4usize;
    let pad = 2usize;
    let mw = grid_n * map_w + (grid_n - 1) * pad;
    let mh = grid_n * map_h + (grid_n - 1) * pad;
    let mut rgb = vec![18u8; mw * mh * 3];
    for px in rgb.chunks_exact_mut(3) {
        px[0] = 16;
        px[1] = 20;
        px[2] = 28;
    }

    let stride = map_w * map_h;
    for idx in 0..num_maps.min(grid_n * grid_n) {
        let start = idx * stride;
        let end = start + stride;
        if end > maps_u8.len() {
            break;
        }
        let tile = &maps_u8[start..end];
        let r_grid = idx / grid_n;
        let c_grid = idx % grid_n;
        let y0 = r_grid * (map_h + pad);
        let x0 = c_grid * (map_w + pad);

        for y in 0..map_h {
            for x in 0..map_w {
                let val = tile[y * map_w + x];
                let col = if use_plasma {
                    sample_lut(&PLASMA_STOPS, val)
                } else {
                    sample_lut(&VIRIDIS_STOPS, val)
                };
                let dst = ((y0 + y) * mw + (x0 + x)) * 3;
                rgb[dst] = col[0];
                rgb[dst + 1] = col[1];
                rgb[dst + 2] = col[2];
            }
        }
    }

    egui::ColorImage::from_rgb([mw, mh], &rgb)
}

fn build_grayscale_color_image(gray_u8: &[u8], w: usize, h: usize) -> egui::ColorImage {
    let mut rgb = vec![0u8; w * h * 3];
    for (i, &val) in gray_u8.iter().take(w * h).enumerate() {
        let dst = i * 3;
        rgb[dst] = val;
        rgb[dst + 1] = val;
        rgb[dst + 2] = val;
    }
    egui::ColorImage::from_rgb([w, h], &rgb)
}

fn build_colormap_color_image(vals_u8: &[u8], w: usize, h: usize, use_plasma: bool) -> egui::ColorImage {
    let mut rgb = vec![0u8; w * h * 3];
    for (i, &val) in vals_u8.iter().take(w * h).enumerate() {
        let col = if use_plasma {
            sample_lut(&PLASMA_STOPS, val)
        } else {
            sample_lut(&VIRIDIS_STOPS, val)
        };
        let dst = i * 3;
        rgb[dst] = col[0];
        rgb[dst + 1] = col[1];
        rgb[dst + 2] = col[2];
    }
    egui::ColorImage::from_rgb([w, h], &rgb)
}

fn create_inference_textures(ctx: &egui::Context, result: &InferenceResult) -> InferenceTextures {
    let mut steps = Vec::with_capacity(result.cnn_steps.len());
    for (idx, step) in result.cnn_steps.iter().enumerate() {
        let use_plasma = step.kind == CnnStepKind::Pool;
        let montage_img = build_montage_color_image(
            &step.montage_maps_u8,
            step.map_w,
            step.map_h,
            step.num_maps,
            use_plasma,
        );
        let montage_tex = ctx.load_texture(
            format!("step_montage_{}", idx),
            montage_img,
            egui::TextureOptions::NEAREST,
        );

        let src_img = if idx == 0 && step.kind == CnnStepKind::Conv {
            build_grayscale_color_image(&step.primary_source_u8, step.source_w, step.source_h)
        } else {
            build_colormap_color_image(&step.primary_source_u8, step.source_w, step.source_h, false)
        };
        let primary_source_tex = ctx.load_texture(
            format!("step_src_{}", idx),
            src_img,
            egui::TextureOptions::NEAREST,
        );

        let map_img =
            build_colormap_color_image(&step.primary_map_u8, step.primary_w, step.primary_h, use_plasma);
        let primary_map_tex = ctx.load_texture(
            format!("step_map_{}", idx),
            map_img,
            egui::TextureOptions::NEAREST,
        );

        steps.push(StepTextures {
            montage_tex,
            primary_source_tex,
            primary_map_tex,
        });
    }
    InferenceTextures { steps }
}

fn preprocess_image(path: &Path) -> Result<ProcessedImage, String> {
    let dyn_img =
        image::open(path).map_err(|e| format!("File bukan gambar valid atau rusak:\n{}", e))?;
    let rgb = dyn_img.to_rgb8();
    let (orig_w, orig_h) = rgb.dimensions();
    let min_side = orig_w.min(orig_h);
    let left = (orig_w - min_side) / 2;
    let top = (orig_h - min_side) / 2;

    let cropped = image::imageops::crop_imm(&rgb, left, top, min_side, min_side).to_image();
    let scaled = image::imageops::resize(&cropped, 150, 150, FilterType::Lanczos3);

    let rgb_150 = scaled.as_raw().clone();
    let mut tensor_bgr_f32 = Vec::with_capacity(150 * 150 * 3);
    for pixel in scaled.pixels() {
        let [r, g, b] = pixel.0;
        tensor_bgr_f32.push(b as f32 / 255.0);
        tensor_bgr_f32.push(g as f32 / 255.0);
        tensor_bgr_f32.push(r as f32 / 255.0);
    }

    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "gambar".to_string());

    Ok(ProcessedImage {
        orig_w,
        orig_h,
        file_name,
        rgb_150,
        tensor_bgr_f32,
    })
}

// ============================================================================
// 4. HELPER VISUALISASI PAINTER (60 FPS ANIMATED PIPELINE)
// ============================================================================
fn ease_out_cubic(t: f32) -> f32 {
    let inv = 1.0 - t.clamp(0.0, 1.0);
    1.0 - inv * inv * inv
}

fn lerp_pos(a: Pos2, b: Pos2, t: f32) -> Pos2 {
    pos2(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

fn draw_dashed_rect(painter: &Painter, rect: Rect, stroke: Stroke, dash: f32, gap: f32) {
    let corners = [
        (rect.left_top(), rect.right_top()),
        (rect.right_top(), rect.right_bottom()),
        (rect.right_bottom(), rect.left_bottom()),
        (rect.left_bottom(), rect.left_top()),
    ];
    for (p0, p1) in corners {
        let delta = p1 - p0;
        let len = delta.length();
        if len <= 1e-3 {
            continue;
        }
        let dir = delta / len;
        let mut d = 0.0;
        while d < len {
            let end = (d + dash).min(len);
            painter.line_segment([p0 + dir * d, p0 + dir * end], stroke);
            d += dash + gap;
        }
    }
}

fn draw_glow_circle(painter: &Painter, center: Pos2, radius: f32, color: Color32, intensity: f32) {
    let i = intensity.clamp(0.0, 1.0);
    if i > 0.05 {
        painter.circle_filled(
            center,
            radius * (1.8 + 0.6 * i),
            Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), (32.0 * i) as u8),
        );
        painter.circle_filled(
            center,
            radius * (1.25 + 0.25 * i),
            Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), (75.0 * i) as u8),
        );
    }
    painter.circle_filled(center, radius, color);
}

fn draw_animated_pipe(
    painter: &Painter,
    p0: Pos2,
    p1: Pos2,
    is_lit: bool,
    is_active: bool,
    time_s: f32,
    color: Color32,
) {
    let base_col = if is_lit {
        color
    } else {
        Color32::from_rgb(65, 78, 102)
    };
    painter.line_segment([p0, p1], mk_stroke(if is_lit { 2.2 } else { 1.4 }, base_col));

    let dir = (p1 - p0).normalized();
    let perp = vec2(-dir.y, dir.x);
    let tip = p1;
    let base = p1 - dir * 6.0;
    painter.line_segment([tip, base + perp * 3.5], mk_stroke(2.0, base_col));
    painter.line_segment([tip, base - perp * 3.5], mk_stroke(2.0, base_col));

    if is_active {
        let phase = (time_s * 1.8) % 1.0;
        let orb = lerp_pos(p0, p1 - dir * 3.0, phase);
        draw_glow_circle(painter, orb, 3.2, CYAN, 1.0);
    }
}

fn draw_input_preview(
    ui: &mut egui::Ui,
    processed_img: Option<&ProcessedImage>,
    preview_tex: Option<&egui::TextureHandle>,
    inference: Option<&InferenceResult>,
    anim: &AnimState,
    file_hovered: bool,
) -> bool {
    let size = 250.0;
    let (resp, painter) = ui.allocate_painter(vec2(size, size), egui::Sense::click());
    let rect = resp.rect;

    painter.rect_filled(rect, Rounding::same(8.0), Color32::from_rgb(20, 24, 32));
    let border_col = if file_hovered {
        CYAN
    } else if resp.hovered() {
        BLUE_SOFT
    } else {
        BORDER_DIM
    };
    painter.rect_stroke(rect, Rounding::same(8.0), mk_stroke(2.0, border_col));

    if let (Some(_img), Some(tex)) = (processed_img, preview_tex) {
        let inner = rect.shrink(3.0);
        painter.image(
            tex.id(),
            inner,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );

        if let Some(res) = inference {
            let slices = TimelineSlices::compute(&res.cnn_steps, res.dense_layers.len());
            let in_conv1 = !slices.step_ranges.is_empty()
                && anim.progress >= slices.input_range.0
                && anim.progress <= slices.step_ranges[0].1;

            if in_conv1 {
                let scan_t = if anim.progress < slices.step_ranges[0].0 {
                    0.0
                } else {
                    TimelineSlices::local_t(anim.progress, slices.step_ranges[0])
                };
                let rows = 10usize;
                let total_cells = rows * rows;
                let fpos = scan_t * (total_cells - 1) as f32;
                let r = (fpos as usize / rows).min(rows - 1);
                let frac_x = (fpos - (r * rows) as f32) / rows as f32;

                let cell_w = inner.width() / rows as f32;
                let cell_h = inner.height() / rows as f32;
                let kx = inner.min.x + frac_x.clamp(0.0, 0.9) * inner.width();
                let ky = inner.min.y + r as f32 * cell_h;
                let kbox = Rect::from_min_size(pos2(kx, ky), vec2(cell_w * 1.6, cell_h * 1.6));

                painter.line_segment(
                    [
                        pos2(inner.min.x, kbox.center().y),
                        pos2(inner.max.x, kbox.center().y),
                    ],
                    mk_stroke(1.0, Color32::from_rgba_unmultiplied(56, 189, 248, 90)),
                );
                painter.rect_filled(
                    kbox,
                    Rounding::same(2.0),
                    Color32::from_rgba_unmultiplied(56, 189, 248, 55),
                );
                painter.rect_stroke(kbox, Rounding::same(2.0), mk_stroke(2.0, CYAN));

                let badge = Rect::from_min_size(inner.min + vec2(6.0, 6.0), vec2(170.0, 20.0));
                painter.rect_filled(
                    badge,
                    Rounding::same(4.0),
                    Color32::from_rgba_unmultiplied(15, 20, 30, 210),
                );
                painter.text(
                    badge.center(),
                    Align2::CENTER_CENTER,
                    "Kernel 3x3 Memindai BGR",
                    FontId::proportional(10.5),
                    CYAN,
                );
            }
        }
    } else {
        let dashed = rect.shrink(14.0);
        draw_dashed_rect(
            &painter,
            dashed,
            mk_stroke(
                1.8,
                if file_hovered {
                    CYAN
                } else {
                    Color32::from_rgb(100, 115, 140)
                },
            ),
            7.0,
            5.0,
        );
        painter.text(
            rect.center() - vec2(0.0, 16.0),
            Align2::CENTER_CENTER,
            "Seret & Lepas Gambar di Sini",
            FontId::proportional(13.0),
            if file_hovered {
                CYAN
            } else {
                Color32::from_rgb(200, 210, 225)
            },
        );
        painter.text(
            rect.center() + vec2(0.0, 8.0),
            Align2::CENTER_CENTER,
            "atau Klik untuk Pilih File",
            FontId::proportional(11.0),
            Color32::from_rgb(140, 155, 175),
        );
        painter.text(
            rect.center() + vec2(0.0, 28.0),
            Align2::CENTER_CENTER,
            "(JPG, PNG, BMP, WEBP)",
            FontId::proportional(10.0),
            Color32::from_rgb(110, 125, 145),
        );
    }

    resp.clicked()
}

fn draw_probability_chart(
    ui: &mut egui::Ui,
    predictions: Option<&[f32; NUM_CLASSES]>,
    anim_progress: f32,
    output_range: (f32, f32),
) {
    let w = ui.available_width().max(240.0);
    let h = 165.0;
    let (resp, painter) = ui.allocate_painter(vec2(w, h), egui::Sense::hover());
    let rect = resp.rect;

    painter.rect_filled(rect, Rounding::same(8.0), PANEL_BG);
    painter.rect_stroke(rect, Rounding::same(8.0), mk_stroke(1.0, BORDER_DIM));

    painter.text(
        pos2(rect.center().x, rect.min.y + 13.0),
        Align2::CENTER_CENTER,
        "Probabilitas Klasifikasi (6 Kelas)",
        FontId::proportional(11.5),
        Color32::from_rgb(220, 230, 245),
    );

    let probs = predictions.copied().unwrap_or([0.0; NUM_CLASSES]);
    let grow_t = if predictions.is_some() {
        ease_out_cubic(TimelineSlices::local_t(anim_progress, output_range))
    } else {
        0.0
    };

    let max_val = probs.iter().copied().fold(0.0f32, f32::max);
    let best_idx = probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);

    let start_y = rect.min.y + 28.0;
    let row_h = (rect.height() - 36.0) / NUM_CLASSES as f32;
    let label_w = 68.0;
    let pct_w = 48.0;
    let bar_max_w = (rect.width() - label_w - pct_w - 22.0).max(40.0);

    for (i, &name) in DISPLAY_NAMES.iter().enumerate() {
        let cy = start_y + row_h * (i as f32 + 0.5);
        let val = probs[i] * grow_t;
        let is_win = max_val > 0.0 && i == best_idx && grow_t > 0.1;

        painter.text(
            pos2(rect.min.x + 10.0, cy),
            Align2::LEFT_CENTER,
            name,
            FontId::proportional(10.5),
            if is_win {
                EMERALD
            } else {
                Color32::from_rgb(195, 205, 220)
            },
        );

        let track_rect =
            Rect::from_min_size(pos2(rect.min.x + label_w, cy - 6.5), vec2(bar_max_w, 13.0));
        painter.rect_filled(track_rect, Rounding::same(4.0), BG_DARK);

        let fill_w = (bar_max_w * val.clamp(0.0, 1.0)).max(if val > 0.005 { 3.0 } else { 0.0 });
        if fill_w > 0.0 {
            let fill_rect = Rect::from_min_size(track_rect.min, vec2(fill_w, 13.0));
            painter.rect_filled(
                fill_rect,
                Rounding::same(4.0),
                if is_win { EMERALD } else { BLUE_SOFT },
            );
        }

        painter.text(
            pos2(rect.max.x - 8.0, cy),
            Align2::RIGHT_CENTER,
            format!("{:.1}%", val * 100.0),
            FontId::monospace(10.0),
            if is_win {
                EMERALD
            } else {
                Color32::from_rgb(170, 185, 205)
            },
        );
    }
}

fn draw_cnn_pipeline(
    ui: &mut egui::Ui,
    processed_img: Option<&ProcessedImage>,
    preview_tex: Option<&egui::TextureHandle>,
    inference: Option<&InferenceResult>,
    textures: Option<&InferenceTextures>,
    anim: &mut AnimState,
) {
    let avail_w = ui.available_width().max(500.0);
    let h = 186.0;
    let (resp, painter) = ui.allocate_painter(vec2(avail_w, h), egui::Sense::click());
    let rect = resp.rect;

    painter.rect_filled(rect, Rounding::same(10.0), PANEL_BG);
    painter.rect_stroke(rect, Rounding::same(10.0), mk_stroke(1.0, BORDER_DIM));

    painter.text(
        pos2(rect.min.x + 14.0, rect.min.y + 15.0),
        Align2::LEFT_CENTER,
        "ALUR PEMROSESAN CNN: INPUT -> CONVOLUTIONAL -> MAX POOLING -> FLATTEN (Klik layer untuk inspeksi)",
        FontId::proportional(11.5),
        Color32::from_rgb(225, 235, 250),
    );

    let Some(res) = inference else {
        painter.text(
            rect.center() + vec2(0.0, 8.0),
            Align2::CENTER_CENTER,
            "Masukkan / Drop Gambar Pemandangan untuk Melihat Animasi Pipeline CNN Bekerja",
            FontId::proportional(13.0),
            Color32::from_rgb(125, 140, 165),
        );
        return;
    };

    let slices = TimelineSlices::compute(&res.cnn_steps, res.dense_layers.len());
    let num_steps = res.cnn_steps.len();
    let total_cards = 2 + num_steps;
    let gap = 14.0;
    let pad_x = 14.0;
    let usable_w = (rect.width() - pad_x * 2.0 - gap * (total_cards - 1) as f32).max(200.0);
    let card_w = (usable_w / total_cards as f32).clamp(84.0, 148.0);
    let total_row_w = card_w * total_cards as f32 + gap * (total_cards - 1) as f32;
    let start_x = rect.center().x - total_row_w * 0.5;
    let card_top = rect.min.y + 30.0;
    let card_h = rect.height() - 40.0;

    let mut card_centers_right = Vec::new();
    let mut card_centers_left = Vec::new();

    // KARTU INPUT
    let input_rect = Rect::from_min_size(pos2(start_x, card_top), vec2(card_w, card_h));
    let input_active = anim.progress >= slices.input_range.0 && anim.progress < slices.input_range.1;
    let input_done = anim.progress >= slices.input_range.1;
    painter.rect_filled(input_rect, Rounding::same(7.0), CARD_BG);
    painter.rect_stroke(
        input_rect,
        Rounding::same(7.0),
        mk_stroke(
            if input_active { 2.0 } else { 1.0 },
            if input_active || input_done {
                CYAN
            } else {
                BORDER_DIM
            },
        ),
    );
    painter.text(
        pos2(input_rect.center().x, input_rect.min.y + 12.0),
        Align2::CENTER_CENTER,
        "INPUT BGR",
        FontId::proportional(10.0),
        CYAN,
    );
    painter.text(
        pos2(input_rect.center().x, input_rect.min.y + 24.0),
        Align2::CENTER_CENTER,
        "150x150x3",
        FontId::monospace(9.5),
        Color32::from_rgb(180, 195, 215),
    );
    let thumb_sz = (card_w - 18.0).clamp(52.0, 92.0);
    let thumb_rect = Rect::from_center_size(
        pos2(input_rect.center().x, input_rect.min.y + 34.0 + thumb_sz * 0.5),
        vec2(thumb_sz, thumb_sz),
    );
    if let Some(tex) = preview_tex {
        painter.image(
            tex.id(),
            thumb_rect,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
    } else if processed_img.is_none() {
        painter.rect_filled(thumb_rect, Rounding::same(4.0), BG_DARK);
    }
    painter.text(
        pos2(input_rect.center().x, input_rect.max.y - 10.0),
        Align2::CENTER_CENTER,
        "Center Crop",
        FontId::proportional(9.0),
        Color32::from_rgb(145, 160, 180),
    );
    card_centers_left.push(pos2(input_rect.min.x, input_rect.center().y));
    card_centers_right.push(pos2(input_rect.max.x, input_rect.center().y));

    let pointer_clicked_pos = if resp.clicked() {
        resp.interact_pointer_pos()
    } else {
        None
    };

    for (idx, step) in res.cnn_steps.iter().enumerate() {
        let cx = start_x + (idx + 1) as f32 * (card_w + gap);
        let c_rect = Rect::from_min_size(pos2(cx, card_top), vec2(card_w, card_h));
        let range = slices.step_ranges[idx];
        let local_t = TimelineSlices::local_t(anim.progress, range);
        let is_active = anim.progress >= range.0 && anim.progress < range.1;
        let is_done = anim.progress >= range.1;
        let is_selected = !anim.auto_follow && anim.selected_step == Some(idx);

        if let Some(p) = pointer_clicked_pos {
            if c_rect.contains(p) {
                anim.auto_follow = false;
                anim.selected_step = Some(idx);
            }
        }

        let accent = match step.kind {
            CnnStepKind::Conv => CYAN,
            CnnStepKind::Pool => AMBER,
        };

        painter.rect_filled(c_rect, Rounding::same(7.0), CARD_BG);
        let border_stroke = if is_selected {
            mk_stroke(2.2, GOLD)
        } else if is_active {
            mk_stroke(2.0, accent)
        } else if is_done {
            mk_stroke(
                1.2,
                Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 150),
            )
        } else {
            mk_stroke(1.0, BORDER_DIM)
        };
        painter.rect_stroke(c_rect, Rounding::same(7.0), border_stroke);

        let title = match step.kind {
            CnnStepKind::Conv => format!("Conv ({}F)", step.channels),
            CnnStepKind::Pool => format!(
                "Pool {}x{}",
                step.kernel_or_pool_size[0], step.kernel_or_pool_size[1]
            ),
        };
        painter.text(
            pos2(c_rect.center().x, c_rect.min.y + 12.0),
            Align2::CENTER_CENTER,
            title,
            FontId::proportional(10.0),
            accent,
        );
        painter.text(
            pos2(c_rect.center().x, c_rect.min.y + 24.0),
            Align2::CENTER_CENTER,
            format!("{}x{}x{}", step.output_hw[0], step.output_hw[1], step.channels),
            FontId::monospace(9.0),
            Color32::from_rgb(180, 195, 215),
        );

        let m_sz = (card_w - 16.0).clamp(50.0, 92.0);
        let m_rect = Rect::from_center_size(
            pos2(c_rect.center().x, c_rect.min.y + 34.0 + m_sz * 0.5),
            vec2(m_sz, m_sz),
        );
        painter.rect_filled(m_rect, Rounding::same(3.0), BG_DARK);

        if let Some(tex_bundle) = textures {
            if let Some(stex) = tex_bundle.steps.get(idx) {
                let reveal = if is_done {
                    1.0
                } else if is_active {
                    local_t
                } else {
                    0.0
                };
                if reveal > 0.01 {
                    let vis_rect = Rect::from_min_max(
                        m_rect.min,
                        pos2(m_rect.max.x, m_rect.min.y + m_rect.height() * reveal),
                    );
                    let uv_rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, reveal));
                    painter.image(stex.montage_tex.id(), vis_rect, uv_rect, Color32::WHITE);

                    if is_active && reveal < 0.99 {
                        let scan_y = m_rect.min.y + m_rect.height() * reveal;
                        painter.line_segment(
                            [pos2(m_rect.min.x, scan_y), pos2(m_rect.max.x, scan_y)],
                            mk_stroke(2.0, accent),
                        );
                    }
                }
            }
        }

        if !is_active && !is_done {
            painter.text(
                m_rect.center(),
                Align2::CENTER_CENTER,
                "Menunggu...",
                FontId::proportional(9.5),
                Color32::from_rgb(90, 105, 130),
            );
        }

        let footer = if is_active {
            if step.kind == CnnStepKind::Conv {
                "Memindai..."
            } else {
                "Pooling..."
            }
        } else {
            &step.subtitle
        };
        painter.text(
            pos2(c_rect.center().x, c_rect.max.y - 10.0),
            Align2::CENTER_CENTER,
            footer,
            FontId::proportional(8.5),
            if is_active {
                accent
            } else {
                Color32::from_rgb(145, 160, 180)
            },
        );

        card_centers_left.push(pos2(c_rect.min.x, c_rect.center().y));
        card_centers_right.push(pos2(c_rect.max.x, c_rect.center().y));
    }

    // KARTU FLATTEN
    let flat_x = start_x + (num_steps + 1) as f32 * (card_w + gap);
    let flat_rect = Rect::from_min_size(pos2(flat_x, card_top), vec2(card_w, card_h));
    let flat_t = TimelineSlices::local_t(anim.progress, slices.flatten_range);
    let flat_active =
        anim.progress >= slices.flatten_range.0 && anim.progress < slices.flatten_range.1;
    let flat_done = anim.progress >= slices.flatten_range.1;

    painter.rect_filled(flat_rect, Rounding::same(7.0), CARD_BG);
    painter.rect_stroke(
        flat_rect,
        Rounding::same(7.0),
        mk_stroke(
            if flat_active { 2.0 } else { 1.0 },
            if flat_active || flat_done {
                EMERALD
            } else {
                BORDER_DIM
            },
        ),
    );
    painter.text(
        pos2(flat_rect.center().x, flat_rect.min.y + 12.0),
        Align2::CENTER_CENTER,
        "FLATTEN 1D",
        FontId::proportional(10.0),
        EMERALD,
    );
    painter.text(
        pos2(flat_rect.center().x, flat_rect.min.y + 24.0),
        Align2::CENTER_CENTER,
        format!("{} fitur", res.flatten.total_dims),
        FontId::monospace(9.0),
        Color32::from_rgb(180, 195, 215),
    );

    let vec_box = Rect::from_center_size(
        pos2(flat_rect.center().x, flat_rect.min.y + 34.0 + thumb_sz * 0.5),
        vec2((card_w - 24.0).max(40.0), thumb_sz),
    );
    painter.rect_filled(vec_box, Rounding::same(4.0), BG_DARK);

    let n_bars = res.flatten.activations.len().max(1);
    let row_h = vec_box.height() / n_bars as f32;
    for (bi, &val) in res.flatten.activations.iter().enumerate() {
        let appear = if flat_done {
            1.0
        } else if flat_active {
            ((flat_t * n_bars as f32) - bi as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bw = (vec_box.width() - 8.0) * val.clamp(0.05, 1.0) * appear;
        if bw > 0.5 {
            let br = Rect::from_min_size(
                pos2(vec_box.min.x + 4.0, vec_box.min.y + bi as f32 * row_h + 1.0),
                vec2(bw, (row_h - 2.0).max(2.0)),
            );
            painter.rect_filled(br, Rounding::same(1.5), EMERALD);
        }
    }
    painter.text(
        pos2(flat_rect.center().x, flat_rect.max.y - 10.0),
        Align2::CENTER_CENTER,
        "Vektor ke NN",
        FontId::proportional(9.0),
        Color32::from_rgb(145, 160, 180),
    );
    card_centers_left.push(pos2(flat_rect.min.x, flat_rect.center().y));
    card_centers_right.push(pos2(flat_rect.max.x, flat_rect.center().y));

    for i in 0..(total_cards - 1) {
        let p0 = card_centers_right[i] + vec2(1.0, 0.0);
        let p1 = card_centers_left[i + 1] - vec2(1.0, 0.0);
        let (is_lit, is_flowing, col) = if i == 0 {
            (
                anim.progress >= slices.input_range.1,
                anim.progress >= slices.input_range.0
                    && anim.progress <= slices.step_ranges.first().map(|r| r.1).unwrap_or(0.2),
                CYAN,
            )
        } else if i <= num_steps {
            let r = slices.step_ranges[i - 1];
            let next_end = if i < num_steps {
                slices.step_ranges[i].1
            } else {
                slices.flatten_range.1
            };
            (
                anim.progress >= r.1,
                anim.progress >= r.0 && anim.progress <= next_end,
                if i < num_steps && res.cnn_steps[i].kind == CnnStepKind::Pool {
                    AMBER
                } else {
                    CYAN
                },
            )
        } else {
            (flat_done, flat_active, EMERALD)
        };
        draw_animated_pipe(&painter, p0, p1, is_lit, is_flowing, anim.idle_time, col);
    }
}

fn draw_microscope_panel(
    ui: &mut egui::Ui,
    inference: Option<&InferenceResult>,
    textures: Option<&InferenceTextures>,
    anim: &mut AnimState,
) {
    let avail_w = ui.available_width().max(500.0);
    let h = 160.0;

    let Some(res) = inference else {
        let (resp, painter) = ui.allocate_painter(vec2(avail_w, h), egui::Sense::hover());
        painter.rect_filled(resp.rect, Rounding::same(10.0), PANEL_BG);
        painter.rect_stroke(resp.rect, Rounding::same(10.0), mk_stroke(1.0, BORDER_DIM));
        painter.text(
            resp.rect.center(),
            Align2::CENTER_CENTER,
            "Mikroskop Operasi Kernel Konvolusi & MaxPooling akan tampil di sini",
            FontId::proportional(12.0),
            Color32::from_rgb(125, 140, 165),
        );
        return;
    };

    if res.cnn_steps.is_empty() {
        return;
    }

    let slices = TimelineSlices::compute(&res.cnn_steps, res.dense_layers.len());
    let active_step_idx = if anim.auto_follow {
        slices.active_cnn_step(anim.progress).unwrap_or_else(|| {
            if anim.progress < slices.input_range.1 {
                0
            } else {
                res.cnn_steps.len().saturating_sub(1)
            }
        })
    } else {
        anim.selected_step
            .unwrap_or(0)
            .min(res.cnn_steps.len().saturating_sub(1))
    };

    let step: &CnnStepData = &res.cnn_steps[active_step_idx];
    let step_range = slices.step_ranges[active_step_idx];
    let step_t = if !anim.auto_follow {
        if anim.progress >= step_range.0 && anim.progress <= step_range.1 {
            TimelineSlices::local_t(anim.progress, step_range)
        } else {
            (anim.idle_time * 0.22) % 1.0
        }
    } else if anim.progress >= step_range.1 {
        1.0
    } else {
        TimelineSlices::local_t(anim.progress, step_range)
    };

    let (resp, painter) = ui.allocate_painter(vec2(avail_w, h), egui::Sense::click());
    let rect = resp.rect;

    painter.rect_filled(rect, Rounding::same(10.0), PANEL_BG);
    painter.rect_stroke(rect, Rounding::same(10.0), mk_stroke(1.0, BORDER_DIM));

    let header_y = rect.min.y + 15.0;
    let kind_tag = if step.kind == CnnStepKind::Conv {
        format!(
            "MIKROSKOP KONVOLUSI: {} (Kernel {}x{}, {} Filter)",
            step.layer_name, step.kernel_or_pool_size[0], step.kernel_or_pool_size[1], step.channels
        )
    } else {
        format!(
            "MIKROSKOP MAX POOLING: {} (Jendela {}x{}, Reduksi {}x{} -> {}x{})",
            step.layer_name,
            step.kernel_or_pool_size[0],
            step.kernel_or_pool_size[1],
            step.input_hw[0],
            step.input_hw[1],
            step.output_hw[0],
            step.output_hw[1]
        )
    };

    painter.text(
        pos2(rect.min.x + 14.0, header_y),
        Align2::LEFT_CENTER,
        kind_tag,
        FontId::proportional(11.5),
        if step.kind == CnnStepKind::Conv {
            CYAN
        } else {
            AMBER
        },
    );

    let btn_rect = Rect::from_min_size(pos2(rect.max.x - 135.0, rect.min.y + 6.0), vec2(124.0, 20.0));
    painter.rect_filled(
        btn_rect,
        Rounding::same(4.0),
        if anim.auto_follow {
            Color32::from_rgb(20, 85, 110)
        } else {
            Color32::from_rgb(95, 70, 20)
        },
    );
    painter.text(
        btn_rect.center(),
        Align2::CENTER_CENTER,
        if anim.auto_follow {
            "Mode: Auto-Follow"
        } else {
            "Kembali Auto-Follow"
        },
        FontId::proportional(9.5),
        Color32::WHITE,
    );
    if resp.clicked() {
        if let Some(p) = resp.interact_pointer_pos() {
            if btn_rect.contains(p) {
                anim.auto_follow = true;
                anim.selected_step = None;
            }
        }
    }

    let content_top = rect.min.y + 30.0;
    let box_sz = (rect.height() - 40.0).clamp(92.0, 118.0);
    let mid_w = (rect.width() - box_sz * 2.0 - 90.0).clamp(240.0, 440.0);
    let total_w = box_sz * 2.0 + mid_w + 48.0;
    let x0 = rect.center().x - total_w * 0.5;

    let src_rect = Rect::from_min_size(pos2(x0, content_top), vec2(box_sz, box_sz));
    let mid_rect = Rect::from_min_size(pos2(x0 + box_sz + 24.0, content_top), vec2(mid_w, box_sz));
    let out_rect = Rect::from_min_size(
        pos2(x0 + box_sz + mid_w + 48.0, content_top),
        vec2(box_sz, box_sz),
    );

    let stex = textures.and_then(|t| t.steps.get(active_step_idx));

    match step.kind {
        CnnStepKind::Conv => {
            painter.rect_filled(src_rect, Rounding::same(4.0), BG_DARK);
            if let Some(t) = stex {
                painter.image(
                    t.primary_source_tex.id(),
                    src_rect,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            painter.rect_stroke(src_rect, Rounding::same(4.0), mk_stroke(1.2, BORDER_DIM));

            let out_w = step.primary_w.max(1);
            let out_h = step.primary_h.max(1);
            let total_px = (out_w * out_h).max(1);
            let idx_f = step_t * (total_px.saturating_sub(1)) as f32;
            let cur_idx = (idx_f.round() as usize).min(total_px - 1);
            let cur_row = cur_idx / out_w;
            let cur_col = cur_idx % out_w;

            let u_x = (cur_col as f32 + 0.5) / out_w as f32;
            let u_y = (cur_row as f32 + 0.5) / out_h as f32;

            let kh = step.kernel_or_pool_size[0].max(1);
            let kw = step.kernel_or_pool_size[1].max(1);
            let patch_w = (box_sz / step.source_w.max(1) as f32) * kw as f32;
            let patch_h = (box_sz / step.source_h.max(1) as f32) * kh as f32;
            let patch_center = pos2(
                src_rect.min.x + u_x * src_rect.width(),
                src_rect.min.y + u_y * src_rect.height(),
            );
            let patch_rect = Rect::from_center_size(
                patch_center,
                vec2(patch_w.max(12.0), patch_h.max(12.0)),
            )
            .intersect(src_rect);

            painter.rect_filled(
                patch_rect,
                Rounding::same(1.5),
                Color32::from_rgba_unmultiplied(56, 189, 248, 60),
            );
            painter.rect_stroke(patch_rect, Rounding::same(1.5), mk_stroke(2.0, CYAN));

            painter.rect_filled(mid_rect, Rounding::same(6.0), CARD_BG);
            painter.rect_stroke(mid_rect, Rounding::same(6.0), mk_stroke(1.0, BORDER_DIM));

            let grid_cols = kw.min(5);
            let grid_rows = kh.min(5);
            let cell_s = (mid_rect.height() - 26.0) / grid_rows as f32;
            let k_origin = pos2(mid_rect.min.x + 12.0, mid_rect.min.y + 18.0);

            painter.text(
                pos2(k_origin.x + (grid_cols as f32 * cell_s) * 0.5, mid_rect.min.y + 9.0),
                Align2::CENTER_CENTER,
                format!("Bobot Kernel Filter #{}", step.top_indices.first().copied().unwrap_or(0)),
                FontId::proportional(9.5),
                Color32::from_rgb(190, 210, 235),
            );

            let max_kw = step
                .kernel_weights
                .iter()
                .map(|v| v.abs())
                .fold(0.01f32, f32::max);

            let mut dot_sum = step.bias_val;
            let src_cx =
                ((u_x * step.source_w as f32) as isize).clamp(0, step.source_w.max(1) as isize - 1);
            let src_cy =
                ((u_y * step.source_h as f32) as isize).clamp(0, step.source_h.max(1) as isize - 1);

            for r in 0..grid_rows {
                for c in 0..grid_cols {
                    let w_idx = r * kw + c;
                    let w_val = step.kernel_weights.get(w_idx).copied().unwrap_or(0.0);

                    let sx = (src_cx + c as isize - (grid_cols as isize / 2))
                        .clamp(0, step.source_w.max(1) as isize - 1) as usize;
                    let sy = (src_cy + r as isize - (grid_rows as isize / 2))
                        .clamp(0, step.source_h.max(1) as isize - 1) as usize;
                    let pix_val = step
                        .primary_source_u8
                        .get(sy * step.source_w + sx)
                        .copied()
                        .unwrap_or(0) as f32
                        / 255.0;
                    dot_sum += pix_val * w_val;

                    let cr = Rect::from_min_size(
                        pos2(k_origin.x + c as f32 * cell_s, k_origin.y + r as f32 * cell_s),
                        vec2(cell_s - 2.0, cell_s - 2.0),
                    );
                    let intensity = (w_val.abs() / max_kw).clamp(0.15, 1.0);
                    let cell_col = if w_val >= 0.0 {
                        Color32::from_rgba_unmultiplied(30, 145, 200, (190.0 * intensity) as u8)
                    } else {
                        Color32::from_rgba_unmultiplied(215, 85, 65, (190.0 * intensity) as u8)
                    };
                    painter.rect_filled(cr, Rounding::same(3.0), cell_col);
                    painter.rect_stroke(cr, Rounding::same(3.0), mk_stroke(0.8, BORDER_DIM));
                    painter.text(
                        cr.center(),
                        Align2::CENTER_CENTER,
                        format!("{:+.2}", w_val),
                        FontId::monospace(8.5),
                        Color32::WHITE,
                    );
                }
            }

            let relu_out = dot_sum.max(0.0);
            let k_right = pos2(k_origin.x + grid_cols as f32 * cell_s + 6.0, mid_rect.center().y);
            let relu_pos = pos2(mid_rect.max.x - 54.0, mid_rect.center().y);

            painter.line_segment(
                [patch_rect.right_center(), pos2(k_origin.x - 4.0, mid_rect.center().y)],
                mk_stroke(1.5, CYAN),
            );
            painter.line_segment([k_right, relu_pos - vec2(28.0, 0.0)], mk_stroke(1.8, EMERALD));

            let relu_box = Rect::from_center_size(relu_pos, vec2(74.0, 44.0));
            painter.rect_filled(relu_box, Rounding::same(6.0), BG_DARK);
            painter.rect_stroke(
                relu_box,
                Rounding::same(6.0),
                mk_stroke(1.4, if relu_out > 0.0 { EMERALD } else { CORAL }),
            );
            painter.text(
                pos2(relu_pos.x, relu_pos.y - 10.0),
                Align2::CENTER_CENTER,
                "∑(x·w)+b -> ReLU",
                FontId::proportional(8.5),
                Color32::from_rgb(175, 195, 215),
            );
            painter.text(
                pos2(relu_pos.x, relu_pos.y + 8.0),
                Align2::CENTER_CENTER,
                format!("{:.3}", relu_out),
                FontId::monospace(11.5),
                if relu_out > 0.0 { EMERALD } else { CORAL },
            );

            painter.rect_filled(out_rect, Rounding::same(4.0), BG_DARK);
            if let Some(t) = stex {
                if step_t >= 0.999 {
                    painter.image(
                        t.primary_map_tex.id(),
                        out_rect,
                        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                        Color32::WHITE,
                    );
                } else {
                    let row_uv0 = cur_row as f32 / out_h as f32;
                    let row_uv1 = (cur_row + 1) as f32 / out_h as f32;
                    let col_uv = (cur_col + 1) as f32 / out_w as f32;

                    if cur_row > 0 {
                        let top_r = Rect::from_min_max(
                            out_rect.min,
                            pos2(out_rect.max.x, out_rect.min.y + out_rect.height() * row_uv0),
                        );
                        painter.image(
                            t.primary_map_tex.id(),
                            top_r,
                            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, row_uv0)),
                            Color32::WHITE,
                        );
                    }
                    let row_r = Rect::from_min_max(
                        pos2(out_rect.min.x, out_rect.min.y + out_rect.height() * row_uv0),
                        pos2(
                            out_rect.min.x + out_rect.width() * col_uv,
                            out_rect.min.y + out_rect.height() * row_uv1,
                        ),
                    );
                    painter.image(
                        t.primary_map_tex.id(),
                        row_r,
                        Rect::from_min_max(pos2(0.0, row_uv0), pos2(col_uv, row_uv1)),
                        Color32::WHITE,
                    );
                }
            }
            painter.rect_stroke(out_rect, Rounding::same(4.0), mk_stroke(1.2, CYAN));

            let write_pos = pos2(
                out_rect.min.x + u_x * out_rect.width(),
                out_rect.min.y + u_y * out_rect.height(),
            );
            painter.line_segment([relu_box.right_center(), write_pos], mk_stroke(1.4, EMERALD));
            if step_t < 0.999 {
                draw_glow_circle(&painter, write_pos, 3.5, GOLD, 1.0);
            }
        }

        CnnStepKind::Pool => {
            painter.rect_filled(src_rect, Rounding::same(4.0), BG_DARK);
            if let Some(t) = stex {
                painter.image(
                    t.primary_source_tex.id(),
                    src_rect,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            painter.rect_stroke(src_rect, Rounding::same(4.0), mk_stroke(1.2, BORDER_DIM));

            let ow = step.primary_w.max(1);
            let oh = step.primary_h.max(1);
            let total_blocks = (ow * oh).max(1);
            let idx_f = step_t * (total_blocks.saturating_sub(1)) as f32;
            let cur_idx = (idx_f.round() as usize).min(total_blocks - 1);
            let py = cur_idx / ow;
            let px = cur_idx % ow;

            let blk_w = src_rect.width() / ow as f32;
            let blk_h = src_rect.height() / oh as f32;
            let win_rect = Rect::from_min_size(
                pos2(src_rect.min.x + px as f32 * blk_w, src_rect.min.y + py as f32 * blk_h),
                vec2(blk_w, blk_h),
            );
            painter.rect_filled(
                win_rect,
                Rounding::same(1.5),
                Color32::from_rgba_unmultiplied(255, 183, 77, 70),
            );
            painter.rect_stroke(win_rect, Rounding::same(1.5), mk_stroke(2.0, GOLD));

            painter.rect_filled(mid_rect, Rounding::same(6.0), CARD_BG);
            painter.rect_stroke(mid_rect, Rounding::same(6.0), mk_stroke(1.0, BORDER_DIM));

            let sw = step.source_w.max(2);
            let sh = step.source_h.max(2);
            let sx0 = (px * 2).min(sw - 1);
            let sx1 = (px * 2 + 1).min(sw - 1);
            let sy0 = (py * 2).min(sh - 1);
            let sy1 = (py * 2 + 1).min(sh - 1);
            let vals_2x2 = [
                step.primary_source_u8.get(sy0 * sw + sx0).copied().unwrap_or(0) as f32 / 255.0,
                step.primary_source_u8.get(sy0 * sw + sx1).copied().unwrap_or(0) as f32 / 255.0,
                step.primary_source_u8.get(sy1 * sw + sx0).copied().unwrap_or(0) as f32 / 255.0,
                step.primary_source_u8.get(sy1 * sw + sx1).copied().unwrap_or(0) as f32 / 255.0,
            ];
            let (max_i, max_val) = vals_2x2
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, &v)| (i, v))
                .unwrap_or((0, 0.0));

            let p_cell = ((mid_rect.height() - 30.0) / 2.0).clamp(24.0, 38.0);
            let g_origin = pos2(mid_rect.min.x + 18.0, mid_rect.min.y + 20.0);

            painter.text(
                pos2(g_origin.x + p_cell, mid_rect.min.y + 10.0),
                Align2::CENTER_CENTER,
                "Patch 2x2 Pra-Pooling",
                FontId::proportional(9.5),
                Color32::from_rgb(195, 210, 230),
            );

            for (idx, &v) in vals_2x2.iter().enumerate() {
                let r = idx / 2;
                let c = idx % 2;
                let cr = Rect::from_min_size(
                    pos2(g_origin.x + c as f32 * p_cell, g_origin.y + r as f32 * p_cell),
                    vec2(p_cell - 3.0, p_cell - 3.0),
                );
                let is_max = idx == max_i;
                painter.rect_filled(
                    cr,
                    Rounding::same(4.0),
                    if is_max {
                        Color32::from_rgb(190, 140, 25)
                    } else {
                        Color32::from_rgb(45, 55, 75)
                    },
                );
                painter.rect_stroke(
                    cr,
                    Rounding::same(4.0),
                    mk_stroke(
                        if is_max { 2.0 } else { 1.0 },
                        if is_max { GOLD } else { BORDER_DIM },
                    ),
                );
                painter.text(
                    cr.center(),
                    Align2::CENTER_CENTER,
                    format!("{:.2}", v),
                    FontId::monospace(10.0),
                    Color32::WHITE,
                );
            }

            let max_box = Rect::from_center_size(
                pos2(mid_rect.max.x - 62.0, mid_rect.center().y),
                vec2(88.0, 52.0),
            );
            painter.line_segment(
                [win_rect.right_center(), pos2(g_origin.x - 4.0, mid_rect.center().y)],
                mk_stroke(1.5, GOLD),
            );
            painter.line_segment(
                [
                    pos2(g_origin.x + p_cell * 2.0 + 4.0, mid_rect.center().y),
                    max_box.left_center(),
                ],
                mk_stroke(1.8, GOLD),
            );

            painter.rect_filled(max_box, Rounding::same(6.0), BG_DARK);
            painter.rect_stroke(max_box, Rounding::same(6.0), mk_stroke(1.6, GOLD));
            painter.text(
                pos2(max_box.center().x, max_box.center().y - 12.0),
                Align2::CENTER_CENTER,
                "MAX(2x2)",
                FontId::proportional(9.5),
                AMBER,
            );
            painter.text(
                pos2(max_box.center().x, max_box.center().y + 3.0),
                Align2::CENTER_CENTER,
                format!("{:.2}", max_val),
                FontId::monospace(12.5),
                GOLD,
            );
            painter.text(
                pos2(max_box.center().x, max_box.center().y + 18.0),
                Align2::CENTER_CENTER,
                "Hemat 75% ukuran",
                FontId::proportional(8.0),
                Color32::from_rgb(155, 175, 195),
            );

            painter.rect_filled(out_rect, Rounding::same(4.0), BG_DARK);
            if let Some(t) = stex {
                if step_t >= 0.999 {
                    painter.image(
                        t.primary_map_tex.id(),
                        out_rect,
                        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                        Color32::WHITE,
                    );
                } else {
                    let row_uv0 = py as f32 / oh as f32;
                    let row_uv1 = (py + 1) as f32 / oh as f32;
                    let col_uv = (px + 1) as f32 / ow as f32;
                    if py > 0 {
                        let top_r = Rect::from_min_max(
                            out_rect.min,
                            pos2(out_rect.max.x, out_rect.min.y + out_rect.height() * row_uv0),
                        );
                        painter.image(
                            t.primary_map_tex.id(),
                            top_r,
                            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, row_uv0)),
                            Color32::WHITE,
                        );
                    }
                    let row_r = Rect::from_min_max(
                        pos2(out_rect.min.x, out_rect.min.y + out_rect.height() * row_uv0),
                        pos2(
                            out_rect.min.x + out_rect.width() * col_uv,
                            out_rect.min.y + out_rect.height() * row_uv1,
                        ),
                    );
                    painter.image(
                        t.primary_map_tex.id(),
                        row_r,
                        Rect::from_min_max(pos2(0.0, row_uv0), pos2(col_uv, row_uv1)),
                        Color32::WHITE,
                    );
                }
            }
            painter.rect_stroke(out_rect, Rounding::same(4.0), mk_stroke(1.2, AMBER));

            let out_cell_pos = pos2(
                out_rect.min.x + ((px as f32 + 0.5) / ow as f32) * out_rect.width(),
                out_rect.min.y + ((py as f32 + 0.5) / oh as f32) * out_rect.height(),
            );
            painter.line_segment([max_box.right_center(), out_cell_pos], mk_stroke(1.4, GOLD));
            if step_t < 0.999 {
                draw_glow_circle(&painter, out_cell_pos, 3.8, GOLD, 1.0);
            }
        }
    }
}

fn draw_neural_network_panel(
    ui: &mut egui::Ui,
    inference: Option<&InferenceResult>,
    anim: &AnimState,
) {
    let avail_w = ui.available_width().max(500.0);
    let avail_h = ui.available_height().max(230.0);
    let (resp, painter) = ui.allocate_painter(vec2(avail_w, avail_h), egui::Sense::hover());
    let rect = resp.rect;

    painter.rect_filled(rect, Rounding::same(10.0), PANEL_BG);
    painter.rect_stroke(rect, Rounding::same(10.0), mk_stroke(1.0, BORDER_DIM));

    painter.text(
        pos2(rect.min.x + 14.0, rect.min.y + 15.0),
        Align2::LEFT_CENTER,
        "SIMULASI KERJA NEURAL NETWORK: FLATTEN -> DENSE HIDDEN (ReLU) -> OUTPUT SOFTMAX",
        FontId::proportional(11.5),
        Color32::from_rgb(225, 235, 250),
    );

    let Some(res) = inference else {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Jaringan Saraf (Dense Layer & Output) akan menyala setelah gambar diproses",
            FontId::proportional(12.5),
            Color32::from_rgb(125, 140, 165),
        );
        return;
    };

    let slices = TimelineSlices::compute(&res.cnn_steps, res.dense_layers.len());
    let num_cols = 1 + res.dense_layers.len();
    let left_pad = 64.0;
    let right_pad = 195.0;
    let usable_w = (rect.width() - left_pad - right_pad).max(160.0);
    let col_step = if num_cols > 1 {
        usable_w / (num_cols - 1) as f32
    } else {
        0.0
    };

    let top_y = rect.min.y + 42.0;
    let bot_y = rect.max.y - 22.0;

    struct NodeInfo {
        pos: Pos2,
        act: f32,
        raw: f32,
        orig_idx: usize,
        layer_title: String,
    }
    let mut columns: Vec<Vec<NodeInfo>> = Vec::with_capacity(num_cols);

    let n_flat = res.flatten.activations.len().max(1);
    let mut flat_nodes = Vec::with_capacity(n_flat);
    for i in 0..n_flat {
        let frac = if n_flat > 1 {
            i as f32 / (n_flat - 1) as f32
        } else {
            0.5
        };
        let y = top_y + frac * (bot_y - top_y);
        flat_nodes.push(NodeInfo {
            pos: pos2(rect.min.x + left_pad, y),
            act: res.flatten.activations[i],
            raw: res.flatten.raw_values.get(i).copied().unwrap_or(0.0),
            orig_idx: i,
            layer_title: format!("{} ({} total)", res.flatten.layer_name, res.flatten.total_dims),
        });
    }
    painter.text(
        pos2(rect.min.x + left_pad, rect.min.y + 30.0),
        Align2::CENTER_CENTER,
        format!("Flatten ({})", res.flatten.total_dims),
        FontId::proportional(9.5),
        EMERALD,
    );
    columns.push(flat_nodes);

    for (d_idx, dl) in res.dense_layers.iter().enumerate() {
        let col_x = rect.min.x + left_pad + (d_idx + 1) as f32 * col_step;
        let n_u = dl.activations.len().max(1);
        let mut nodes = Vec::with_capacity(n_u);
        for i in 0..n_u {
            let frac = if n_u > 1 {
                i as f32 / (n_u - 1) as f32
            } else {
                0.5
            };
            let pad_v = if dl.is_output { 14.0 } else { 4.0 };
            let y = (top_y + pad_v) + frac * ((bot_y - pad_v) - (top_y + pad_v));
            nodes.push(NodeInfo {
                pos: pos2(col_x, y),
                act: dl.activations[i],
                raw: dl.raw_values.get(i).copied().unwrap_or(0.0),
                orig_idx: dl.unit_indices.get(i).copied().unwrap_or(i),
                layer_title: format!("{} ({} unit)", dl.layer_name, dl.total_units),
            });
        }
        let col_label = if dl.is_output {
            "Output (Softmax)".to_string()
        } else {
            format!("Dense ({} ReLU)", dl.total_units)
        };
        painter.text(
            pos2(col_x, rect.min.y + 30.0),
            Align2::CENTER_CENTER,
            col_label,
            FontId::proportional(9.5),
            if dl.is_output { GOLD } else { CYAN },
        );
        columns.push(nodes);
    }

    let best_class = res
        .predictions
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);

    for (d_idx, dl) in res.dense_layers.iter().enumerate() {
        let src_col = &columns[d_idx];
        let dst_col = &columns[d_idx + 1];

        let range = slices.dense_ranges.get(d_idx).copied().unwrap_or((0.70, 0.90));
        let wave_t = TimelineSlices::local_t(anim.progress, range);
        let is_active_wave = anim.progress >= range.0 && anim.progress <= range.1;
        let wave_done = anim.progress >= range.1;

        let max_abs_w = dl
            .weights_matrix
            .iter()
            .flat_map(|r| r.iter())
            .map(|w| w.abs())
            .fold(0.05f32, f32::max);

        for (i, s_node) in src_col.iter().enumerate() {
            for (j, d_node) in dst_col.iter().enumerate() {
                let w = dl
                    .weights_matrix
                    .get(i)
                    .and_then(|row| row.get(j))
                    .copied()
                    .unwrap_or(0.0);
                let norm_w = (w.abs() / max_abs_w).clamp(0.0, 1.0);
                let signal_strength = (s_node.act * norm_w).clamp(0.0, 1.0);

                let base_alpha = if wave_done || is_active_wave {
                    (16.0 + 135.0 * signal_strength).min(185.0) as u8
                } else {
                    18
                };

                let edge_col =
                    if dl.is_output && j == best_class && (wave_done || wave_t > 0.65) && w > 0.0 {
                        Color32::from_rgba_unmultiplied(
                            129,
                            199,
                            132,
                            (base_alpha as u16 + 50).min(230) as u8,
                        )
                    } else if w >= 0.0 {
                        Color32::from_rgba_unmultiplied(56, 189, 248, base_alpha)
                    } else {
                        Color32::from_rgba_unmultiplied(
                            255,
                            112,
                            67,
                            (base_alpha as f32 * 0.75) as u8,
                        )
                    };

                let stroke_w = 0.6 + 1.8 * signal_strength;
                painter.line_segment([s_node.pos, d_node.pos], mk_stroke(stroke_w, edge_col));

                if signal_strength > 0.22 {
                    if is_active_wave {
                        let stagger = ((i * 3 + j * 5) % 7) as f32 * 0.04;
                        let p_t = ((wave_t - stagger) / (0.85 - stagger).max(0.2)).clamp(0.0, 1.0);
                        if p_t > 0.0 && p_t < 1.0 {
                            let orb = lerp_pos(s_node.pos, d_node.pos, p_t);
                            let orb_col = if w >= 0.0 { CYAN } else { CORAL };
                            draw_glow_circle(
                                &painter,
                                orb,
                                2.2 + signal_strength * 1.6,
                                orb_col,
                                0.9,
                            );
                        }
                    } else if wave_done && anim.progress >= 0.99 {
                        let is_winning_link = !dl.is_output || j == best_class;
                        if is_winning_link && signal_strength > 0.34 {
                            let speed = 0.55 + (i % 3) as f32 * 0.12;
                            let phase =
                                (anim.idle_time * speed + (i * 7 + j * 11) as f32 * 0.19) % 1.0;
                            let orb = lerp_pos(s_node.pos, d_node.pos, phase);
                            let orb_col = if dl.is_output { EMERALD } else { CYAN };
                            draw_glow_circle(&painter, orb, 2.1, orb_col, 0.75);
                        }
                    }
                }
            }
        }
    }

    let hover_pos = ui.ctx().pointer_hover_pos();
    let mut hovered_tip: Option<(Pos2, String)> = None;

    let flat_t = TimelineSlices::local_t(anim.progress, slices.flatten_range);
    let out_t = ease_out_cubic(TimelineSlices::local_t(anim.progress, slices.output_range));

    for (col_idx, nodes) in columns.iter().enumerate() {
        let is_flatten = col_idx == 0;
        let is_output = col_idx > 0 && res.dense_layers[col_idx - 1].is_output;

        let arrival_t = if is_flatten {
            flat_t
        } else {
            let range = slices.dense_ranges[col_idx - 1];
            let wt = TimelineSlices::local_t(anim.progress, range);
            ((wt - 0.35) / 0.65).clamp(0.0, 1.0)
        };

        for (n_idx, node) in nodes.iter().enumerate() {
            let act_vis = (node.act * arrival_t).clamp(0.0, 1.0);
            let r = if is_output { 12.5 } else { 7.5 };

            if is_output {
                let is_win = n_idx == best_class;
                let prob_vis = res.predictions.get(n_idx).copied().unwrap_or(0.0) * out_t;
                let col = if is_win && out_t > 0.25 {
                    EMERALD
                } else {
                    Color32::from_rgb(
                        (45.0 + 70.0 * prob_vis) as u8,
                        (65.0 + 125.0 * prob_vis) as u8,
                        (95.0 + 150.0 * prob_vis) as u8,
                    )
                };

                if is_win && anim.progress >= 0.92 {
                    let pulse = 0.5 + 0.5 * (anim.idle_time * 4.0).sin();
                    painter.circle_stroke(
                        node.pos,
                        r + 4.0 + pulse * 3.0,
                        mk_stroke(1.8, Color32::from_rgba_unmultiplied(129, 199, 132, 160)),
                    );
                }

                draw_glow_circle(&painter, node.pos, r, col, prob_vis.max(0.15));
                painter.circle_stroke(
                    node.pos,
                    r,
                    mk_stroke(
                        1.4,
                        if is_win && out_t > 0.2 {
                            GOLD
                        } else {
                            Color32::WHITE
                        },
                    ),
                );

                let label_x = node.pos.x + 20.0;
                let class_name = DISPLAY_NAMES.get(n_idx).copied().unwrap_or("Class");
                painter.text(
                    pos2(label_x, node.pos.y - 5.0),
                    Align2::LEFT_CENTER,
                    class_name,
                    FontId::proportional(10.5),
                    if is_win && out_t > 0.25 {
                        EMERALD
                    } else {
                        Color32::from_rgb(215, 225, 240)
                    },
                );

                let bar_track =
                    Rect::from_min_size(pos2(label_x, node.pos.y + 3.0), vec2(96.0, 6.0));
                painter.rect_filled(bar_track, Rounding::same(2.0), BG_DARK);
                let fill_w = (96.0 * prob_vis).max(if prob_vis > 0.01 { 2.0 } else { 0.0 });
                if fill_w > 0.0 {
                    painter.rect_filled(
                        Rect::from_min_size(bar_track.min, vec2(fill_w, 6.0)),
                        Rounding::same(2.0),
                        if is_win { EMERALD } else { BLUE_SOFT },
                    );
                }
                painter.text(
                    pos2(label_x + 104.0, node.pos.y + 3.0),
                    Align2::LEFT_CENTER,
                    format!("{:.1}%", prob_vis * 100.0),
                    FontId::monospace(10.0),
                    if is_win && out_t > 0.25 {
                        EMERALD
                    } else {
                        Color32::from_rgb(175, 190, 210)
                    },
                );
            } else {
                let base_col = if is_flatten { EMERALD } else { CYAN };
                let fill = Color32::from_rgb(
                    (32.0 + (base_col.r() as f32 - 32.0) * act_vis) as u8,
                    (40.0 + (base_col.g() as f32 - 40.0) * act_vis) as u8,
                    (54.0 + (base_col.b() as f32 - 54.0) * act_vis) as u8,
                );
                draw_glow_circle(&painter, node.pos, r, fill, act_vis);
                painter.circle_stroke(
                    node.pos,
                    r,
                    mk_stroke(1.0, if act_vis > 0.3 { base_col } else { BORDER_DIM }),
                );
            }

            if let Some(hp) = hover_pos {
                if hp.distance(node.pos) <= r + 4.0 {
                    hovered_tip = Some((
                        hp,
                        format!(
                            "{}\nNeuron #{}\nAktivasi: {:.4}",
                            node.layer_title, node.orig_idx, node.raw
                        ),
                    ));
                }
            }
        }
    }

    if let Some((hp, txt)) = hovered_tip {
        let tip_rect = Rect::from_min_size(hp + vec2(12.0, -48.0), vec2(178.0, 52.0));
        painter.rect_filled(tip_rect, Rounding::same(6.0), Color32::from_rgb(14, 18, 26));
        painter.rect_stroke(tip_rect, Rounding::same(6.0), mk_stroke(1.0, CYAN));
        painter.text(
            tip_rect.min + vec2(8.0, 7.0),
            Align2::LEFT_TOP,
            txt,
            FontId::proportional(10.0),
            Color32::WHITE,
        );
    }
}

fn draw_stage_trend_chart(ui: &mut egui::Ui, stages: &[StageReport]) {
    let w = ui.available_width().max(360.0);
    let h = 115.0;
    let (resp, painter) = ui.allocate_painter(vec2(w, h), egui::Sense::hover());
    let rect = resp.rect;

    painter.rect_filled(rect, Rounding::same(6.0), BG_DARK);
    painter.rect_stroke(rect, Rounding::same(6.0), mk_stroke(1.0, BORDER_DIM));

    painter.text(
        pos2(rect.min.x + 10.0, rect.min.y + 12.0),
        Align2::LEFT_CENTER,
        "Tren Akurasi per Tahap Training (%)",
        FontId::proportional(10.5),
        Color32::from_rgb(200, 215, 235),
    );

    if stages.is_empty() {
        painter.text(
            rect.center() + vec2(0.0, 6.0),
            Align2::CENTER_CENTER,
            "Belum ada tahap Update Model yang tercatat.",
            FontId::proportional(11.0),
            Color32::from_rgb(130, 145, 165),
        );
        return;
    }

    let plot = Rect::from_min_max(
        pos2(rect.min.x + 36.0, rect.min.y + 24.0),
        pos2(rect.max.x - 14.0, rect.max.y - 18.0),
    );

    for pct in [0.0f32, 50.0, 100.0] {
        let y = plot.max.y - (pct / 100.0) * plot.height();
        painter.line_segment(
            [pos2(plot.min.x, y), pos2(plot.max.x, y)],
            mk_stroke(0.7, Color32::from_rgb(45, 55, 75)),
        );
        painter.text(
            pos2(plot.min.x - 4.0, y),
            Align2::RIGHT_CENTER,
            format!("{:.0}%", pct),
            FontId::monospace(8.5),
            Color32::from_rgb(135, 150, 170),
        );
    }

    let n = stages.len();
    let mut pts_stage = Vec::with_capacity(n);
    let mut pts_cum = Vec::with_capacity(n);
    for (idx, st) in stages.iter().enumerate() {
        let x = if n == 1 {
            plot.center().x
        } else {
            plot.min.x + (idx as f32 / (n - 1) as f32) * plot.width()
        };
        let y_st = plot.max.y - (st.akurasi_persen / 100.0).clamp(0.0, 1.0) * plot.height();
        let y_cu =
            plot.max.y - (st.akurasi_kumulatif_persen / 100.0).clamp(0.0, 1.0) * plot.height();
        pts_stage.push(pos2(x, y_st));
        pts_cum.push(pos2(x, y_cu));
    }

    if n >= 2 {
        for i in 0..(n - 1) {
            painter.line_segment([pts_cum[i], pts_cum[i + 1]], mk_stroke(1.4, BLUE_SOFT));
            painter.line_segment([pts_stage[i], pts_stage[i + 1]], mk_stroke(2.0, EMERALD));
        }
    }
    if n <= 40 {
        for p in &pts_stage {
            painter.circle_filled(*p, 2.8, GOLD);
        }
    } else {
        if let Some(&first) = pts_stage.first() {
            painter.circle_filled(first, 3.0, GOLD);
        }
        if let Some(&last) = pts_stage.last() {
            painter.circle_filled(last, 3.0, GOLD);
        }
    }

    painter.text(
        pos2(plot.max.x, rect.max.y - 8.0),
        Align2::RIGHT_CENTER,
        "Hijau: Akurasi Tahap | Biru: Kumulatif",
        FontId::proportional(8.5),
        Color32::from_rgb(155, 175, 195),
    );
}

// ============================================================================
// 5. APLIKASI UTAMA (STATE, EVENT BACKGROUND, AUTO BULK TRAIN, & LAPORAN)
// ============================================================================
enum BgMessage {
    PredictionDone(InferenceResult),
    UpdateDone(Result<(RcnnModel, ReplayBuffer, PersistentAdamState, PathBuf), String>),
}

fn find_updated_model_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            paths.push(dir.join("model_intel_updated.rcnn"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        paths.push(cwd.join("model_intel_updated.rcnn"));
    }
    paths.push(std::env::temp_dir().join("model_intel_updated.rcnn"));
    paths
}

fn load_initial_model() -> (Option<RcnnModel>, String) {
    for p in find_updated_model_paths() {
        if p.exists() {
            if let Ok(bytes) = std::fs::read(&p) {
                if let Ok(model) = RcnnModel::from_bytes(&bytes) {
                    return (Some(model), p.to_string_lossy().to_string());
                }
            }
        }
    }
    match RcnnModel::from_bytes(EMBEDDED_RCNN_BYTES) {
        Ok(m) => (Some(m), "Tertanam di dalam .exe (Built-in)".to_string()),
        Err(e) => (None, format!("Gagal memuat model embedded: {}", e)),
    }
}

struct IntelSceneApp {
    model: Option<RcnnModel>,
    model_source_label: String,
    using_updated_weights: bool,

    processed_img: Option<ProcessedImage>,
    preview_tex: Option<egui::TextureHandle>,
    inference: Option<InferenceResult>,
    inference_textures: Option<InferenceTextures>,
    last_head_features: Option<Vec<f32>>,
    last_conv_tail_input: Option<(Vec<f32>, usize, usize, usize)>,
    last_pred_idx: Option<usize>,
    anim: AnimState,

    bg_rx: Option<Receiver<BgMessage>>,
    is_predicting: bool,
    is_updating_model: bool,
    show_arch_modal: bool,
    modal_message: Option<(String, String)>,

    training_mode: bool,
    training_buffer_x: Vec<Vec<f32>>,
    training_buffer_conv_tail: Vec<Option<(Vec<f32>, usize, usize, usize)>>,
    training_buffer_feat: Vec<Option<Vec<f32>>>,
    training_buffer_y: Vec<usize>,
    training_buffer_wrong: Vec<bool>,
    class_counts: [usize; NUM_CLASSES],
    undo_count: usize,

    replay_buffer: ReplayBuffer,
    adam_state: PersistentAdamState,

    bulk_settings: BulkSettingsModal,
    bulk: Option<BulkTrainState>,
    last_report: Option<BulkReport>,
    show_report_modal: bool,
    export_status_msg: Option<(String, Color32)>,

    status_text: String,
    status_color: Color32,
}

impl IntelSceneApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.window_fill = Color32::from_rgb(20, 24, 32);
        visuals.panel_fill = Color32::from_rgb(24, 29, 38);
        cc.egui_ctx.set_visuals(visuals);

        let (model, src_label) = load_initial_model();
        let using_updated = src_label.contains("model_intel_updated.rcnn");
        let ready = model.is_some();

        let status_text = if let Some(ref m) = model {
            format!(
                "Status: Model Pure Rust Siap ({} layer) | Sumber: {} | Drag & Drop Aktif",
                m.header.layers.len(),
                src_label
            )
        } else {
            format!("PERINGATAN: {}", src_label)
        };

        Self {
            model,
            model_source_label: src_label,
            using_updated_weights: using_updated,

            processed_img: None,
            preview_tex: None,
            inference: None,
            inference_textures: None,
            last_head_features: None,
            last_conv_tail_input: None,
            last_pred_idx: None,
            anim: AnimState::default(),

            bg_rx: None,
            is_predicting: false,
            is_updating_model: false,
            show_arch_modal: false,
            modal_message: None,

            training_mode: false,
            training_buffer_x: Vec::new(),
            training_buffer_conv_tail: Vec::new(),
            training_buffer_feat: Vec::new(),
            training_buffer_y: Vec::new(),
            training_buffer_wrong: Vec::new(),
            class_counts: [0; NUM_CLASSES],
            undo_count: 0,

            replay_buffer: ReplayBuffer::default(),
            adam_state: PersistentAdamState::default(),

            bulk_settings: BulkSettingsModal::default(),
            bulk: None,
            last_report: None,
            show_report_modal: false,
            export_status_msg: None,

            status_text,
            status_color: if ready { EMERALD } else { Color32::from_rgb(255, 102, 102) },
        }
    }

    fn build_bulk_report(b: &BulkTrainState, stopped_early: bool) -> BulkReport {
        let elapsed = b.effective_elapsed_secs();
        let wrong = b.checked_count.saturating_sub(b.correct_count);
        let acc = if b.checked_count > 0 {
            (b.correct_count as f32 / b.checked_count as f32) * 100.0
        } else {
            0.0
        };

        let mut per_class = Vec::with_capacity(NUM_CLASSES);
        for i in 0..NUM_CLASSES {
            let tested = b.per_class_checked[i];
            let ok = b.per_class_correct[i];
            let bad = tested.saturating_sub(ok);
            let c_acc = if tested > 0 {
                (ok as f32 / tested as f32) * 100.0
            } else {
                0.0
            };
            per_class.push(ClassSummaryReport {
                kelas: DISPLAY_NAMES[i].to_string(),
                jumlah_uji: tested,
                benar: ok,
                salah: bad,
                akurasi_persen: c_acc,
            });
        }

        BulkReport {
            status: if stopped_early {
                "Dihentikan Pengguna".to_string()
            } else {
                "Selesai Penuh".to_string()
            },
            folder_sumber: b.root_folder.clone(),
            iterasi_kustom_per_kelas: b.batch_target_per_class,
            total_antrean_foto: b.queue.len(),
            total_uji: b.checked_count,
            total_benar: b.correct_count,
            total_salah: wrong,
            akurasi_keseluruhan_persen: acc,
            total_kali_dilatih: b.updates_done,
            waktu_dihabiskan_detik: elapsed,
            waktu_dihabiskan_format: format_duration_hms(elapsed),
            ringkasan_per_kelas: per_class,
            tahapan_tes: b.stage_reports.clone(),
        }
    }

    fn finish_bulk_session(&mut self, stopped_early: bool) {
        if let Some(b) = self.bulk.take() {
            let report = Self::build_bulk_report(&b, stopped_early);
            self.status_text = format!(
                "Status: Auto Bulk {} | Diuji: {} | Benar: {} | Salah: {} ({:.2}%) | Dilatih: {}x | Waktu: {}",
                if stopped_early { "Dihentikan" } else { "Selesai" },
                report.total_uji,
                report.total_benar,
                report.total_salah,
                report.akurasi_keseluruhan_persen,
                report.total_kali_dilatih,
                report.waktu_dihabiskan_format,
            );
            self.status_color = EMERALD;
            self.last_report = Some(report);
            self.export_status_msg = None;
            self.show_report_modal = true;
        }
    }

    fn poll_background(&mut self, ctx: &egui::Context) {
        let mut finished = false;
        if let Some(rx) = &self.bg_rx {
            let msgs: Vec<BgMessage> = rx.try_iter().collect();
            for msg in msgs {
                finished = true;
                match msg {
                    BgMessage::PredictionDone(res) => {
                        self.is_predicting = false;
                        self.last_head_features = Some(res.head_features.clone());
                        self.last_conv_tail_input = res.conv_tail_input.clone();
                        let (best_i, &best_p) = res
                            .predictions
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                            .unwrap_or((0, &0.0));
                        self.last_pred_idx = Some(best_i);

                        self.inference_textures = Some(create_inference_textures(ctx, &res));
                        self.inference = Some(res);
                        self.anim.progress = 0.0;
                        self.anim.is_playing = true;
                        self.anim.auto_follow = true;
                        self.anim.selected_step = None;

                        if let Some(b) = &mut self.bulk {
                            b.checked_count += 1;
                            b.stage_checked += 1;
                            if let Some(t_cls) = b.last_true_idx {
                                if t_cls < NUM_CLASSES {
                                    b.per_class_checked[t_cls] += 1;
                                    if best_i == t_cls {
                                        b.correct_count += 1;
                                        b.stage_correct += 1;
                                        b.per_class_correct[t_cls] += 1;
                                    }
                                }
                            }
                            b.last_pred_idx = Some(best_i);
                            b.last_pred_conf = best_p;
                            b.phase = BulkPhase::Animating;
                            self.status_text = format!(
                                "Status: [Bulk {}/{}] Memvalidasi '{}' -> Prediksi: {} ({:.1}%)",
                                b.current_idx + 1,
                                b.queue.len(),
                                b.last_file_label,
                                DISPLAY_NAMES[best_i],
                                best_p * 100.0
                            );
                            self.status_color = BLUE_SOFT;
                        } else if let Some(img) = &self.processed_img {
                            self.status_text = format!(
                                "Status: Memuat '{}' & menjalankan animasi CNN Pure Rust",
                                img.file_name
                            );
                            self.status_color = BLUE_SOFT;
                        }
                    }
                    BgMessage::UpdateDone(Ok((new_model, new_replay, new_adam, saved_path))) => {
                        self.is_updating_model = false;
                        self.model = Some(new_model);
                        self.replay_buffer = new_replay;
                        self.adam_state = new_adam;
                        self.using_updated_weights = true;
                        self.model_source_label = saved_path.to_string_lossy().to_string();

                        self.training_buffer_x.clear();
                        self.training_buffer_conv_tail.clear();
                        self.training_buffer_feat.clear();
                        self.training_buffer_y.clear();
                        self.training_buffer_wrong.clear();
                        self.class_counts = [0; NUM_CLASSES];
                        self.undo_count = 0;

                        if let Some(b) = &mut self.bulk {
                            b.updates_done += 1;
                            let now_el = b.effective_elapsed_secs();
                            let stage_dur = (now_el - b.stage_started_elapsed).max(0.01);
                            b.stage_started_elapsed = now_el;

                            let st_uji = b.stage_checked;
                            let st_ok = b.stage_correct;
                            let st_bad = st_uji.saturating_sub(st_ok);
                            let st_acc = if st_uji > 0 {
                                (st_ok as f32 / st_uji as f32) * 100.0
                            } else {
                                0.0
                            };

                            let cum_uji = b.checked_count;
                            let cum_ok = b.correct_count;
                            let cum_bad = cum_uji.saturating_sub(cum_ok);
                            let cum_acc = if cum_uji > 0 {
                                (cum_ok as f32 / cum_uji as f32) * 100.0
                            } else {
                                0.0
                            };

                            b.stage_reports.push(StageReport {
                                tahap: b.updates_done,
                                jumlah_uji: st_uji,
                                benar: st_ok,
                                salah: st_bad,
                                akurasi_persen: st_acc,
                                kumulatif_uji: cum_uji,
                                kumulatif_benar: cum_ok,
                                kumulatif_salah: cum_bad,
                                akurasi_kumulatif_persen: cum_acc,
                                durasi_detik: stage_dur,
                            });

                            b.stage_checked = 0;
                            b.stage_correct = 0;

                            b.current_idx += 1;
                            let done_all = b.current_idx >= b.queue.len();
                            if !done_all {
                                b.phase = BulkPhase::LoadNext;
                                self.status_text = format!(
                                    "Status: [Bulk] Tahap #{} selesai (Akurasi {:.1}%)! Lanjut foto {}/{}...",
                                    b.updates_done,
                                    st_acc,
                                    b.current_idx + 1,
                                    b.queue.len()
                                );
                                self.status_color = EMERALD;
                            } else {
                                self.finish_bulk_session(false);
                            }
                        } else {
                            self.status_text = format!(
                                "Status: Model berhasil dilatih ulang di Rust & disimpan ke '{}'!",
                                saved_path.display()
                            );
                            self.status_color = EMERALD;
                            self.modal_message = Some((
                                "Update Berhasil".to_string(),
                                format!(
                                    "Model AI telah berhasil dilatih ulang (Replay + Adam Persisten) dengan data baru yang seimbang dan disimpan ke:\n{}",
                                    saved_path.display()
                                ),
                            ));
                        }
                    }
                    BgMessage::UpdateDone(Err(err)) => {
                        self.is_updating_model = false;
                        if let Some(b) = &mut self.bulk {
                            if !b.paused {
                                b.toggle_pause();
                            }
                        }
                        self.status_text = format!("Status: Gagal update model: {}", err);
                        self.status_color = Color32::from_rgb(255, 102, 102);
                        self.modal_message = Some(("Error Update".to_string(), err));
                    }
                }
            }
        }
        if finished {
            self.bg_rx = None;
        }
    }

    fn start_prediction(&mut self, ctx: &egui::Context, tensor: Vec<f32>) {
        if let Some(model) = self.model.clone() {
            self.is_predicting = true;
            let (tx, rx) = mpsc::channel();
            self.bg_rx = Some(rx);
            let ctx_clone = ctx.clone();
            thread::spawn(move || {
                let res = model.predict_with_stages(&tensor);
                let _ = tx.send(BgMessage::PredictionDone(res));
                ctx_clone.request_repaint();
            });
        }
    }

    fn load_and_process_image(&mut self, ctx: &egui::Context, path: &PathBuf) {
        if self.is_predicting || self.is_updating_model || self.bulk.is_some() {
            return;
        }
        match preprocess_image(path) {
            Ok(proc_img) => {
                let color_img = egui::ColorImage::from_rgb([150, 150], &proc_img.rgb_150);
                self.preview_tex = Some(ctx.load_texture(
                    "input_preview_150",
                    color_img,
                    egui::TextureOptions::LINEAR,
                ));
                let tensor = proc_img.tensor_bgr_f32.clone();
                let fname = proc_img.file_name.clone();
                self.processed_img = Some(proc_img);
                self.last_head_features = None;
                self.last_conv_tail_input = None;
                self.last_pred_idx = None;

                if self.model.is_some() {
                    self.status_text = format!("Status: Memproses CNN untuk '{}'...", fname);
                    self.status_color = AMBER;
                    self.start_prediction(ctx, tensor);
                } else {
                    self.status_text = "PERINGATAN: Model belum dimuat!".to_string();
                    self.status_color = Color32::from_rgb(255, 102, 102);
                }
            }
            Err(err) => {
                self.status_text = format!("Status: {}", err);
                self.status_color = Color32::from_rgb(255, 102, 102);
            }
        }
    }

    fn browse_image(&mut self, ctx: &egui::Context) {
        if let Some(path) = FileDialog::new()
            .set_title("Pilih Gambar Pemandangan")
            .add_filter("Image Files", &["jpg", "jpeg", "png", "bmp", "webp"])
            .pick_file()
        {
            self.load_and_process_image(ctx, &path);
        }
    }

    fn open_bulk_settings_modal(&mut self) {
        if self.model.is_none() {
            self.modal_message = Some((
                "Model Belum Siap".to_string(),
                "Pastikan model .rcnn telah dimuat sebelum membuka pengaturan Auto Bulk Train."
                    .to_string(),
            ));
            return;
        }
        self.bulk_settings.open = true;
    }

    fn select_bulk_folder_in_modal(&mut self) {
        if let Some(folder) = FileDialog::new()
            .set_title("Pilih Folder seg_test (berisi subfolder buildings..street)")
            .pick_folder()
        {
            self.bulk_settings.selected_folder = Some(folder.clone());
            match scan_seg_test_folder(&folder) {
                Ok((resolved_root, queue, counts)) => {
                    self.bulk_settings.resolved_root = Some(resolved_root);
                    self.bulk_settings.scanned_queue = queue;
                    self.bulk_settings.per_class_counts = counts;
                    self.bulk_settings.scan_error = None;
                }
                Err(err) => {
                    self.bulk_settings.resolved_root = None;
                    self.bulk_settings.scanned_queue.clear();
                    self.bulk_settings.per_class_counts = [0; NUM_CLASSES];
                    self.bulk_settings.scan_error = Some(err);
                }
            }
        }
    }

    fn launch_bulk_from_settings(&mut self) {
        let Some(root) = self.bulk_settings.resolved_root.clone() else {
            return;
        };
        if self.bulk_settings.scanned_queue.is_empty() {
            return;
        }
        let target_k = self.bulk_settings.batch_target_per_class.max(3);
        let queue = self.bulk_settings.scanned_queue.clone();
        let total = queue.len();

        self.training_buffer_x.clear();
        self.training_buffer_conv_tail.clear();
        self.training_buffer_feat.clear();
        self.training_buffer_y.clear();
        self.training_buffer_wrong.clear();
        self.class_counts = [0; NUM_CLASSES];
        self.undo_count = 0;

        self.training_mode = true;
        self.bulk_settings.open = false;

        self.bulk = Some(BulkTrainState {
            root_folder: root.to_string_lossy().to_string(),
            queue,
            current_idx: 0,
            phase: BulkPhase::LoadNext,
            paused: false,
            speed: self.bulk_settings.speed,
            batch_target_per_class: target_k,
            auto_update_balanced: self.bulk_settings.auto_update_balanced,
            train_leftover_at_end: self.bulk_settings.train_leftover_at_end,
            fine_tune_last_conv: self.bulk_settings.fine_tune_last_conv,

            checked_count: 0,
            correct_count: 0,
            per_class_checked: [0; NUM_CLASSES],
            per_class_correct: [0; NUM_CLASSES],
            updates_done: 0,

            stage_checked: 0,
            stage_correct: 0,
            stage_started_elapsed: 0.0,
            stage_reports: Vec::new(),

            started_at: Instant::now(),
            paused_accumulated: Duration::ZERO,
            pause_started_at: None,
            item_started_elapsed: 0.0,
            ema_secs_per_item: None,

            last_pred_idx: None,
            last_pred_conf: 0.0,
            last_true_idx: None,
            last_file_label: String::new(),
            highlighted_btn: None,
        });

        self.status_text = format!(
            "Status: Auto Bulk Train dimulai ({} foto, target {} iterasi/kelas) | Training: ON",
            total, target_k
        );
        self.status_color = PURPLE_ACCENT;
    }

    fn browse_rcnn_file(&mut self) {
        if let Some(path) = FileDialog::new()
            .set_title("Pilih File Model Pure Rust (.rcnn)")
            .add_filter("Rust CNN Model", &["rcnn"])
            .pick_file()
        {
            match std::fs::read(&path).and_then(|b| {
                RcnnModel::from_bytes(&b)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
            }) {
                Ok(m) => {
                    self.model_source_label = path.to_string_lossy().to_string();
                    self.using_updated_weights = false;
                    self.replay_buffer.clear();
                    self.adam_state = PersistentAdamState::default();
                    self.status_text = format!(
                        "Status: Model dimuat dari '{}' ({} layer)",
                        path.display(),
                        m.header.layers.len()
                    );
                    self.status_color = EMERALD;
                    self.model = Some(m);
                }
                Err(e) => {
                    self.status_text = format!("Status: Gagal memuat .rcnn: {}", e);
                    self.status_color = Color32::from_rgb(255, 102, 102);
                }
            }
        }
    }

    fn restore_embedded_model(&mut self) {
        for p in find_updated_model_paths() {
            if p.exists() {
                let _ = std::fs::remove_file(&p);
            }
        }
        if let Ok(m) = RcnnModel::from_bytes(EMBEDDED_RCNN_BYTES) {
            self.model = Some(m);
            self.using_updated_weights = false;
            self.replay_buffer.clear();
            self.adam_state = PersistentAdamState::default();
            self.model_source_label = "Tertanam di dalam .exe (Built-in)".to_string();
            self.status_text = "Status: Bobot model dikembalikan ke versi awal tertanam.".to_string();
            self.status_color = EMERALD;
        }
    }

    fn reset_canvas(&mut self, keep_status: bool) {
        self.processed_img = None;
        self.preview_tex = None;
        self.inference = None;
        self.inference_textures = None;
        self.last_head_features = None;
        self.last_conv_tail_input = None;
        self.last_pred_idx = None;
        self.anim.progress = 0.0;
        self.anim.is_playing = false;
        self.anim.selected_step = None;
        self.anim.auto_follow = true;
        if !keep_status {
            self.status_text = "Status: Kanvas dibersihkan.".to_string();
            self.status_color = Color32::WHITE;
        }
    }

    fn target_iterations(&self) -> usize {
        let base = self
            .bulk
            .as_ref()
            .map(|b| b.batch_target_per_class.max(3))
            .unwrap_or(3);
        self.class_counts.iter().copied().max().unwrap_or(0).max(base)
    }

    fn all_classes_balanced(&self) -> bool {
        let target = self.target_iterations();
        self.class_counts.iter().all(|&c| c >= target)
    }

    fn add_to_memory_internal(&mut self, class_idx: usize, reset_ui: bool) {
        let Some(img) = &self.processed_img else {
            self.status_text =
                "Status: Gagal! Masukkan gambar terlebih dahulu sebelum validasi.".to_string();
            self.status_color = Color32::from_rgb(255, 102, 102);
            return;
        };

        let is_wrong = self.last_pred_idx.map(|p| p != class_idx).unwrap_or(false);

        self.training_buffer_x.push(img.tensor_bgr_f32.clone());
        self.training_buffer_conv_tail
            .push(self.last_conv_tail_input.clone());
        self.training_buffer_feat.push(self.last_head_features.clone());
        self.training_buffer_y.push(class_idx);
        self.training_buffer_wrong.push(is_wrong);
        self.class_counts[class_idx] += 1;
        self.undo_count = (self.undo_count + 1).min(2);

        let total_data = self.training_buffer_x.len();
        self.status_text = format!(
            "Status: Kelas '{}' ditambahkan ke memori latih. (Total antrean: {})",
            DISPLAY_NAMES[class_idx], total_data
        );
        self.status_color = BLUE_SOFT;
        if reset_ui {
            self.reset_canvas(true);
        }
    }

    fn add_to_memory(&mut self, class_idx: usize) {
        self.add_to_memory_internal(class_idx, true);
    }

    fn undo_action(&mut self) {
        if self.undo_count > 0 && !self.training_buffer_x.is_empty() {
            self.undo_count -= 1;
            if let Some(label_removed) = self.training_buffer_y.pop() {
                self.training_buffer_x.pop();
                self.training_buffer_conv_tail.pop();
                self.training_buffer_feat.pop();
                self.training_buffer_wrong.pop();
                self.class_counts[label_removed] =
                    self.class_counts[label_removed].saturating_sub(1);
                self.status_text = format!(
                    "Status: Undo berhasil (Kelas '{}' dihapus dari antrean).",
                    DISPLAY_NAMES[label_removed]
                );
                self.status_color = Color32::from_rgb(255, 152, 0);
            }
        }
    }

    fn trigger_update_model(&mut self, ctx: &egui::Context) {
        if self.training_buffer_x.is_empty() || self.is_updating_model {
            return;
        }
        let Some(mut model_clone) = self.model.clone() else {
            return;
        };

        let samples_x = self.training_buffer_x.clone();
        let cached_conv_tails = self.training_buffer_conv_tail.clone();
        let cached_feats = self.training_buffer_feat.clone();
        let labels_y = self.training_buffer_y.clone();
        let was_wrong = self.training_buffer_wrong.clone();
        let mut replay_clone = self.replay_buffer.clone();
        let mut adam_clone = self.adam_state.clone();
        let fine_tune_last_conv = self
            .bulk
            .as_ref()
            .map(|b| b.fine_tune_last_conv)
            .unwrap_or(self.bulk_settings.fine_tune_last_conv);

        self.is_updating_model = true;
        self.status_text = if fine_tune_last_conv {
            "Status: Melatih ulang (Conv2D Akhir + Dense + Replay + Adam Persisten)...".to_string()
        } else {
            "Status: Melatih ulang (Dense + Replay + Adam Persisten)...".to_string()
        };
        self.status_color = AMBER;

        let (tx, rx) = mpsc::channel();
        self.bg_rx = Some(rx);
        let ctx_clone = ctx.clone();

        thread::spawn(move || {
            let res = model_clone
                .fine_tune_advanced(
                    &samples_x,
                    &cached_conv_tails,
                    &cached_feats,
                    &labels_y,
                    &was_wrong,
                    &mut replay_clone,
                    &mut adam_clone,
                    fine_tune_last_conv,
                )
                .and_then(|_| {
                    let candidates = find_updated_model_paths();
                    let mut last_err = String::from("Tidak ada lokasi penyimpanan valid.");
                    for p in candidates {
                        match model_clone.save_to_file(&p) {
                            Ok(_) => return Ok((model_clone, replay_clone, adam_clone, p)),
                            Err(e) => last_err = e,
                        }
                    }
                    Err(last_err)
                });
            let _ = tx.send(BgMessage::UpdateDone(res));
            ctx_clone.request_repaint();
        });
    }

    fn step_bulk_training(&mut self, ctx: &egui::Context, dt: f32) {
        let Some(ref b) = self.bulk else {
            return;
        };
        if b.paused {
            return;
        }
        let phase = b.phase;
        let current_idx = b.current_idx;
        let bulk_speed = b.speed;
        let auto_update = b.auto_update_balanced;
        let train_leftover = b.train_leftover_at_end;
        let total_len = b.queue.len();

        match phase {
            BulkPhase::LoadNext => {
                if current_idx >= total_len {
                    if train_leftover && !self.training_buffer_x.is_empty() {
                        if let Some(ref mut b_mut) = self.bulk {
                            b_mut.phase = BulkPhase::UpdatingModel;
                        }
                        self.trigger_update_model(ctx);
                    } else {
                        self.finish_bulk_session(false);
                    }
                    return;
                }

                let item = self.bulk.as_ref().unwrap().queue[current_idx].clone();
                match preprocess_image(&item.path) {
                    Ok(proc_img) => {
                        let color_img = egui::ColorImage::from_rgb([150, 150], &proc_img.rgb_150);
                        self.preview_tex = Some(ctx.load_texture(
                            "input_preview_150",
                            color_img,
                            egui::TextureOptions::LINEAR,
                        ));
                        let tensor = proc_img.tensor_bgr_f32.clone();
                        self.processed_img = Some(proc_img);
                        self.last_head_features = None;
                        self.last_conv_tail_input = None;
                        self.last_pred_idx = None;

                        if let Some(ref mut b_mut) = self.bulk {
                            b_mut.last_file_label =
                                format!("{}/{}", item.folder_name, item.file_name);
                            b_mut.last_true_idx = Some(item.class_idx);
                            b_mut.last_pred_idx = None;
                            b_mut.highlighted_btn = None;
                            b_mut.phase = BulkPhase::WaitingPrediction;
                        }
                        self.start_prediction(ctx, tensor);
                    }
                    Err(e) => {
                        self.status_text = format!(
                            "Status: [Bulk] Lewati file rusak '{}': {}",
                            item.file_name, e
                        );
                        self.status_color = AMBER;
                        if let Some(ref mut b_mut) = self.bulk {
                            b_mut.current_idx += 1;
                            if b_mut.current_idx >= b_mut.queue.len() {
                                b_mut.phase = BulkPhase::LoadNext;
                            }
                        }
                    }
                }
            }

            BulkPhase::WaitingPrediction => {}

            BulkPhase::Animating => {
                if self.anim.progress >= 1.0 || !self.anim.is_playing {
                    if let Some(ref mut b_mut) = self.bulk {
                        let target_cls = b_mut.last_true_idx.unwrap_or(0);
                        b_mut.highlighted_btn = Some(target_cls);
                        b_mut.phase = BulkPhase::Validating {
                            timer: 0.0,
                            target_class: target_cls,
                        };
                    }
                }
            }

            BulkPhase::Validating {
                mut timer,
                target_class,
            } => {
                timer += dt;
                let hold_dur = (1.4 / bulk_speed).clamp(0.05, 0.35);
                if timer < hold_dur {
                    if let Some(ref mut b_mut) = self.bulk {
                        b_mut.phase = BulkPhase::Validating {
                            timer,
                            target_class,
                        };
                    }
                } else {
                    self.training_mode = true;
                    self.add_to_memory_internal(target_class, false);

                    if let Some(ref mut b_mut) = self.bulk {
                        let now_el = b_mut.effective_elapsed_secs();
                        let item_dt = (now_el - b_mut.item_started_elapsed).max(0.01);
                        b_mut.ema_secs_per_item = Some(match b_mut.ema_secs_per_item {
                            Some(prev) => prev * 0.75 + item_dt * 0.25,
                            None => item_dt,
                        });
                        b_mut.item_started_elapsed = now_el;
                    }

                    let next_idx = current_idx + 1;
                    let is_last = next_idx >= total_len;
                    let should_update = (auto_update && self.all_classes_balanced())
                        || (is_last && train_leftover && !self.training_buffer_x.is_empty());

                    if should_update {
                        if let Some(ref mut b_mut) = self.bulk {
                            b_mut.highlighted_btn = None;
                            b_mut.phase = BulkPhase::UpdatingModel;
                        }
                        self.trigger_update_model(ctx);
                    } else if is_last {
                        if let Some(ref mut b_mut) = self.bulk {
                            b_mut.highlighted_btn = None;
                            b_mut.current_idx = next_idx;
                        }
                        self.finish_bulk_session(false);
                    } else if let Some(ref mut b_mut) = self.bulk {
                        b_mut.highlighted_btn = None;
                        b_mut.current_idx = next_idx;
                        b_mut.phase = BulkPhase::LoadNext;
                    }
                }
            }

            BulkPhase::UpdatingModel => {}
        }

        ctx.request_repaint();
    }

    fn export_report(&mut self, fmt: &str) {
        let Some(ref rep) = self.last_report else {
            return;
        };
        let default_name = match fmt {
            "csv" => "laporan_auto_bulk.csv",
            "json" => "laporan_auto_bulk.json",
            _ => "laporan_auto_bulk.txt",
        };
        let filter_label = match fmt {
            "csv" => "CSV (Excel)",
            "json" => "JSON",
            _ => "Text File",
        };

        if let Some(path) = FileDialog::new()
            .set_title("Simpan Laporan Auto Bulk Training")
            .set_file_name(default_name)
            .add_filter(filter_label, &[fmt])
            .save_file()
        {
            let content_res = match fmt {
                "csv" => Ok(format_report_csv(rep)),
                "json" => serde_json::to_string_pretty(rep).map_err(|e| e.to_string()),
                _ => Ok(format_report_txt(rep)),
            };
            match content_res.and_then(|text| std::fs::write(&path, text).map_err(|e| e.to_string()))
            {
                Ok(_) => {
                    self.export_status_msg = Some((
                        format!("Berhasil diekspor ke: {}", path.display()),
                        EMERALD,
                    ));
                }
                Err(e) => {
                    self.export_status_msg =
                        Some((format!("Gagal ekspor laporan: {}", e), CORAL));
                }
            }
        }
    }

    fn handle_shortcuts_and_drops(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if let Some(first) = dropped.first() {
            if let Some(path) = &first.path {
                self.load_and_process_image(ctx, path);
            }
        }

        if !ctx.wants_keyboard_input() && self.bulk.is_none() && !self.bulk_settings.open {
            if self.training_mode {
                let keys = [
                    egui::Key::Num1,
                    egui::Key::Num2,
                    egui::Key::Num3,
                    egui::Key::Num4,
                    egui::Key::Num5,
                    egui::Key::Num6,
                ];
                for (idx, k) in keys.iter().enumerate() {
                    if ctx.input(|i| i.key_pressed(*k)) {
                        self.add_to_memory(idx);
                    }
                }
            }
            if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Z)) {
                self.undo_action();
            }
        }
    }

    fn step_animation(&mut self, ctx: &egui::Context) -> f32 {
        let dt = ctx.input(|i| i.stable_dt).min(0.05);
        let active_speed = match &self.bulk {
            Some(b) if !b.paused => b.speed,
            Some(_) => 0.0,
            None => self.anim.speed,
        };

        if self.inference.is_some() {
            self.anim.idle_time += dt * active_speed.max(0.5);
            if self.anim.is_playing && active_speed > 0.0 {
                self.anim.progress += (dt / 7.5) * active_speed;
                if self.anim.progress >= 1.0 {
                    self.anim.progress = 1.0;
                    self.anim.is_playing = false;
                }
            }
            ctx.request_repaint();
        } else if self.is_predicting || self.is_updating_model || self.bulk.is_some() {
            ctx.request_repaint();
        }
        dt
    }
}

impl eframe::App for IntelSceneApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_background(ctx);
        self.handle_shortcuts_and_drops(ctx);
        let dt = self.step_animation(ctx);
        self.step_bulk_training(ctx, dt);

        let file_hovered = ctx.input(|i| !i.raw.hovered_files.is_empty());
        let bulk_active = self.bulk.is_some();

        // --- HEADER ---
        egui::TopBottomPanel::top("header_bar").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("INTEL SCENE CNN")
                        .size(16.0)
                        .strong()
                        .color(CYAN),
                );
                ui.label(
                    RichText::new("100% Pure Rust Standalone Visualizer")
                        .size(13.0)
                        .color(Color32::from_rgb(185, 200, 220)),
                );

                ui.separator();

                ui.label(
                    RichText::new(if self.model.is_some() {
                        "[OK] Pure Rust Ready"
                    } else {
                        "[!] Model Kosong"
                    })
                    .strong()
                    .color(if self.model.is_some() {
                        EMERALD
                    } else {
                        Color32::from_rgb(255, 102, 102)
                    }),
                );

                ui.add_enabled_ui(!bulk_active, |ui| {
                    if ui.button("Muat .rcnn").clicked() {
                        self.browse_rcnn_file();
                    }
                    if self.using_updated_weights && ui.button("Reset Bobot Awal").clicked() {
                        self.restore_embedded_model();
                    }
                });

                if self.model.is_some() && ui.button("Info Layer").clicked() {
                    self.show_arch_modal = !self.show_arch_modal;
                }

                ui.separator();

                if let Some(ref mut b) = self.bulk {
                    let p_lbl = if b.paused {
                        "Lanjut Bulk"
                    } else {
                        "Pause Bulk"
                    };
                    if ui
                        .add(
                            egui::Button::new(RichText::new(p_lbl).color(Color32::WHITE))
                                .fill(AMBER),
                        )
                        .clicked()
                    {
                        b.toggle_pause();
                    }
                    if ui
                        .add(
                            egui::Button::new(RichText::new("Stop Bulk").color(Color32::WHITE))
                                .fill(Color32::from_rgb(198, 40, 40)),
                        )
                        .clicked()
                    {
                        self.finish_bulk_session(true);
                    }
                } else {
                    if ui
                        .add_enabled(
                            self.model.is_some() && !self.is_predicting && !self.is_updating_model,
                            egui::Button::new(
                                RichText::new("Auto Bulk Train (seg_test)")
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(PURPLE_ACCENT),
                        )
                        .clicked()
                    {
                        self.open_bulk_settings_modal();
                    }
                    if self.last_report.is_some() && ui.button("Laporan Bulk Terakhir").clicked() {
                        self.show_report_modal = true;
                    }
                }

                ui.separator();

                ui.add_enabled_ui(self.inference.is_some() && !bulk_active, |ui| {
                    if ui.button("Putar Ulang").clicked() {
                        self.anim.progress = 0.0;
                        self.anim.is_playing = true;
                        self.anim.auto_follow = true;
                        self.anim.selected_step = None;
                    }
                    let play_label = if self.anim.is_playing { "Pause" } else { "Lanjut" };
                    if ui.button(play_label).clicked() {
                        if self.anim.progress >= 0.999 {
                            self.anim.progress = 0.0;
                        }
                        self.anim.is_playing = !self.anim.is_playing;
                    }

                    ui.label("Kecepatan:");
                    for &spd in &[0.5f32, 1.0, 2.0, 3.0] {
                        let selected = (self.anim.speed - spd).abs() < 0.05;
                        if ui.selectable_label(selected, format!("{}x", spd)).clicked() {
                            self.anim.speed = spd;
                        }
                    }

                    ui.label("Timeline:");
                    let slider = egui::Slider::new(&mut self.anim.progress, 0.0..=1.0)
                        .show_value(false)
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0));
                    if ui.add_sized([110.0, 18.0], slider).changed() {
                        self.anim.is_playing = false;
                    }
                    ui.label(format!("{:.0}%", self.anim.progress * 100.0));
                });
            });
            ui.add_space(4.0);
        });

        // --- STATUS BAR ---
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                if self.is_predicting || self.is_updating_model {
                    ui.spinner();
                }
                ui.label(
                    RichText::new(&self.status_text)
                        .italics()
                        .size(11.5)
                        .color(self.status_color),
                );
            });
            ui.add_space(3.0);
        });

        // --- PANEL KIRI ---
        let highlighted_btn = self.bulk.as_ref().and_then(|b| b.highlighted_btn);

        egui::SidePanel::left("left_panel")
            .default_width(335.0)
            .min_width(305.0)
            .max_width(400.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_space(6.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new("Drag & Drop Gambar (atau Klik Kotak)")
                                .strong()
                                .size(12.5),
                        );
                        ui.add_space(4.0);
                        if draw_input_preview(
                            ui,
                            self.processed_img.as_ref(),
                            self.preview_tex.as_ref(),
                            self.inference.as_ref(),
                            &self.anim,
                            file_hovered,
                        ) && !bulk_active
                        {
                            self.browse_image(ctx);
                        }
                    });

                    let info_txt = if let Some(img) = &self.processed_img {
                        format!(
                            "Resolusi Asli: {}x{} px -> Center Crop: 150x150 px",
                            img.orig_w, img.orig_h
                        )
                    } else {
                        "Resolusi Asli: - | Diproses: 150 x 150 px (Center Crop)".to_string()
                    };
                    ui.add_space(4.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new(info_txt)
                                .size(10.5)
                                .color(Color32::from_rgb(175, 188, 208)),
                        );
                    });

                    ui.add_space(6.0);

                    egui::Frame::none()
                        .fill(Color32::from_rgb(30, 36, 48))
                        .stroke(mk_stroke(1.0, BORDER_DIM))
                        .rounding(Rounding::same(8.0))
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new("HASIL PREDIKSI MODEL:")
                                        .size(10.0)
                                        .strong()
                                        .color(Color32::from_rgb(160, 175, 195)),
                                );
                                let pred_str = if let Some(res) = &self.inference {
                                    if self.anim.progress < 0.88 {
                                        "Memproses Layer CNN & Neural...".to_string()
                                    } else {
                                        let (best_i, &best_p) = res
                                            .predictions
                                            .iter()
                                            .enumerate()
                                            .max_by(|a, b| {
                                                a.1.partial_cmp(b.1)
                                                    .unwrap_or(std::cmp::Ordering::Equal)
                                            })
                                            .unwrap_or((0, &0.0));
                                        format!(
                                            "{}  ({:.2}%)",
                                            DISPLAY_NAMES[best_i].to_uppercase(),
                                            best_p * 100.0
                                        )
                                    }
                                } else {
                                    "Belum Ada Gambar".to_string()
                                };
                                ui.label(
                                    RichText::new(pred_str)
                                        .size(17.0)
                                        .strong()
                                        .color(EMERALD),
                                );
                            });
                        });

                    ui.add_space(6.0);

                    let out_range = self
                        .inference
                        .as_ref()
                        .map(|r| {
                            TimelineSlices::compute(&r.cnn_steps, r.dense_layers.len())
                                .output_range
                        })
                        .unwrap_or((0.9, 1.0));
                    draw_probability_chart(
                        ui,
                        self.inference.as_ref().map(|r| &r.predictions),
                        self.anim.progress,
                        out_range,
                    );

                    ui.add_space(8.0);

                    ui.columns(2, |cols| {
                        if cols[0]
                            .add_enabled(
                                !bulk_active,
                                egui::Button::new(
                                    RichText::new("Pilih Gambar").color(Color32::WHITE),
                                )
                                .fill(Color32::from_rgb(0, 121, 107))
                                .min_size(egui::vec2(cols[0].available_width(), 28.0)),
                            )
                            .clicked()
                        {
                            self.browse_image(ctx);
                        }
                        if cols[1]
                            .add_enabled(
                                !bulk_active,
                                egui::Button::new(
                                    RichText::new("Reset Kanvas").color(Color32::WHITE),
                                )
                                .fill(Color32::from_rgb(198, 40, 40))
                                .min_size(egui::vec2(cols[1].available_width(), 28.0)),
                            )
                            .clicked()
                        {
                            self.reset_canvas(false);
                        }
                    });
                    ui.add_space(4.0);
                    ui.columns(2, |cols| {
                        let train_col = if self.training_mode {
                            Color32::from_rgb(245, 124, 0)
                        } else {
                            Color32::from_rgb(80, 88, 100)
                        };
                        let train_lbl = if self.training_mode {
                            "Training: ON"
                        } else {
                            "Training: OFF"
                        };
                        if cols[0]
                            .add_enabled(
                                !bulk_active,
                                egui::Button::new(RichText::new(train_lbl).color(Color32::WHITE))
                                    .fill(train_col)
                                    .min_size(egui::vec2(cols[0].available_width(), 28.0)),
                            )
                            .clicked()
                        {
                            self.training_mode = !self.training_mode;
                            self.status_text = if self.training_mode {
                                "Status: Mode Training AKTIF. Pilih label koreksi [1-6] untuk gambar ini!"
                                    .to_string()
                            } else {
                                "Status: Mode Training DINONAKTIFKAN.".to_string()
                            };
                            self.status_color = if self.training_mode {
                                AMBER
                            } else {
                                Color32::WHITE
                            };
                        }

                        let can_update = !bulk_active
                            && self.all_classes_balanced()
                            && self.model.is_some()
                            && !self.is_updating_model
                            && !self.training_buffer_x.is_empty();
                        let update_col = if matches!(
                            self.bulk.as_ref().map(|b| b.phase),
                            Some(BulkPhase::UpdatingModel)
                        ) {
                            GOLD
                        } else {
                            Color32::from_rgb(25, 118, 210)
                        };
                        if cols[1]
                            .add_enabled(
                                can_update,
                                egui::Button::new(
                                    RichText::new("Update Model").color(Color32::WHITE),
                                )
                                .fill(update_col)
                                .min_size(egui::vec2(cols[1].available_width(), 28.0)),
                            )
                            .clicked()
                        {
                            self.trigger_update_model(ctx);
                        }
                    });

                    ui.add_space(8.0);
                    ui.label(
                        RichText::new("Koreksi / Validasi ke Memori Latih (Tombol 1-6):")
                            .size(10.5)
                            .color(Color32::from_rgb(175, 188, 208)),
                    );
                    ui.add_space(4.0);

                    for row in 0..2 {
                        ui.columns(3, |cols| {
                            for col in 0..3 {
                                let idx = row * 3 + col;
                                let is_auto_pressed = highlighted_btn == Some(idx);
                                let bg_col = if is_auto_pressed {
                                    Color32::from_rgb(245, 158, 11)
                                } else {
                                    Color32::from_rgb(60, 68, 84)
                                };
                                let mut btn = egui::Button::new(
                                    RichText::new(format!("[{}] {}", idx + 1, DISPLAY_NAMES[idx]))
                                        .size(10.5)
                                        .strong()
                                        .color(if is_auto_pressed {
                                            Color32::BLACK
                                        } else {
                                            Color32::WHITE
                                        }),
                                )
                                .fill(bg_col)
                                .min_size(egui::vec2(cols[col].available_width(), 26.0));
                                if is_auto_pressed {
                                    btn = btn.stroke(mk_stroke(2.0, GOLD));
                                }
                                if cols[col]
                                    .add_enabled(self.training_mode && !bulk_active, btn)
                                    .clicked()
                                {
                                    self.add_to_memory(idx);
                                }
                            }
                        });
                        ui.add_space(3.0);
                    }

                    ui.vertical_centered(|ui| {
                        let undo_btn = egui::Button::new(
                            RichText::new(format!("Undo ({}) [Ctrl+Z]", self.undo_count))
                                .size(11.0)
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(185, 45, 45))
                        .min_size(egui::vec2(180.0, 26.0));
                        if ui
                            .add_enabled(
                                !bulk_active
                                    && self.undo_count > 0
                                    && !self.training_buffer_x.is_empty(),
                                undo_btn,
                            )
                            .clicked()
                        {
                            self.undo_action();
                        }
                    });

                    ui.add_space(6.0);

                    let target = self.target_iterations();
                    let balanced = self.all_classes_balanced();
                    ui.vertical_centered(|ui| {
                        let rule_txt = if balanced {
                            format!(
                                "Syarat Terpenuhi! Model siap diperbarui. (Target: {} iterasi/kelas)",
                                target
                            )
                        } else {
                            format!(
                                "Syarat Update: Semua kelas harus persis mencapai {} iterasi.",
                                target
                            )
                        };
                        ui.label(
                            RichText::new(rule_txt)
                                .size(10.5)
                                .strong()
                                .color(if balanced {
                                    EMERALD
                                } else {
                                    Color32::from_rgb(255, 102, 102)
                                }),
                        );
                    });

                    let recent_1 = self.training_buffer_y.last().copied();
                    let recent_2 = if self.training_buffer_y.len() >= 2 {
                        Some(self.training_buffer_y[self.training_buffer_y.len() - 2])
                    } else {
                        None
                    };

                    ui.add_space(4.0);
                    for row in 0..2 {
                        ui.columns(3, |cols| {
                            for col in 0..3 {
                                let idx = row * 3 + col;
                                let cnt = self.class_counts[idx];
                                let fg = if cnt == target {
                                    EMERALD
                                } else if Some(idx) == recent_1 {
                                    Color32::from_rgb(255, 235, 59)
                                } else if Some(idx) == recent_2 {
                                    Color32::from_rgb(255, 152, 0)
                                } else {
                                    Color32::from_rgb(255, 102, 102)
                                };
                                egui::Frame::none()
                                    .fill(Color32::from_rgb(38, 44, 56))
                                    .stroke(mk_stroke(1.0, Color32::from_rgb(65, 78, 100)))
                                    .rounding(Rounding::same(4.0))
                                    .inner_margin(4.0)
                                    .show(&mut cols[col], |ui| {
                                        ui.vertical_centered(|ui| {
                                            ui.label(
                                                RichText::new(format!(
                                                    "{}: {}",
                                                    DISPLAY_NAMES[idx], cnt
                                                ))
                                                .size(10.0)
                                                .strong()
                                                .color(fg),
                                            );
                                        });
                                    });
                            }
                        });
                        ui.add_space(3.0);
                    }
                    ui.add_space(8.0);
                });
            });

        // --- PANEL KANAN: STRIP BULK TRAIN + PIPELINE CNN + MIKROSKOP + NN ---
        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(ref mut b) = self.bulk {
                let elapsed_s = b.effective_elapsed_secs();
                let eta_s = b.eta_secs();

                egui::Frame::none()
                    .fill(Color32::from_rgb(30, 26, 48))
                    .stroke(mk_stroke(1.4, PURPLE_ACCENT))
                    .rounding(Rounding::same(8.0))
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("AUTO BULK TRAIN")
                                    .strong()
                                    .color(Color32::from_rgb(196, 181, 253)),
                            );
                            ui.label(
                                RichText::new(format!("(Target: {} iter/kelas)", b.batch_target_per_class))
                                    .size(10.5)
                                    .color(CYAN),
                            );
                            ui.separator();

                            let total = b.queue.len().max(1);
                            let done_num = (b.current_idx + 1).min(total);
                            let frac = b.checked_count as f32 / total as f32;
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .desired_width(165.0)
                                    .text(format!("Foto {} / {} ({:.1}%)", done_num, total, frac * 100.0)),
                            );

                            let wrong = b.checked_count.saturating_sub(b.correct_count);
                            let acc = if b.checked_count > 0 {
                                (b.correct_count as f32 / b.checked_count as f32) * 100.0
                            } else {
                                0.0
                            };
                            ui.label(
                                RichText::new(format!(
                                    "Benar: {} | Salah: {} ({:.1}%) | Tahap Update: {}x",
                                    b.correct_count, wrong, acc, b.updates_done
                                ))
                                .strong()
                                .color(EMERALD),
                            );
                        });

                        ui.add_space(3.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!("Waktu Berjalan: {}", format_duration_hms(elapsed_s)))
                                    .strong()
                                    .color(GOLD),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "| Estimasi Selesai (ETA): ~{}",
                                    format_duration_hms(eta_s)
                                ))
                                .strong()
                                .color(CYAN),
                            );

                            ui.separator();
                            ui.label("Speed:");
                            ui.add_sized(
                                [90.0, 18.0],
                                egui::Slider::new(&mut b.speed, 2.0..=40.0)
                                    .custom_formatter(|v, _| format!("{:.0}x", v)),
                            );
                            ui.checkbox(&mut b.auto_update_balanced, "Auto-Update");

                            ui.separator();
                            ui.label(
                                RichText::new(format!("File: {}", b.last_file_label))
                                    .size(10.5)
                                    .color(Color32::from_rgb(200, 215, 235)),
                            );
                            if let (Some(pred_i), Some(true_i)) = (b.last_pred_idx, b.last_true_idx) {
                                let is_ok = pred_i == true_i;
                                let verdict = if is_ok {
                                    format!(
                                        "Prediksi: {} ({:.1}%) == {} [COCOK]",
                                        DISPLAY_NAMES[pred_i],
                                        b.last_pred_conf * 100.0,
                                        DISPLAY_NAMES[true_i]
                                    )
                                } else {
                                    format!(
                                        "Prediksi: {} ({:.1}%) != {} [KOREKSI]",
                                        DISPLAY_NAMES[pred_i],
                                        b.last_pred_conf * 100.0,
                                        DISPLAY_NAMES[true_i]
                                    )
                                };
                                ui.label(
                                    RichText::new(verdict)
                                        .strong()
                                        .size(11.0)
                                        .color(if is_ok { EMERALD } else { AMBER }),
                                );
                            }
                        });
                    });
                ui.add_space(6.0);
            }

            draw_cnn_pipeline(
                ui,
                self.processed_img.as_ref(),
                self.preview_tex.as_ref(),
                self.inference.as_ref(),
                self.inference_textures.as_ref(),
                &mut self.anim,
            );
            ui.add_space(6.0);
            draw_microscope_panel(
                ui,
                self.inference.as_ref(),
                self.inference_textures.as_ref(),
                &mut self.anim,
            );
            ui.add_space(6.0);
            draw_neural_network_panel(ui, self.inference.as_ref(), &self.anim);
        });

        // --- MODAL PENGATURAN AUTO BULK ---
        if self.bulk_settings.open {
            let mut open = true;
            let mut should_pick_folder = false;
            let mut should_start = false;

            egui::Window::new("Pengaturan Auto Bulk Training (seg_test)")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .default_width(510.0)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(
                        RichText::new("1. Pilih Folder Dataset seg_test:")
                            .strong()
                            .color(CYAN),
                    );
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui.button("Pilih Folder seg_test...").clicked() {
                            should_pick_folder = true;
                        }
                        let path_txt = self
                            .bulk_settings
                            .resolved_root
                            .as_ref()
                            .map(|p| p.to_string_lossy().to_string())
                            .unwrap_or_else(|| "Belum ada folder dipilih".to_string());
                        ui.label(
                            RichText::new(path_txt)
                                .size(11.0)
                                .color(Color32::from_rgb(190, 205, 225)),
                        );
                    });

                    if let Some(ref err) = self.bulk_settings.scan_error {
                        ui.add_space(4.0);
                        ui.label(RichText::new(err).color(Color32::from_rgb(255, 102, 102)));
                    } else if !self.bulk_settings.scanned_queue.is_empty() {
                        ui.add_space(4.0);
                        let mut summary_parts = Vec::new();
                        for i in 0..NUM_CLASSES {
                            summary_parts.push(format!(
                                "{}: {}",
                                DISPLAY_NAMES[i], self.bulk_settings.per_class_counts[i]
                            ));
                        }
                        ui.label(
                            RichText::new(format!(
                                "Ditemukan {} foto ({})",
                                self.bulk_settings.scanned_queue.len(),
                                summary_parts.join(" | ")
                            ))
                            .size(10.5)
                            .color(EMERALD),
                        );
                    }

                    ui.separator();
                    ui.label(
                        RichText::new("2. Jumlah Iterasi Kustom per Kelas sebelum Update Model:")
                            .strong()
                            .color(CYAN),
                    );
                    ui.label(
                        RichText::new(
                            "Minimal 3 iterasi per kelas, maksimal bebas. Setiap kelas mencapai angka ini, tombol Update Model otomatis dijalankan & dicatat sebagai 1 Tahap Test.",
                        )
                        .size(10.5)
                        .color(Color32::from_rgb(170, 185, 205)),
                    );
                    ui.add_space(4.0);

                    ui.horizontal(|ui| {
                        ui.label("Iterasi / kelas:");
                        let resp = ui.add_sized(
                            [90.0, 22.0],
                            egui::TextEdit::singleline(&mut self.bulk_settings.iter_input_str),
                        );
                        if resp.changed() {
                            if let Ok(val) = self.bulk_settings.iter_input_str.trim().parse::<usize>()
                            {
                                self.bulk_settings.batch_target_per_class = val.max(3);
                            }
                        }
                        if ui.button("-").clicked() {
                            let cur = self.bulk_settings.batch_target_per_class.saturating_sub(1).max(3);
                            self.bulk_settings.batch_target_per_class = cur;
                            self.bulk_settings.iter_input_str = cur.to_string();
                        }
                        if ui.button("+").clicked() {
                            let cur = self.bulk_settings.batch_target_per_class + 1;
                            self.bulk_settings.batch_target_per_class = cur;
                            self.bulk_settings.iter_input_str = cur.to_string();
                        }
                        ui.label("Cepat:");
                        for &preset in &[3usize, 5, 10, 25, 50, 100] {
                            if ui
                                .selectable_label(
                                    self.bulk_settings.batch_target_per_class == preset,
                                    format!("{}", preset),
                                )
                                .clicked()
                            {
                                self.bulk_settings.batch_target_per_class = preset;
                                self.bulk_settings.iter_input_str = preset.to_string();
                            }
                        }
                    });

                    let parsed_valid = self
                        .bulk_settings
                        .iter_input_str
                        .trim()
                        .parse::<usize>()
                        .ok()
                        .filter(|&v| v >= 3);
                    if parsed_valid.is_none() {
                        ui.label(
                            RichText::new("Masukkan angka bulat >= 3 (nilai dipakai saat ini minimal 3).")
                                .size(10.0)
                                .color(AMBER),
                        );
                    }

                    let k = self.bulk_settings.batch_target_per_class;
                    let total_q = self.bulk_settings.scanned_queue.len();
                    let min_cls = *self
                        .bulk_settings
                        .per_class_counts
                        .iter()
                        .filter(|&&c| c > 0)
                        .min()
                        .unwrap_or(&0);
                    let est_stages = if min_cls > 0 {
                        (min_cls / k) + usize::from(self.bulk_settings.train_leftover_at_end)
                    } else if total_q > 0 {
                        (total_q / (k * NUM_CLASSES).max(1)).max(1)
                    } else {
                        0
                    };

                    ui.label(
                        RichText::new(format!(
                            "Ringkasan Siklus: {} iterasi/kelas = {} foto per Update Model (~{} tahap training)",
                            k,
                            k * NUM_CLASSES,
                            est_stages
                        ))
                        .size(10.5)
                        .color(GOLD),
                    );

                    ui.separator();
                    ui.label(
                        RichText::new("3. Kecepatan Animasi & Metode Update:")
                            .strong()
                            .color(CYAN),
                    );
                    ui.horizontal(|ui| {
                        ui.label("Kecepatan Animasi GUI:");
                        ui.add(
                            egui::Slider::new(&mut self.bulk_settings.speed, 2.0..=40.0)
                                .custom_formatter(|v, _| format!("{:.0}x", v)),
                        );
                    });
                    ui.checkbox(
                        &mut self.bulk_settings.auto_update_balanced,
                        format!("Otomatis jalankan Update Model tiap {} iterasi/kelas tercapai", k),
                    );
                    ui.checkbox(
                        &mut self.bulk_settings.train_leftover_at_end,
                        "Latih juga sisa foto di akhir setelah seluruh subfolder selesai",
                    );
                    ui.checkbox(
                        &mut self.bulk_settings.fine_tune_last_conv,
                        "Latih juga Layer Conv2D Terakhir (Replay + Hard-Example + Adam Persisten)",
                    );

                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        let can_start = !self.bulk_settings.scanned_queue.is_empty();
                        if ui
                            .add_enabled(
                                can_start,
                                egui::Button::new(
                                    RichText::new("Mulai Auto Bulk")
                                        .strong()
                                        .color(Color32::WHITE),
                                )
                                .fill(Color32::from_rgb(0, 137, 123))
                                .min_size(vec2(150.0, 30.0)),
                            )
                            .clicked()
                        {
                            should_start = true;
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Batal").color(Color32::WHITE))
                                    .fill(Color32::from_rgb(80, 88, 100))
                                    .min_size(vec2(90.0, 30.0)),
                            )
                            .clicked()
                        {
                            self.bulk_settings.open = false;
                        }
                    });
                });

            if !open {
                self.bulk_settings.open = false;
            }
            if should_pick_folder {
                self.select_bulk_folder_in_modal();
            }
            if should_start {
                self.launch_bulk_from_settings();
            }
        }

        // --- MODAL LAPORAN HASIL AUTO BULK + EKSPOR TXT / CSV / JSON ---
        if self.show_report_modal {
            let mut open = true;
            let mut export_fmt: Option<&'static str> = None;

            if let Some(ref rep) = self.last_report {
                egui::Window::new("Laporan Hasil Auto Bulk Training")
                    .open(&mut open)
                    .collapsible(false)
                    .default_width(660.0)
                    .default_height(520.0)
                    .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                    .show(ctx, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(format!("Status: {}", rep.status)).strong().color(EMERALD));
                            ui.separator();
                            ui.label(RichText::new(format!("Waktu: {}", rep.waktu_dihabiskan_format)).strong().color(GOLD));
                            ui.separator();
                            ui.label(RichText::new(format!("Iterasi Kustom: {}/kelas", rep.iterasi_kustom_per_kelas)).color(CYAN));
                        });
                        ui.label(
                            RichText::new(format!("Folder: {}", rep.folder_sumber))
                                .size(10.5)
                                .color(Color32::from_rgb(175, 190, 210)),
                        );

                        ui.add_space(4.0);
                        egui::Frame::none()
                            .fill(CARD_BG)
                            .stroke(mk_stroke(1.0, BORDER_DIM))
                            .rounding(Rounding::same(6.0))
                            .inner_margin(8.0)
                            .show(ui, |ui| {
                                ui.columns(4, |cols| {
                                    cols[0].vertical_centered(|ui| {
                                        ui.label(RichText::new("Total Diuji").size(10.0).color(Color32::from_rgb(170, 185, 205)));
                                        ui.label(RichText::new(format!("{}", rep.total_uji)).size(16.0).strong().color(CYAN));
                                    });
                                    cols[1].vertical_centered(|ui| {
                                        ui.label(RichText::new("Tebakan Benar").size(10.0).color(Color32::from_rgb(170, 185, 205)));
                                        ui.label(RichText::new(format!("{}", rep.total_benar)).size(16.0).strong().color(EMERALD));
                                    });
                                    cols[2].vertical_centered(|ui| {
                                        ui.label(RichText::new("Tebakan Salah").size(10.0).color(Color32::from_rgb(170, 185, 205)));
                                        ui.label(RichText::new(format!("{}", rep.total_salah)).size(16.0).strong().color(CORAL));
                                    });
                                    cols[3].vertical_centered(|ui| {
                                        ui.label(RichText::new("Keberhasilan").size(10.0).color(Color32::from_rgb(170, 185, 205)));
                                        ui.label(RichText::new(format!("{:.2}% ({}x latih)", rep.akurasi_keseluruhan_persen, rep.total_kali_dilatih)).size(14.5).strong().color(GOLD));
                                    });
                                });
                            });

                        ui.add_space(6.0);
                        draw_stage_trend_chart(ui, &rep.tahapan_tes);
                        ui.add_space(6.0);

                        ui.label(
                            RichText::new(format!(
                                "Detail Tiap Tahap Test ({} data pelatihan):",
                                rep.tahapan_tes.len()
                            ))
                            .strong()
                            .color(CYAN),
                        );

                        egui::ScrollArea::vertical().max_height(190.0).show(ui, |ui| {
                            if rep.tahapan_tes.is_empty() {
                                ui.label("Belum ada tahap Update Model yang selesai pada sesi ini.");
                            } else {
                                egui::Grid::new("stage_report_grid")
                                    .striped(true)
                                    .min_col_width(68.0)
                                    .show(ui, |ui| {
                                        ui.label(RichText::new("Tahap").strong());
                                        ui.label(RichText::new("Diuji").strong());
                                        ui.label(RichText::new("Benar").strong().color(EMERALD));
                                        ui.label(RichText::new("Salah").strong().color(CORAL));
                                        ui.label(RichText::new("Akurasi").strong().color(GOLD));
                                        ui.label(RichText::new("Kumulatif").strong().color(BLUE_SOFT));
                                        ui.label(RichText::new("Durasi").strong());
                                        ui.end_row();

                                        for st in &rep.tahapan_tes {
                                            ui.label(format!("#{}", st.tahap));
                                            ui.label(format!("{}", st.jumlah_uji));
                                            ui.label(RichText::new(format!("{}", st.benar)).color(EMERALD));
                                            ui.label(RichText::new(format!("{}", st.salah)).color(CORAL));
                                            ui.label(RichText::new(format!("{:.2}%", st.akurasi_persen)).color(GOLD));
                                            ui.label(RichText::new(format!("{:.2}%", st.akurasi_kumulatif_persen)).color(BLUE_SOFT));
                                            ui.label(format!("{:.1}s", st.durasi_detik));
                                            ui.end_row();
                                        }
                                    });
                            }
                        });

                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Ekspor Laporan:").strong());
                            if ui.button("Ekspor .TXT").clicked() {
                                export_fmt = Some("txt");
                            }
                            if ui.button("Ekspor .CSV").clicked() {
                                export_fmt = Some("csv");
                            }
                            if ui.button("Ekspor .JSON").clicked() {
                                export_fmt = Some("json");
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button("Tutup").clicked() {
                                    self.show_report_modal = false;
                                }
                            });
                        });

                        if let Some((ref msg, col)) = self.export_status_msg {
                            ui.add_space(3.0);
                            ui.label(RichText::new(msg).size(10.5).color(col));
                        }
                    });
            }

            if !open {
                self.show_report_modal = false;
            }
            if let Some(fmt) = export_fmt {
                self.export_report(fmt);
            }
        }

        // --- MODAL INFO LAYER ---
        if self.show_arch_modal {
            if let Some(m) = &self.model {
                egui::Window::new("Arsitektur Model Pure Rust (.rcnn)")
                    .open(&mut self.show_arch_modal)
                    .default_width(480.0)
                    .show(ctx, |ui| {
                        ui.label(
                            RichText::new(format!("Sumber: {}", self.model_source_label))
                                .size(11.0)
                                .color(Color32::from_rgb(160, 185, 215)),
                        );
                        ui.separator();
                        egui::ScrollArea::vertical().max_height(340.0).show(ui, |ui| {
                            for (idx, l) in m.header.layers.iter().enumerate() {
                                let (name, kind) = l.summary();
                                ui.label(
                                    RichText::new(format!("{:02}. {} [{}]", idx + 1, name, kind))
                                        .font(FontId::monospace(11.0)),
                                );
                            }
                        });
                    });
            }
        }

        // --- MODAL PESAN ---
        if let Some((title, msg)) = self.modal_message.clone() {
            let mut open = true;
            egui::Window::new(title)
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(msg);
                    ui.add_space(8.0);
                    if ui.button("OK").clicked() {
                        self.modal_message = None;
                    }
                });
            if !open {
                self.modal_message = None;
            }
        }
    }
}

fn main() -> eframe::Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1480.0, 920.0])
            .with_min_inner_size([1160.0, 760.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "Klasifikasi Pemandangan Alam (CNN) - Pure Rust Visualizer",
        native_options,
        Box::new(|cc| Ok(Box::new(IntelSceneApp::new(cc)))),
    )
}
