//! Configuration schema with defaults. Every struct rejects unknown keys, so a typo in an option
//! name is an error instead of being silently ignored.

use crate::units::RefPx;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::path::PathBuf;

/// The config file as written (paths not yet resolved).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct RawConfig {
    /// folder with the scans (never written to)
    pub input_dir: Option<PathBuf>,
    /// cache, masks, previews (relative paths: relative to the config file)
    pub work_dir: PathBuf,
    /// restored 16-bit TIFF masters + JPEGs
    pub output_dir: PathBuf,
    /// contact sheets for human/agent review
    pub review_dir: PathBuf,
    /// one JSON per image: parameters, metrics, timings, warnings
    pub manifest_dir: PathBuf,
    /// decisions and adjustments for single pictures, with their history
    pub feedback_dir: PathBuf,
    pub models_dir: PathBuf,
    /// optional folder: verified, read-only copy of every original
    pub originals_backup: Option<PathBuf>,
    pub extensions: Vec<String>,
    pub recursive: bool,
    /// auto | cuda | cuda:N | cpu
    pub device: Device,
    /// parallel image workers for the CPU stages (auto = half the logical cores, max 8)
    pub workers: Workers,
    pub runtime: RuntimeCfg,
    pub steps: Steps,
    /// per-batch / per-image overrides, applied in order
    pub overrides: Vec<Override>,
    pub review: ReviewCfg,
    pub inbox: InboxCfg,
}

impl Default for RawConfig {
    fn default() -> Self {
        Self {
            input_dir: None,
            work_dir: "work".into(),
            output_dir: "output".into(),
            review_dir: "review".into(),
            manifest_dir: "manifest".into(),
            feedback_dir: "feedback".into(),
            models_dir: "models".into(),
            originals_backup: None,
            extensions: [".jpg", ".jpeg", ".tif", ".tiff", ".png"]
                .map(String::from)
                .to_vec(),
            recursive: true,
            device: Device::Auto,
            workers: Workers::Auto,
            runtime: RuntimeCfg::default(),
            steps: Steps::default(),
            overrides: Vec::new(),
            review: ReviewCfg::default(),
            inbox: InboxCfg::default(),
        }
    }
}

/// Compute device for the models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Auto,
    Cpu,
    Cuda(u32),
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Device::Auto => f.write_str("auto"),
            Device::Cpu => f.write_str("cpu"),
            Device::Cuda(0) => f.write_str("cuda"),
            Device::Cuda(n) => write!(f, "cuda:{n}"),
        }
    }
}

impl std::str::FromStr for Device {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Device::Auto),
            "cpu" => Ok(Device::Cpu),
            "cuda" | "gpu" => Ok(Device::Cuda(0)),
            o => o
                .strip_prefix("cuda:")
                .and_then(|n| n.parse().ok())
                .map(Device::Cuda)
                .ok_or_else(|| format!("device must be auto | cpu | cuda | cuda:N, not '{s}'")),
        }
    }
}

impl Serialize for Device {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Device {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// `"auto"` or a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Workers {
    Auto,
    Fixed(usize),
}

impl Workers {
    pub fn resolve(self) -> usize {
        match self {
            Workers::Auto => {
                (std::thread::available_parallelism().map_or(2, |n| n.get()) / 2).clamp(1, 8)
            }
            Workers::Fixed(n) => n.max(1),
        }
    }
}

impl Serialize for Workers {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Workers::Auto => s.serialize_str("auto"),
            Workers::Fixed(n) => s.serialize_u64(*n as u64),
        }
    }
}

impl<'de> Deserialize<'de> for Workers {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum W {
            S(String),
            N(i64),
        }
        match W::deserialize(d)? {
            W::S(s) if s == "auto" => Ok(Workers::Auto),
            W::N(n) if n >= 1 => Ok(Workers::Fixed(n as usize)),
            _ => Err(serde::de::Error::custom(
                "workers must be \"auto\" or a number >= 1",
            )),
        }
    }
}

/// GPU runtime (ONNX Runtime + CUDA/cuDNN/TensorRT libraries).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct RuntimeCfg {
    /// folder with onnxruntime(.dll|.so) and the GPU libraries (default: `runtime/` next to the
    /// executable; `phr runtime download` fills it)
    pub dir: Option<PathBuf>,
    /// use TensorRT when available (about 2x faster denoising; first run builds engines, minutes)
    pub tensorrt: bool,
}

impl Default for RuntimeCfg {
    fn default() -> Self {
        Self {
            dir: None,
            tensorrt: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
#[derive(Default)]
pub struct Steps {
    pub dust: DustParams,
    pub inpaint: InpaintParams,
    pub denoise: DenoiseParams,
    pub border: BorderParams,
    pub color: ColorParams,
    pub faces: FacesParams,
    pub export: ExportParams,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Polarity {
    Dark,
    Bright,
    Both,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct DustParams {
    pub enabled: bool,
    /// pixel parameters below are for a scan of this size; scaled automatically
    pub reference_long_edge: f64,
    /// widest dust speck / hair width that is detected (two scales: /3 and full)
    pub max_spot_px: RefPx,
    /// longest hair/scratch accepted as one defect
    pub max_length_px: RefPx,
    pub min_area_px: RefPx,
    /// dark | bright | both. On a slide (a positive) dust blocks light and scans dark; bright
    /// candidates were nearly always highlights (blossoms, lamps, reflections, jewellery), so
    /// bright is only worth it for slides with scratched emulsion
    pub polarity: Polarity,
    /// detection threshold in robust noise sigmas
    pub k_sigma_dark: f64,
    pub k_sigma_bright: f64,
    /// absolute minimum contrast (0..1) for a defect
    pub min_contrast: f64,
    /// the same on a burnt-out background, where single grains look like specks
    pub min_contrast_white: f64,
    /// isolation: spot contrast / mean residual of its surroundings
    pub texture_ratio: f64,
    /// sparsity: max share of strong structure around a spot (lettering, foliage)
    pub max_neighbour_frac: f64,
    /// dark defects must keep the background hue (1 = off)
    pub max_chroma_shift: f64,
    /// dark defects on a bright background must not be redder than it by more than this share of
    /// red against green, as twigs, blossoms and skin are. Dust labelled on real slides stayed
    /// below 0.05 (a large value = off)
    pub max_red_shift: f64,
    /// flatness: background variation under the spot must stay below contrast x this
    pub edge_ratio: f64,
    /// sharpness: widest edge transition (contrast / steepest gradient) of a defect, relative to
    /// the sharpest candidates of the same image; dust lies sharp on the film, soft image content
    /// (grain clumps, twigs, foliage) has wider edges (0 = off)
    pub max_edge_width_ratio: f64,
    /// sharpness limit (edge width) for images with too few candidates to be their own reference:
    /// dark scenes, where dust hardly shows. Their dust measured 10-14 px at a 13644 px long edge
    /// (= 4.4-6.2 here), soft image content 15 px and more (0 = no sharpness filter there)
    pub edge_width_fallback_px: RefPx,
    /// sharpness limit for every image, on top of the relative one (0 = off). Set it per box when
    /// the sharpness of the scanner is known: in one labelled batch dust mostly measured 5-10 px
    /// (= 2.2-4.4 here), picture taken for dust 10-14 px
    pub max_edge_width_px: RefPx,
    /// widest core of a long marking (0 = off). Fibres and scratches are thin; seams, creases,
    /// printed lines and gaps between objects are wider
    pub max_line_width_px: RefPx,
    pub dilate_px: RefPx,
    /// warn if more than this share of the image is masked
    pub max_coverage: f64,
    /// warn if there are more spots than this
    pub max_spots: usize,
    /// inside detected faces only remove unmistakable dust (eyes/teeth look like specks)
    pub protect_faces: bool,
    /// face detector confidence needed to protect a region
    pub protect_faces_score: f64,
}

impl Default for DustParams {
    fn default() -> Self {
        Self {
            enabled: true,
            reference_long_edge: 6000.0,
            max_spot_px: RefPx(40.0),
            max_length_px: RefPx(600.0),
            min_area_px: RefPx(4.0),
            polarity: Polarity::Dark,
            k_sigma_dark: 6.0,
            k_sigma_bright: 8.0,
            min_contrast: 0.035,
            min_contrast_white: 0.12,
            texture_ratio: 7.0,
            max_neighbour_frac: 0.03,
            max_chroma_shift: 0.10,
            max_red_shift: 0.06,
            edge_ratio: 1.5,
            max_edge_width_ratio: 2.0,
            edge_width_fallback_px: RefPx(6.5),
            max_edge_width_px: RefPx(0.0),
            max_line_width_px: RefPx(0.0),
            dilate_px: RefPx(2.0),
            max_coverage: 0.02,
            max_spots: 300,
            protect_faces: true,
            protect_faces_score: 0.75,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum InpaintMethod {
    /// LaMa if the model is available, else Telea
    Auto,
    Lama,
    Telea,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct InpaintParams {
    pub enabled: bool,
    pub method: InpaintMethod,
    /// tiny specks: classical inpainting is as good and much faster
    pub telea_max_area_px: usize,
    pub telea_radius: usize,
    /// LaMa context window around defects
    pub crop_px: usize,
    pub batch_size: usize,
}

impl Default for InpaintParams {
    fn default() -> Self {
        Self {
            enabled: true,
            method: InpaintMethod::Auto,
            telea_max_area_px: 40,
            telea_radius: 3,
            crop_px: 512,
            batch_size: 8,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DenoiseMethod {
    /// DRUNet, a model for even noise (GPU)
    Drunet,
    /// SCUNet, a model for real photos (GPU); takes twice as long
    Scunet,
    /// classical non-local means (CPU)
    Nlmeans,
    None,
}

impl DenoiseMethod {
    /// Name of the model the method runs, if it runs one.
    pub fn model_name(self) -> Option<&'static str> {
        match self {
            Self::Scunet => Some("SCUNet"),
            Self::Drunet => Some("DRUNet"),
            Self::Nlmeans | Self::None => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct DenoiseParams {
    pub enabled: bool,
    pub method: DenoiseMethod,
    /// 0 = keep all grain, 1 = full denoise; keep low for natural film look
    pub strength_luma: f64,
    /// color noise is ugly and not part of the film look
    pub strength_chroma: f64,
    /// scale both strengths by the measured grain (clean images: skipped)
    pub adaptive: bool,
    /// measured grain (about 3.65 times its sigma, 0..1) below which nothing is removed
    pub noise_floor: f64,
    /// ... from which the strengths apply fully (linear in between)
    pub noise_full: f64,
    pub tile_px: usize,
    pub tile_overlap_px: usize,
    /// fp16 on the GPU, about 2x faster
    pub half_precision: bool,
    /// only for method nlmeans
    pub nlmeans_h: f64,
}

impl Default for DenoiseParams {
    fn default() -> Self {
        Self {
            enabled: true,
            method: DenoiseMethod::Drunet,
            strength_luma: 0.35,
            strength_chroma: 0.85,
            adaptive: true,
            noise_floor: 0.005,
            noise_full: 0.015,
            tile_px: 1024,
            tile_overlap_px: 64,
            half_precision: true,
            nlmeans_h: 6.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LevelsMode {
    /// removes casts from dye fading
    PerChannel,
    /// contrast only
    Linked,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NeutralizeMode {
    /// one curve per channel through gray anchors in several brightness bands: fixes casts that
    /// differ between shadows and highlights (crossover)
    Curve,
    /// one gamma per channel, measured on the mid-tones only
    Gamma,
}

/// Trim the scan border: the band along the edge that the scan service filled by smearing the
/// outermost pixels (and slivers of the mount). The exposure boost turns it into coloured streaks.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct BorderParams {
    pub enabled: bool,
    /// deepest band trimmed per edge, as a share of the long edge (a corner smear may reach
    /// 0.0025 deeper)
    pub max_trim: f64,
}

impl Default for BorderParams {
    fn default() -> Self {
        Self {
            enabled: true,
            max_trim: 0.02,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct ColorParams {
    pub enabled: bool,
    /// ignore borders (mount edges) when measuring
    pub analysis_margin: f64,
    pub black_percentile: f64,
    pub white_percentile: f64,
    /// white point used instead when the brightest pixels are small light sources (candles,
    /// lamps) far brighter than the rest of the scene; = white_percentile turns this off
    pub light_source_percentile: f64,
    pub levels_mode: LevelsMode,
    pub levels_strength: f64,
    /// limit stretching of very weak channels (all channels are reduced by the same factor, so
    /// the color balance is kept)
    pub max_gain: f64,
    /// gray balance: share of the way to neutral for near-neutral pixels (0 = off). Less than 1
    /// leaves part of a cast, which an exposure boost lifts into the mid-tones of dark slides
    pub neutralize_strength: f64,
    pub neutralize_mode: NeutralizeMode,
    /// gamma mode: per-channel gamma stays within 1 +- this
    pub max_gamma_shift: f64,
    /// curve mode: largest change of a channel per brightness band, as a log ratio (0.5 = up to
    /// +65 % / -39 %, before `neutralize_strength`)
    pub max_cast_shift: f64,
    /// brighten dark / darken bright slides towards exposure_target
    pub auto_exposure: bool,
    /// median brightness (0..1, as displayed) below which a slide counts as dark ...
    pub exposure_min: f64,
    /// ... and above which as washed out; nothing changes in between
    pub exposure_max: f64,
    /// where corrected slides are moved towards
    pub exposure_target: f64,
    /// share of the way to the target (1 = all the way)
    pub exposure_strength: f64,
    /// exposure gamma stays within 1 +- this
    pub max_exposure_shift: f64,
    /// underexposed subject: if the 90th brightness percentile (as displayed) lies below this,
    /// the slide gets an exposure boost (fades in over 0.10 below this value)
    pub exposure_p90_min: f64,
    /// ... which moves the 90th percentile here (linear-light multiply with a soft shoulder that
    /// keeps black black and white white)
    pub exposure_p90_target: f64,
    /// largest exposure boost in stops (EV)
    pub max_exposure_ev: f64,
    /// tones as bright as a clearly detected face are brightened less if its median brightness (as
    /// displayed) would get above this; dark tones still get brighter; 1 = no limit
    pub max_face_brightness: f64,
    /// if even the brightest clearly detected face stays darker than this after the exposure
    /// correction (median, as displayed), the whole picture is brightened further; 0 = off
    pub min_face_brightness: f64,
    /// ... by at most this many stops: it brightens grain and haze too
    pub max_face_lift_ev: f64,
    /// leave intentionally dark (night, stage) / bright (snow) scenes alone; a slide burnt out in
    /// the scan (mostly pure white) is darkened all the same, and a dark scene with mid-tones
    /// (a subject in flash light) still gets the exposure boost
    pub exposure_protect_key: bool,
    /// local shadow lift: shadows (see shadow_lift_below_ev) are brightened by this many stops per
    /// stop below that level, judged on their surroundings (edge-aware), so detail in shadows
    /// opens up without flattening the picture; 0 = off. Real black stays black
    pub shadow_lift: f64,
    /// the lift starts this many stops below middle gray (lower values also lift darker
    /// mid-tones and flatten well-exposed slides)
    pub shadow_lift_below_ev: f64,
    /// largest local shadow lift in stops
    pub max_shadow_lift_ev: f64,
    /// window of the edge-aware filter that measures each area's brightness, as a share of the
    /// long edge (the filter follows finer structure and stops at edges)
    pub shadow_lift_radius: f64,
    /// grain-aware lift: areas whose fine grain (relative to their brightness, at a 4096 px view)
    /// exceeds this are not lifted, since lifting would mostly show grain (dark flash backgrounds,
    /// black clothes); full lift below 0.56 x this. 0 = no grain check
    pub shadow_grain_limit: f64,
    /// lifted areas lose this share of their color per stop (lifting multiplies the color, which
    /// makes casts in deep shadows visible)
    pub shadow_color_damping: f64,
    pub saturation: f64,
    /// 0 = off; 1.0-2.0 = gentle local contrast
    pub contrast_clahe: f64,
    /// global brightness (<1 brighter, >1 darker)
    pub gamma: f64,
}

impl ColorParams {
    /// Does the exposure correction look for faces (which needs the face detector)?
    pub fn uses_faces(&self) -> bool {
        self.enabled && (self.limits_faces() || self.lifts_faces())
    }

    /// Can a face hold the exposure correction back?
    pub fn limits_faces(&self) -> bool {
        self.auto_exposure && self.max_face_brightness < 1.0
    }

    /// Can faces that stay dark add to it?
    pub fn lifts_faces(&self) -> bool {
        self.auto_exposure && self.min_face_brightness > 0.0 && self.max_face_lift_ev > 0.0
    }
}

impl Default for ColorParams {
    fn default() -> Self {
        Self {
            enabled: true,
            analysis_margin: 0.03,
            black_percentile: 0.05,
            white_percentile: 99.9,
            light_source_percentile: 99.5,
            levels_mode: LevelsMode::PerChannel,
            levels_strength: 1.0,
            max_gain: 3.0,
            neutralize_strength: 1.0,
            neutralize_mode: NeutralizeMode::Curve,
            max_gamma_shift: 0.35,
            max_cast_shift: 0.5,
            auto_exposure: true,
            exposure_min: 0.30,
            exposure_max: 0.62,
            exposure_target: 0.42,
            exposure_strength: 0.7,
            max_exposure_shift: 0.4,
            exposure_p90_min: 0.62,
            exposure_p90_target: 0.72,
            max_exposure_ev: 3.0,
            max_face_brightness: 0.77,
            min_face_brightness: 0.40,
            max_face_lift_ev: 1.0,
            exposure_protect_key: true,
            shadow_lift: 0.5,
            shadow_lift_below_ev: 1.5,
            max_shadow_lift_ev: 1.5,
            shadow_lift_radius: 0.03,
            shadow_color_damping: 0.2,
            shadow_grain_limit: 0.32,
            saturation: 1.10,
            contrast_clahe: 0.0,
            gamma: 1.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct FacesParams {
    /// opt-in: AI face restoration can alter identity
    pub enabled: bool,
    /// CodeFormer w: 0 = strongest restoration, 1 = closest to input
    pub fidelity: f64,
    /// how much of the restored face is pasted back
    pub blend: f64,
    pub score_threshold: f64,
    pub min_face_px: f64,
    /// larger faces already have enough detail
    pub max_face_px: f64,
    pub max_faces: usize,
    pub detect_max_edge: usize,
}

impl Default for FacesParams {
    fn default() -> Self {
        Self {
            enabled: false,
            fidelity: 0.7,
            blend: 0.8,
            score_threshold: 0.75,
            min_face_px: 48.0,
            max_face_px: 700.0,
            max_faces: 20,
            detect_max_edge: 2048,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct ExportParams {
    pub tiff16: bool,
    pub jpeg: bool,
    pub jpeg_quality: u8,
    /// EXIF/XMP/IPTC from the original via exiftool
    pub copy_metadata: bool,
    /// mirror input sub-folders in output_dir
    pub preserve_structure: bool,
}

impl Default for ExportParams {
    fn default() -> Self {
        Self {
            tiff16: true,
            jpeg: true,
            jpeg_quality: 92,
            copy_metadata: true,
            preserve_structure: true,
        }
    }
}

/// One override: steps settings for images whose relative path matches the glob.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Override {
    #[serde(rename = "match")]
    pub pattern: String,
    #[serde(default)]
    pub steps: toml::Table,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct ReviewCfg {
    pub per_sheet: usize,
    pub thumb_px: usize,
}

impl Default for ReviewCfg {
    fn default() -> Self {
        Self {
            per_sheet: 12,
            thumb_px: 560,
        }
    }
}

/// Inbox/outbox service (`phr watch`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct InboxCfg {
    /// base folder; 01_inbox, 02_processing, 03_outbox, ... are created inside
    pub root: Option<PathBuf>,
    /// a file must be unchanged this long before it is claimed
    pub stable_seconds: f64,
    /// how often the inbox is checked
    pub poll_seconds: f64,
    /// files claimed per cycle (the rest waits for the next one)
    pub max_per_cycle: usize,
}

impl Default for InboxCfg {
    fn default() -> Self {
        Self {
            root: None,
            stable_seconds: 30.0,
            poll_seconds: 30.0,
            max_per_cycle: 200,
        }
    }
}
