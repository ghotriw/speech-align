//! Runs a CTC model over a recording of any length.

use std::path::Path;
use std::sync::LazyLock;

#[cfg(feature = "onnx")]
use ort::{
    session::{Session, builder::AutoDevicePolicy},
    value::TensorRef,
};

#[cfg(all(target_vendor = "apple", feature = "core-ml"))]
use crate::core_ml::CoreMl;
#[cfg(any(feature = "onnx", all(target_vendor = "apple", feature = "core-ml")))]
use crate::features::{BANDS, Mel};
use crate::loudness;
use crate::{Error, SAMPLE_RATE};

/// Samples a frame: 40 ms.
const HOP: usize = 640;
/// The parts of words, and the blank after them.
const SYMBOLS: usize = 1025;
pub(crate) const BLANK: usize = SYMBOLS - 1;
/// Steps of loudness a frame.
const STEPS: usize = HOP / loudness::STEP;

/// How a model listens.
///
/// ```
/// let mut options = speech_align::ModelOptions::default();
/// options.threads = 2;
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ModelOptions {
    /// Seconds of sound whose symbols are kept from one run of the model. More takes more memory. A Core ML model has a
    /// size of its own: 5 s and 1 s on each side.
    pub window: f32,
    /// Seconds of sound the model also hears on each side.
    pub context: f32,
    /// Threads of ONNX Runtime.
    pub threads: usize,
    /// Where Core ML runs the model.
    pub core_ml_units: CoreMlUnits,
}

impl ModelOptions {
    fn check(&self) -> Result<(), Error> {
        // A minute takes gigabytes already.
        if !(0.04..=60.0).contains(&self.window) {
            return Err(Error::InvalidOption("window"));
        }
        if !(0.0..=30.0).contains(&self.context) {
            return Err(Error::InvalidOption("context"));
        }
        Ok(())
    }
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self { window: 5.0, context: 1.0, threads: 4, core_ml_units: CoreMlUnits::NeuralEngine }
    }
}

/// Where Core ML may run a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoreMlUnits {
    /// The Neural Engine, and the CPU for what it cannot do. The quickest on an iPhone.
    NeuralEngine,
    /// The GPU and the CPU.
    Gpu,
    /// Whatever Core ML chooses.
    All,
}

/// What a model heard: log probabilities of every symbol, frame by frame, and how loud the sound was.
#[derive(Clone)]
pub struct Emissions {
    /// `HEADER`, then for every frame the log probabilities, then the loudness of its steps. A byte each, finer for likely symbols: an
    /// hour of the Conformer would take 370 MB as f32.
    bytes: Vec<u8>,
}

impl std::fmt::Debug for Emissions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Emissions").field("frames", &self.frames()).finish()
    }
}

/// What saved emissions begin with. The last byte is the version of the format: it changes with the model too.
const HEADER: [u8; 8] = *b"SPALIGN\x01";

/// 255 is a log probability of -32.
const FINENESS: f32 = 45.0;
static LOG_PROBABILITIES: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|byte| -(byte as f32 / FINENESS).powi(2)));

impl Emissions {
    /// Bytes a frame takes in [`bytes`](Self::bytes), after a header.
    pub const FRAME_BYTES: usize = SYMBOLS + STEPS;
    /// Seconds from one frame to the next.
    pub const FRAME_SECONDS: f32 = HOP as f32 / SAMPLE_RATE as f32;

    /// What [`bytes`](Self::bytes) gave before.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, Error> {
        match bytes.strip_prefix(&HEADER) {
            Some(rows) if rows.len().is_multiple_of(Self::FRAME_BYTES) => Ok(Self { bytes }),
            _ => Err(Error::InvalidEmissions),
        }
    }

    pub(crate) fn new() -> Self {
        Self { bytes: HEADER.to_vec() }
    }

    fn rows(&self) -> &[u8] {
        &self.bytes[HEADER.len()..]
    }

    /// Everything in here, to be saved: a header and [`FRAME_BYTES`](Self::FRAME_BYTES) a frame. Another version of this
    /// crate may have another format, and refuses these then.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// How many frames, of [`FRAME_SECONDS`](Self::FRAME_SECONDS) each.
    pub fn frames(&self) -> usize {
        self.rows().len() / Self::FRAME_BYTES
    }

    /// The most probable symbol of every frame and its log probability.
    pub(crate) fn best(&self) -> impl Iterator<Item = (usize, f32)> {
        self.rows().chunks(Self::FRAME_BYTES).map(|row| {
            let (symbol, &byte) = row[..SYMBOLS].iter().enumerate().min_by_key(|(_, byte)| **byte).expect("symbols");
            (symbol, LOG_PROBABILITIES[usize::from(byte)])
        })
    }

    pub(crate) fn get(&self, frame: usize, symbol: usize) -> f32 {
        LOG_PROBABILITIES[usize::from(self.rows()[frame * Self::FRAME_BYTES + symbol])]
    }

    /// How many steps of loudness.
    pub(crate) fn steps(&self) -> usize {
        self.frames() * STEPS
    }

    pub(crate) fn loudness(&self, step: usize) -> u8 {
        self.rows()[step / STEPS * Self::FRAME_BYTES + SYMBOLS + step % STEPS]
    }

    fn push_silence(&mut self, frames: usize) {
        for _ in 0..frames {
            let first = self.bytes.len();
            self.bytes.resize(first + Self::FRAME_BYTES, u8::MAX);
            self.bytes[first + BLANK] = 0;
        }
    }

    /// Adds a frame: scores that need not add up to 1, and its sound.
    pub(crate) fn push(&mut self, scores: &[f32], sound: &[f32]) -> Result<(), Error> {
        let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = scores.iter().map(|score| (score - largest).exp()).sum();
        if !largest.is_finite() || !sum.is_finite() {
            return Err(Error::NotNumbers);
        }
        let all = largest + sum.ln();
        self.bytes.extend(scores.iter().map(|score| ((all - score).max(0.0).sqrt() * FINENESS).round() as u8));
        self.bytes.extend(sound.chunks(loudness::STEP).map(loudness::of));
        Ok(())
    }
}

/// Samples the model needs at least.
#[cfg(any(feature = "onnx", all(target_vendor = "apple", feature = "core-ml")))]
const SHORTEST: usize = 3200;

/// Seconds a Core ML model hears on each side of what is kept.
#[cfg(all(target_vendor = "apple", feature = "core-ml"))]
const CORE_ML_CONTEXT: f32 = 1.0;

/// Sound that changes less than this has nothing in it; a step of a 16-bit file is 3e-5.
const SILENCE: f32 = 1e-5;

enum Backend {
    #[cfg(feature = "onnx")]
    Onnx { session: Session, mel: Mel },
    #[cfg(all(target_vendor = "apple", feature = "core-ml"))]
    CoreMl { model: CoreMl, mel: Mel },
    /// A build with neither has only this one, which cannot be made.
    #[allow(dead_code)]
    None(std::convert::Infallible),
}

/// A CTC model that is loaded and ready to listen.
pub struct Model {
    backend: Backend,
    window: usize,
    context: usize,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Model").finish_non_exhaustive()
    }
}

impl Model {
    /// Loads an ONNX file or, on Apple devices, a compiled Core ML model (`.mlmodelc`).
    pub fn load(path: impl AsRef<Path>, options: &ModelOptions) -> Result<Self, Error> {
        options.check()?;
        let path = path.as_ref();
        if path.extension().is_some_and(|extension| extension == "mlmodelc") {
            #[cfg(all(target_vendor = "apple", feature = "core-ml"))]
            {
                let model = CoreMl::load(path, options.core_ml_units)?;
                let window = model.samples() as f32 / SAMPLE_RATE as f32 - 2.0 * CORE_ML_CONTEXT;
                if window < Emissions::FRAME_SECONDS {
                    return Err(Error::WrongModel { expected: SYMBOLS });
                }
                return Ok(Self::new(Backend::CoreMl { model, mel: Mel::new() }, window, CORE_ML_CONTEXT));
            }
        } else {
            #[cfg(feature = "onnx")]
            return Self::load_onnx(path, options);
        }
        #[allow(unreachable_code)]
        Err(Error::Unsupported)
    }

    #[cfg(feature = "onnx")]
    fn load_onnx(path: &Path, options: &ModelOptions) -> Result<Self, Error> {
        #[cfg(not(feature = "onnx-dynamic"))]
        let environment = ort::init();
        // Without this ort looks for the library by itself, and panics when there is none.
        #[cfg(feature = "onnx-dynamic")]
        let environment = {
            let name = format!("{}onnxruntime{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX);
            let path = std::env::var_os("ORT_DYLIB_PATH").filter(|path| !path.is_empty()).unwrap_or(name.into());
            ort::init_from(path).map_err(|error| Error::Model(Box::new(error)))?
        };
        let environment = environment.build().map_err(Error::model)?;
        // CPU only: Core ML, which ort chooses by itself on Apple, takes parts of the graph, needs ten times the memory
        // and is slower.
        let session = Session::builder(&environment)
            .map_err(Error::model)?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(Error::model)?
            .with_intra_threads(options.threads.max(1))
            .map_err(Error::model)?
            .commit_from_file(path)
            .map_err(Error::model)?;
        // The spectrum and its length.
        if session.inputs().len() != 2 {
            return Err(Error::WrongModel { expected: SYMBOLS });
        }
        Ok(Self::new(Backend::Onnx { session, mel: Mel::new() }, options.window, options.context))
    }

    #[allow(dead_code)] // a build without any backend
    fn new(backend: Backend, window: f32, context: f32) -> Self {
        let samples = |seconds: f32| (seconds * SAMPLE_RATE as f32) as usize / HOP * HOP;
        Self { backend, window: samples(window).max(HOP), context: samples(context) }
    }

    /// Listens to 16 kHz mono sound, given in blocks of any size.
    pub fn emissions(&mut self, blocks: impl IntoIterator<Item = Result<Vec<f32>, Error>>) -> Result<Emissions, Error> {
        let mut emissions = Emissions::new();
        in_pieces(blocks, self.window, self.context, HOP, |piece, skipped, frames| {
            self.run(piece, skipped, frames, &mut emissions)
        })?;
        Ok(emissions)
    }

    /// Adds `frames` frames of the piece, after the first `skipped` ones.
    fn run(&mut self, piece: &[f32], skipped: usize, frames: usize, emissions: &mut Emissions) -> Result<(), Error> {
        if piece.iter().all(|sample| (sample - piece[0]).abs() < SILENCE) {
            emissions.push_silence(frames);
            return Ok(());
        }
        #[allow(unused_mut, unused_variables)] // a build without any backend
        let mut add = |scores: &[f32]| {
            if scores.len() < SYMBOLS {
                return Err(Error::WrongModel { expected: SYMBOLS });
            }
            // A model may give a frame less than the sound has: the last one is said twice.
            let last = scores.len() / SYMBOLS - 1;
            (skipped..skipped + frames).try_for_each(|frame| {
                emissions.push(&scores[frame.min(last) * SYMBOLS..][..SYMBOLS], &piece[frame * HOP..][..HOP])
            })
        };
        #[cfg(any(feature = "onnx", all(target_vendor = "apple", feature = "core-ml")))]
        let features = |mel: &Mel| {
            let mut sound = piece.to_vec();
            sound.resize(sound.len().max(SHORTEST), 0.0);
            let features = mel.features(&sound);
            let columns = features.len() / BANDS;
            (features, columns)
        };
        match &mut self.backend {
            Backend::None(never) => match *never {},
            #[cfg(all(target_vendor = "apple", feature = "core-ml"))]
            Backend::CoreMl { model, mel } => {
                let (features, columns) = features(mel);
                add(&model.run(&features, columns, SYMBOLS)?)
            }
            #[cfg(feature = "onnx")]
            Backend::Onnx { session, mel } => {
                let (features, columns) = features(mel);
                let length = [columns as i64];
                let outputs = TensorRef::from_array_view(([1, BANDS, columns], features.as_slice()))
                    .and_then(|features| {
                        session.run(ort::inputs![features, TensorRef::from_array_view(([1], length.as_slice()))?])
                    })
                    .map_err(Error::model)?;
                let (shape, scores) = outputs[0].try_extract_tensor::<f32>().map_err(Error::model)?;
                if shape.last() != Some(&(SYMBOLS as i64)) {
                    return Err(Error::WrongModel { expected: SYMBOLS });
                }
                add(scores)
            }
        }
    }
}

/// Cuts sound into pieces of one size, `window` and `context` on both sides, but a recording shorter than that stays as
/// it is. Gives every piece, the frames at its start to leave out, and the frames after them to keep.
fn in_pieces(
    blocks: impl IntoIterator<Item = Result<Vec<f32>, Error>>,
    window: usize,
    context: usize,
    hop: usize,
    mut run: impl FnMut(&[f32], usize, usize) -> Result<(), Error>,
) -> Result<(), Error> {
    let size = window + 2 * context;
    let mut sound = Vec::new();
    let (mut dropped, mut next) = (0, 0); // samples before `sound`, and before the first frame still wanted
    for block in blocks {
        sound.extend(block?);
        loop {
            let first = next.max(context) - context;
            if dropped + sound.len() < first + size {
                break;
            }
            run(&sound[first - dropped..][..size], (next - first) / hop, window / hop)?;
            next += window;
            // The last piece reaches back to have its full size.
            let keep = next.max(size) - size;
            sound.drain(..keep - dropped);
            dropped = keep;
        }
    }
    let total = (dropped + sound.len()) / hop * hop;
    while next < total {
        let first = (next.max(context) - context).min(total.max(size) - size);
        let end = (first + size).min(total);
        run(&sound[first - dropped..end - dropped], (next - first) / hop, window.min(total - next) / hop)?;
        next += window;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_give_every_frame_once() {
        for total in [0, 100, 500, 16_000, 80_000, 96_000, 111_999, 112_000, 112_320, 170_000, 400_000, 1_000_123] {
            let sound: Vec<f32> = (0..total).map(|sample| sample as f32).collect();
            for (window, context, hop) in [(80_000, 16_000, 320), (80_000, 16_000, 640), (32_000, 0, 640)] {
                let mut frames = Vec::new();
                let blocks = sound.chunks(1152).map(|block| Ok(block.to_vec()));
                in_pieces(blocks, window, context, hop, |piece, skipped, count| {
                    assert!(piece.len() == window + 2 * context || piece.len() == total / hop * hop);
                    frames.extend((skipped..skipped + count).map(|frame| piece[frame * hop] as usize));
                    Ok(())
                })
                .unwrap();
                assert_eq!(frames, (0..total / hop).map(|frame| frame * hop).collect::<Vec<_>>(), "{total}");
            }
        }
    }

    #[test]
    fn senseless_options_are_refused() {
        for window in [f32::NAN, f32::INFINITY, -1.0, 0.0, 1e9] {
            let options = ModelOptions { window, ..Default::default() };
            assert!(matches!(Model::load("model.onnx", &options), Err(Error::InvalidOption("window"))), "{window}");
        }
        let options = ModelOptions { context: -0.1, ..Default::default() };
        assert!(matches!(Model::load("model.onnx", &options), Err(Error::InvalidOption("context"))));
    }

    #[test]
    fn damaged_emissions_are_refused() {
        let mut emissions = Emissions::new();
        emissions.push_silence(2);
        let bytes = emissions.bytes().to_vec();
        assert_eq!(Emissions::from_bytes(bytes.clone()).unwrap().frames(), 2);
        let mut other_version = bytes.clone();
        other_version[7] += 1;
        for damaged in [&bytes[1..], &bytes[..bytes.len() - 1], &bytes[..5], &other_version, &[]] {
            assert!(matches!(Emissions::from_bytes(damaged.to_vec()), Err(Error::InvalidEmissions)));
        }
    }

    #[test]
    fn silence_is_blank() {
        let mut emissions = Emissions::new();
        emissions.push_silence(3);
        assert_eq!(emissions.best().collect::<Vec<_>>(), [(BLANK, 0.0); 3]);
        assert!(emissions.get(2, 5) < -30.0);
    }

    #[test]
    fn bytes_keep_probabilities() {
        let mut emissions = Emissions::new();
        let mut scores = [-20.0; SYMBOLS];
        (scores[3], scores[7]) = (5.0, 3.0);
        emissions.push(&scores, &[0.0; HOP]).unwrap();
        // ln(1 / (1 + e^-2)) and 2 less
        assert!((emissions.get(0, 3) + 0.127).abs() < 0.005, "{}", emissions.get(0, 3));
        assert!((emissions.get(0, 7) + 2.127).abs() < 0.04, "{}", emissions.get(0, 7));
        assert!((emissions.get(0, 0) + 25.127).abs() < 0.2, "{}", emissions.get(0, 0));
        assert_eq!(emissions.best().next().unwrap().0, 3);
        scores[5] = f32::NAN;
        assert!(matches!(emissions.push(&scores, &[0.0; HOP]), Err(Error::NotNumbers)));
        assert!(matches!(emissions.push(&[f32::NEG_INFINITY; SYMBOLS], &[0.0; HOP]), Err(Error::NotNumbers)));
    }
}
