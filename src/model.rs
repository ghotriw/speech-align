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
use crate::vocabulary::{CONFORMER, Vocabulary, WAV2VEC2};
use crate::{Error, SAMPLE_RATE};

/// The models this crate knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Kind {
    /// wav2vec2-base-960h: hears letters. Seldom off by 0.1 s, but large.
    Wav2Vec2,
    /// stt_en_conformer_ctc_small: hears parts of words. Small and quick, and seldom far off.
    Conformer,
}

/// What differs between the models. Times are in seconds and were measured on speakers 1 to 8 of the Buckeye Corpus.
pub(crate) struct Profile {
    /// Samples a frame.
    pub hop: usize,
    pub symbols: usize,
    pub blank: usize,
    pub vocabulary: fn() -> &'static Vocabulary,
    /// How much later than people the model starts a word.
    pub start_late: f32,
    /// How much earlier it ends one, and how much more for every letter of the last symbol.
    pub end_early: (f32, f32),
    /// The same before a pause, where the last sound is long.
    pub end_early_before_pause: (f32, f32),
    /// How much later than that the sound may become quiet, in steps of loudness. More finds the ends of long sounds, but
    /// also takes a breath after the word for a part of it.
    pub quiet_within: usize,
    /// The usual costs of `AlignOptions`.
    pub other_sound_penalty: f32,
    pub skip_penalty: f32,
    pub skip_symbol_penalty: f32,
}

static WAV2VEC2_PROFILE: Profile = Profile {
    hop: 320,
    symbols: 32,
    blank: 0,
    vocabulary: || &WAV2VEC2,
    start_late: 0.048,
    end_early: (0.025, 0.0),
    end_early_before_pause: (0.09, 0.0),
    quiet_within: 16,
    other_sound_penalty: 1.5,
    skip_penalty: 50.0,
    skip_symbol_penalty: 4.0,
};

static CONFORMER_PROFILE: Profile = Profile {
    hop: 640,
    symbols: 1025,
    blank: 1024,
    vocabulary: || &CONFORMER,
    start_late: 0.043,
    end_early: (0.011, 0.028),
    end_early_before_pause: (0.129, 0.023),
    quiet_within: 40,
    other_sound_penalty: 3.0,
    skip_penalty: 10.0,
    skip_symbol_penalty: 8.0,
};

impl Kind {
    pub(crate) fn profile(self) -> &'static Profile {
        match self {
            Self::Wav2Vec2 => &WAV2VEC2_PROFILE,
            Self::Conformer => &CONFORMER_PROFILE,
        }
    }

    /// Seconds from one frame to the next.
    pub fn frame_seconds(self) -> f32 {
        self.profile().hop as f32 / SAMPLE_RATE as f32
    }

    /// Bytes a frame takes in [`Emissions::bytes`].
    pub fn frame_bytes(self) -> usize {
        self.symbols() + self.steps()
    }

    fn symbols(self) -> usize {
        self.profile().symbols
    }

    /// Steps of loudness a frame.
    fn steps(self) -> usize {
        self.profile().hop / loudness::STEP
    }
}

/// How a model listens.
#[derive(Debug, Clone)]
pub struct ModelOptions {
    /// Seconds of sound whose symbols are kept from one run of the model. The accuracy of wav2vec2 is the same from 2 to
    /// 20 s, but every second takes 26 MiB. A Core ML model has a size of its own: 5 s and 1 s on each side.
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

/// Where Core ML may run a model. The CPU alone is not offered: it gives no numbers with half precision.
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
    kind: Kind,
    /// For every frame the log probabilities, then the loudness of its steps. A byte each, finer for likely symbols: an
    /// hour of the Conformer would take 370 MB as f32.
    bytes: Vec<u8>,
}

impl std::fmt::Debug for Emissions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Emissions").field("kind", &self.kind).field("frames", &self.frames()).finish()
    }
}

/// 255 is a log probability of -32.
const FINENESS: f32 = 45.0;
static LOG_PROBABILITIES: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|byte| -(byte as f32 / FINENESS).powi(2)));

impl Emissions {
    /// What [`bytes`](Self::bytes) gave before, for a model of the same kind.
    pub fn from_bytes(kind: Kind, bytes: Vec<u8>) -> Result<Self, Error> {
        if !bytes.len().is_multiple_of(kind.frame_bytes()) {
            return Err(Error::InvalidEmissions);
        }
        Ok(Self { kind, bytes })
    }

    /// Everything in here, to be saved: [`Kind::frame_bytes`] bytes a frame. The format may change with the minor version
    /// of this crate, so keep the version next to the bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The kind of model that heard them.
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// How many frames, of [`Kind::frame_seconds`] each.
    pub fn frames(&self) -> usize {
        self.bytes.len() / self.kind.frame_bytes()
    }

    /// The most probable symbol of every frame and its log probability.
    pub(crate) fn best(&self) -> impl Iterator<Item = (usize, f32)> {
        self.bytes.chunks(self.kind.frame_bytes()).map(|row| {
            let (symbol, &byte) =
                row[..self.kind.symbols()].iter().enumerate().min_by_key(|(_, byte)| **byte).expect("symbols");
            (symbol, LOG_PROBABILITIES[usize::from(byte)])
        })
    }

    pub(crate) fn get(&self, frame: usize, symbol: usize) -> f32 {
        LOG_PROBABILITIES[usize::from(self.bytes[frame * self.kind.frame_bytes() + symbol])]
    }

    /// How many steps of loudness.
    pub(crate) fn steps(&self) -> usize {
        self.frames() * self.kind.steps()
    }

    pub(crate) fn loudness(&self, step: usize) -> u8 {
        let steps = self.kind.steps();
        self.bytes[step / steps * self.kind.frame_bytes() + self.kind.symbols() + step % steps]
    }

    fn push_silence(&mut self, frames: usize) {
        for _ in 0..frames {
            let first = self.bytes.len();
            self.bytes.resize(first + self.kind.frame_bytes(), u8::MAX);
            self.bytes[first + self.kind.profile().blank] = 0;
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
    kind: Kind,
    backend: Backend,
    window: usize,
    context: usize,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Model").field("kind", &self.kind).finish_non_exhaustive()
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
                let (kind, backend) = (model.kind(), Backend::CoreMl { model, mel: Mel::new() });
                return Ok(Self::new(kind, backend, window, CORE_ML_CONTEXT));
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
        // The Conformer also wants to know the length.
        let kind = if session.inputs().len() == 1 { Kind::Wav2Vec2 } else { Kind::Conformer };
        Ok(Self::new(kind, Backend::Onnx { session, mel: Mel::new() }, options.window, options.context))
    }

    #[allow(dead_code)] // a build without any backend
    fn new(kind: Kind, backend: Backend, window: f32, context: f32) -> Self {
        let hop = kind.profile().hop;
        let samples = |seconds: f32| (seconds * SAMPLE_RATE as f32) as usize / hop * hop;
        Self { kind, backend, window: samples(window).max(hop), context: samples(context) }
    }

    /// Which model it is.
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// Listens to 16 kHz mono sound, given in blocks of any size.
    pub fn emissions(&mut self, blocks: impl IntoIterator<Item = Result<Vec<f32>, Error>>) -> Result<Emissions, Error> {
        let mut emissions = Emissions { kind: self.kind, bytes: Vec::new() };
        let (window, context, hop) = (self.window, self.context, self.kind.profile().hop);
        in_pieces(blocks, window, context, hop, |piece, skipped, frames| {
            self.run(piece, skipped, frames, &mut emissions)
        })?;
        Ok(emissions)
    }

    /// Adds `frames` frames of the piece, after the first `skipped` ones.
    fn run(&mut self, piece: &[f32], skipped: usize, frames: usize, emissions: &mut Emissions) -> Result<(), Error> {
        let (symbols, hop) = (self.kind.symbols(), self.kind.profile().hop);
        if piece.iter().all(|sample| (sample - piece[0]).abs() < SILENCE) {
            // With half precision wav2vec2 hears words in a sound without any change.
            emissions.push_silence(frames);
            return Ok(());
        }
        #[allow(unused_mut, unused_variables)] // a build without any backend
        let mut add = |scores: &[f32]| {
            if scores.len() < symbols {
                return Err(Error::WrongModel { expected: symbols });
            }
            // A model may give a frame less than the sound has: the last one is said twice.
            let last = scores.len() / symbols - 1;
            (skipped..skipped + frames).try_for_each(|frame| {
                emissions.push(&scores[frame.min(last) * symbols..][..symbols], &piece[frame * hop..][..hop])
            })
        };
        match &mut self.backend {
            Backend::None(never) => match *never {},
            #[cfg(all(target_vendor = "apple", feature = "core-ml"))]
            Backend::CoreMl { model, mel } => add(&match self.kind {
                Kind::Wav2Vec2 => model.run(&evened(piece, model.samples()), model.samples(), symbols)?,
                Kind::Conformer => {
                    let mut input = piece.to_vec();
                    input.resize(input.len().max(3200), 0.0);
                    let features = mel.features(&input);
                    model.run(&features, features.len() / BANDS, symbols)?
                }
            }),
            #[cfg(feature = "onnx")]
            Backend::Onnx { session, mel } => {
                let outputs = match self.kind {
                    Kind::Wav2Vec2 => {
                        let input = evened(piece, 640); // it needs at least 400 samples
                        TensorRef::from_array_view(([1, input.len()], input.as_slice()))
                            .and_then(|input| session.run(ort::inputs![input]))
                    }
                    Kind::Conformer => {
                        let mut input = piece.to_vec();
                        input.resize(input.len().max(3200), 0.0);
                        let features = mel.features(&input);
                        let columns = features.len() / BANDS;
                        TensorRef::from_array_view(([1, BANDS, columns], features.as_slice())).and_then(|features| {
                            let length = [columns as i64];
                            session.run(ort::inputs![features, TensorRef::from_array_view(([1], length.as_slice()))?])
                        })
                    }
                }
                .map_err(Error::model)?;
                let (shape, scores) = outputs[0].try_extract_tensor::<f32>().map_err(Error::model)?;
                if shape.last() != Some(&(symbols as i64)) {
                    return Err(Error::WrongModel { expected: symbols });
                }
                add(scores)
            }
        }
    }
}

/// The sound with a mean of 0 and a spread of 1, as wav2vec2 wants it, and silence up to `least` samples.
#[allow(dead_code)] // a build without any backend
fn evened(sound: &[f32], least: usize) -> Vec<f32> {
    let mean = sound.iter().sum::<f32>() / sound.len() as f32;
    let variance = sound.iter().map(|sample| (sample - mean).powi(2)).sum::<f32>() / sound.len() as f32;
    let mut result: Vec<f32> = sound.iter().map(|sample| (sample - mean) / (variance.sqrt() + 1e-5)).collect();
    result.resize(result.len().max(least), 0.0);
    result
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
        assert!(matches!(Emissions::from_bytes(Kind::Wav2Vec2, vec![0; 35]), Err(Error::InvalidEmissions)));
        assert_eq!(Emissions::from_bytes(Kind::Wav2Vec2, vec![0; 68]).unwrap().frames(), 2);
    }

    #[test]
    fn silence_is_blank() {
        let mut emissions = Emissions { kind: Kind::Conformer, bytes: Vec::new() };
        emissions.push_silence(3);
        assert_eq!(emissions.best().collect::<Vec<_>>(), [(1024, 0.0); 3]);
        assert!(emissions.get(2, 5) < -30.0);
    }

    #[test]
    fn bytes_keep_probabilities() {
        let mut emissions = Emissions { kind: Kind::Wav2Vec2, bytes: Vec::new() };
        let mut scores = [-12.0; 32];
        (scores[3], scores[7]) = (5.0, 3.0);
        emissions.push(&scores, &[0.0; 320]).unwrap();
        // ln(1 / (1 + e^-2)) and 2 less
        assert!((emissions.get(0, 3) + 0.127).abs() < 0.005, "{}", emissions.get(0, 3));
        assert!((emissions.get(0, 7) + 2.127).abs() < 0.04, "{}", emissions.get(0, 7));
        assert!((emissions.get(0, 0) + 17.127).abs() < 0.1, "{}", emissions.get(0, 0));
        assert_eq!(emissions.best().next().unwrap().0, 3);
        scores[5] = f32::NAN;
        assert!(matches!(emissions.push(&scores, &[0.0; 320]), Err(Error::NotNumbers)));
        assert!(matches!(emissions.push(&[f32::NEG_INFINITY; 32], &[0.0; 320]), Err(Error::NotNumbers)));
    }
}
