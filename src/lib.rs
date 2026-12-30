//! Finds when each word of a known English text is spoken in a recording.
//!
//! The recording is read once, piece by piece. A CTC model gives the probability of every part of a word 25 times a
//! second, and Viterbi finds the most probable way to say the text in them.
//!
//! ```no_run
//! use speech_align::{AlignOptions, Model, ModelOptions, Status, align_file};
//!
//! # fn main() -> Result<(), speech_align::Error> {
//! let mut model = Model::load("conformer.onnx", &ModelOptions::default())?;
//! let words = align_file(&mut model, "chapter.mp3", "It was a bright cold day.", &AlignOptions::default())?;
//! for word in words.iter().filter(|word| word.status != Status::NotSpoken) {
//!     println!("{:.2} {:.2} {}", word.start, word.end, word.text);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! Listening takes nearly all of the time. To align other texts with the same recording keep what the model heard:
//! [`Model::emissions`] gives it, and [`align`] uses it.
//!
//! # The model
//!
//! The crate runs `stt_en_conformer_ctc_small` by NVIDIA (CC-BY-4.0) and does not contain it. A
//! [repository on Hugging Face](https://huggingface.co/ghotriw/speech-align-conformer-ctc-small-en) has it as an ONNX
//! file of 44 MiB for Android and any CPU, and as a Core ML model of 26 MiB for iOS 18, macOS 15 and later. Core ML
//! needs it compiled, as a folder `.mlmodelc`: the repository has that too, or Xcode does it, or
//! `xcrun coremlcompiler compile`.
//!
//! # Features
//!
//! - `onnx` (default): ONNX Runtime, downloaded when the crate is built.
//! - `core-ml` (default): Core ML. It does nothing on other systems than Apple's.
//! - `onnx-dynamic`: `onnx` with an ONNX Runtime that the app brings along, at the path in `ORT_DYLIB_PATH`. Only an app
//!   should turn it on: it changes how every crate in the app loads ONNX Runtime.
//!
//! # Sound
//!
//! [`FileAudio`] reads MP3, AAC, ALAC, FLAC, Vorbis and WAV files. Sound from elsewhere goes to [`Model::emissions`] as
//! blocks of 16 kHz mono samples.

#![warn(missing_docs, missing_debug_implementations)]

mod audio;
#[cfg(all(target_vendor = "apple", feature = "core-ml"))]
mod core_ml;
mod ctc;
mod error;
#[cfg(any(feature = "onnx", all(target_vendor = "apple", feature = "core-ml")))]
mod features;
mod loudness;
mod model;
mod mp4;
mod text;
mod vocabulary;

use std::path::Path;

pub use audio::{FileAudio, SAMPLE_RATE};
pub use ctc::AlignOptions;
use ctc::Found;
pub use error::Error;
pub use model::{CoreMlUnits, Emissions, Model, ModelOptions};

/// A word of the text and when it is said, in seconds from the start of the recording.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AlignedWord {
    /// The word as it is in the text, without the punctuation around it.
    pub text: String,
    /// Byte range in the text.
    pub range: std::ops::Range<usize>,
    /// When it begins.
    pub start: f32,
    /// When it ends. The same as the start for a word that is not spoken: it stands where the text goes on.
    pub end: f32,
    /// How well the sound fits the letters, from 0 to 1. Zero for a word that is not aligned.
    pub score: f32,
    /// False for a word without Latin letters or digits: whether it is said is then a guess from the words around it,
    /// also when it is [`Status::NotSpoken`].
    pub is_readable: bool,
    /// How the time was found.
    pub status: Status,
}

/// How the time of a word was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// It was found in the sound.
    Aligned,
    /// It has no letters or digits the model can read, so its time is a guess between its neighbours.
    Estimated,
    /// The recording does not say it. Only a guess when [`AlignedWord::is_readable`] is false.
    NotSpoken,
}

/// Silence after a word, in seconds, that makes it the last before a pause.
const PAUSE: f32 = 0.4;
/// Words closer than this are said without a break.
const NO_BREAK: f32 = 0.15;
// The next three, in seconds, were measured on speakers 1 to 8 of the Buckeye Corpus.
/// How much later than people the model starts a word.
const START_LATE: f32 = 0.043;
/// How much earlier it ends one, and how much more for every letter of the last symbol.
const END_EARLY: (f32, f32) = (0.011, 0.028);
/// The same before a pause, where the last sound is long.
const END_EARLY_BEFORE_PAUSE: (f32, f32) = (0.129, 0.023);

/// Aligns the text with an audio file.
pub fn align_file(
    model: &mut Model,
    audio: impl AsRef<Path>,
    text: &str,
    options: &AlignOptions,
) -> Result<Vec<AlignedWord>, Error> {
    let emissions = model.emissions(FileAudio::open(audio)?)?;
    align(&emissions, text, options)
}

/// Aligns the text with what the model heard.
pub fn align(emissions: &Emissions, text: &str, options: &AlignOptions) -> Result<Vec<AlignedWord>, Error> {
    let words = text::words(text);
    let mut found = ctc::align(emissions, &words, options)?;
    let end = emissions.frames() as f32 * Emissions::FRAME_SECONDS;
    correct(&mut found, end, |start, guess, next| loudness::end(emissions, start, guess, next));
    let letters: Vec<usize> = words.iter().map(|word| text[word.range.clone()].chars().count()).collect();
    let times = place(&found, &letters, end);
    let word = |(word, (start, end, score, status)): (text::Word, _)| AlignedWord {
        text: text[word.range.clone()].to_string(),
        is_readable: !word.spoken.is_empty(),
        range: word.range,
        start,
        end,
        score,
        status,
    };
    Ok(words.into_iter().zip(times).map(word).collect())
}

/// Moves the times to where people hear the words begin and end. `quiet` finds the end of a word before a pause by its
/// start, the end as far as the model knows it, and the start of the next word.
fn correct(words: &mut [Found], recording_end: f32, quiet: impl Fn(f32, f32, f32) -> Option<f32>) {
    let mut next = recording_end;
    for word in words.iter_mut().rev() {
        let Found::Said { start, end, last, .. } = word else { continue };
        *start = (*start - START_LATE).max(0.0);
        let early = |(always, a_letter): (f32, f32)| *end + always + a_letter * *last as f32;
        let usual = early(END_EARLY);
        let moved = if next - usual > PAUSE { early(END_EARLY_BEFORE_PAUSE) } else { usual };
        *end = if next - moved < NO_BREAK { next } else { quiet(*start, moved, next).unwrap_or(moved).min(next) }
            .max(*start);
        next = *start;
    }
}

/// Start, end, score and status of every word. Unreadable words share the time between the words around them by their
/// length; among words that are not spoken they are not spoken either.
fn place(words: &[Found], letters: &[usize], recording_end: f32) -> Vec<(f32, f32, f32, Status)> {
    let mut result = Vec::with_capacity(words.len());
    let mut time = 0.0;
    while result.len() < words.len() {
        let first = result.len();
        if let Found::Said { start, end, score, .. } = words[first] {
            result.push((start, end, score, Status::Aligned));
            time = end;
            continue;
        }
        let rest = &words[first..];
        let said = rest.iter().position(|word| matches!(word, Found::Said { .. }));
        let gap = &rest[..said.unwrap_or(rest.len())];
        let next = said.map_or(recording_end, |said| match rest[said] {
            Found::Said { start, .. } => start,
            _ => unreachable!("found above"),
        });
        // Unreadable words touch a said word, or nothing in the gap can tell whether they are said.
        let before = gap.iter().position(|word| *word == Found::NotSaid).unwrap_or(gap.len());
        let after = gap.iter().rposition(|word| *word == Found::NotSaid).map_or(0, |last| last + 1);
        let estimated =
            |index: usize| index < before && first > 0 || index >= after && said.is_some() || before == gap.len();
        let total: usize = (0..gap.len()).filter(|&index| estimated(index)).map(|index| letters[first + index]).sum();
        let share = (next - time).max(0.0) / total.max(1) as f32;
        for index in 0..gap.len() {
            if estimated(index) {
                let end = (time + share * letters[first + index] as f32).min(next);
                result.push((time, end, 0.0, Status::Estimated));
                time = end;
            } else {
                result.push((time, time, 0.0, Status::NotSpoken));
            }
        }
    }
    result
}

/// Compiles the example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

#[cfg(test)]
mod tests {
    use super::*;

    fn said(start: f32, end: f32) -> Found {
        Found::Said { start, end, score: 1.0, last: 1 }
    }

    #[test]
    fn corrected_words_do_not_overlap() {
        let mut words = [said(0.02, 0.2), said(0.2, 0.4), Found::NotSaid, said(1.0, 1.2)];
        correct(&mut words, 1.25, |_, _, _| None);
        let round = |time: f32| (time * 1000.0).round();
        let times: Vec<_> = place(&words, &[1; 4], 1.25).iter().map(|word| (round(word.0), round(word.1))).collect();
        assert_eq!(times, [(0.0, 157.0), (157.0, 552.0), (552.0, 552.0), (957.0, 1250.0)]);
    }

    #[test]
    fn unreadable_words_share_the_gap() {
        use Found::{NotSaid, Unreadable};
        let times = |words: &[Found], letters: &[usize]| -> Vec<(f32, f32, Status)> {
            place(words, letters, 10.0).into_iter().map(|(start, end, _, status)| (start, end, status)).collect()
        };
        let words = [said(0.0, 1.0), Unreadable, Unreadable, said(4.0, 5.0), Unreadable];
        assert_eq!(
            times(&words, &[1, 2, 4, 1, 3])[1..3],
            [(1.0, 2.0, Status::Estimated), (2.0, 4.0, Status::Estimated)]
        );
        assert_eq!(times(&words, &[1, 2, 4, 1, 3])[4], (5.0, 10.0, Status::Estimated));
        // One next to a said word may be said; one inside an unsaid passage is not.
        let words = [Unreadable, NotSaid, said(1.0, 2.0), Unreadable, NotSaid, Unreadable, NotSaid, said(4.0, 5.0)];
        let expected = [
            (0.0, 0.0, Status::NotSpoken),
            (0.0, 0.0, Status::NotSpoken),
            (1.0, 2.0, Status::Aligned),
            (2.0, 4.0, Status::Estimated),
            (4.0, 4.0, Status::NotSpoken),
            (4.0, 4.0, Status::NotSpoken),
            (4.0, 4.0, Status::NotSpoken),
            (4.0, 5.0, Status::Aligned),
        ];
        assert_eq!(times(&words, &[1; 8]), expected);
    }

    #[test]
    fn an_empty_recording_is_an_error() {
        let emissions = Emissions::new();
        assert!(matches!(align(&emissions, "Some text", &AlignOptions::default()), Err(Error::TooShort)));
    }
}
