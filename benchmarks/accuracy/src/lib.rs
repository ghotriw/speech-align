//! Recordings of the Buckeye Corpus with the times of words found by hand.

use std::path::Path;

use speech_align::{FileAudio, SAMPLE_RATE};

pub struct TrueWord {
    pub text: String,
    pub start: f32,
    pub end: f32,
    /// Silence after the word, in seconds.
    pub silence: f32,
}

struct Label {
    text: String,
    start: f32,
    end: f32,
}

/// A label starts where the one before it ends.
fn labels(path: &Path) -> Vec<Label> {
    let file = String::from_utf8_lossy(&std::fs::read(path).expect("labels")).into_owned();
    let mut start = 0.0;
    let mut result = Vec::new();
    for line in file.split_once('#').expect("header").1.lines() {
        let mut parts = line.trim().splitn(3, char::is_whitespace);
        let (Some(end), Some(_), Some(rest)) = (parts.next(), parts.next(), parts.next()) else { continue };
        let Ok(end) = end.parse::<f32>() else { continue };
        let text = rest.trim_start().trim_start_matches(|c: char| c.is_ascii_digit()).split(';').next().unwrap_or("");
        result.push(Label { text: text.trim().to_string(), start, end: end.max(start) });
        start = end.max(start);
    }
    result
}

/// The word a label stands for. A word drawn out or said laughing counts.
fn spoken(label: &str) -> Option<&str> {
    if !label.starts_with(['<', '{']) {
        return label.contains(|c: char| c.is_ascii_alphanumeric()).then_some(label);
    }
    let word = ["<EXT-", "<HES-", "<LAUGH-"].iter().find_map(|kind| label.strip_prefix(kind))?.strip_suffix('>')?;
    word.chars().all(|c| c.is_ascii_alphabetic() || c == '\'' || c == '-').then_some(word)
}

/// The first `seconds` of a recording and its words. The interviewer is cut out, or stays with `raw`.
pub fn read(folder: &Path, seconds: f32, raw: bool) -> (Vec<f32>, Vec<TrueWord>) {
    let name = folder.file_name().expect("folder").to_string_lossy();
    let source: Vec<f32> = FileAudio::open(folder.join(format!("{name}.wav")))
        .expect("audio")
        .collect::<Result<Vec<_>, _>>()
        .expect("audio")
        .concat();
    let labels = labels(&folder.join(format!("{name}.words")));
    let first = labels.iter().position(|label| spoken(&label.text).is_some()).expect("words");
    let last = labels.iter().rposition(|label| spoken(&label.text).is_some()).expect("words");
    let (mut sound, mut words) = (Vec::new(), Vec::<TrueWord>::new());
    for label in &labels[first..=last] {
        let time = sound.len() as f32 / SAMPLE_RATE as f32;
        let word = spoken(&label.text);
        if time > seconds && word.is_some() {
            break;
        }
        let foreign = ["<IVER", "<EXCLUDE", "<NOISE", "<UNKNOWN"].iter().any(|kind| label.text.starts_with(kind));
        if raw || !foreign {
            let place = |time: f32| ((time * SAMPLE_RATE as f32).round() as usize).min(source.len());
            sound.extend_from_slice(&source[place(label.start)..place(label.end)]);
        }
        let length = label.end - label.start;
        if let Some(word) = word {
            words.push(TrueWord { text: word.to_string(), start: time, end: time + length, silence: 0.0 });
        } else if label.text.starts_with("<SIL")
            && let Some(last) = words.last_mut()
        {
            last.silence += length;
        }
    }
    (sound, words)
}
