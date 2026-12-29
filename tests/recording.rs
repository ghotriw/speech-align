//! From the audio file to the times, with a real model:
//! MODEL=models/conformer-ctc-small-en-int8.onnx cargo test --release --test recording -- --ignored

use speech_align::{AlignOptions, AlignedWord, Error, Model, ModelOptions, Status, align, align_file};

const RECORDING: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/recording.wav");
const TEXT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/recording.txt");

/// When some words begin. The two models agree on them to 0.07 s.
const EXPECTED: [(&str, f32); 10] = [
    ("God", 0.29),
    ("consequence", 1.35),
    ("punished", 3.48),
    ("lovely", 5.12),
    ("dishonoured", 7.99),
    ("parent", 9.87),
    ("race", 11.4),
    ("mortals", 12.75),
    ("finally", 14.07),
    ("heaven", 15.88),
];

fn model() -> Model {
    let path = std::env::var("MODEL").expect("MODEL is the path of a model");
    Model::load(path, &ModelOptions::default()).unwrap()
}

fn text() -> String {
    std::fs::read_to_string(TEXT).unwrap()
}

/// When a word begins, the first time it is in the text.
fn start(words: &[AlignedWord], text: &str) -> f32 {
    words.iter().find(|word| word.text == text).unwrap().start
}

#[test]
#[ignore = "needs a model and examples/recording.wav"]
fn finds_every_word() {
    let words = align_file(&mut model(), RECORDING, &text(), &AlignOptions::default()).unwrap();
    assert_eq!(words.len(), 48);
    assert!(words.iter().all(|word| word.status == Status::Aligned && word.start < word.end));
    assert!(words.windows(2).all(|two| two[0].end <= two[1].start + 0.001));
    for (word, expected) in EXPECTED {
        let start = start(&words, word);
        assert!((start - expected).abs() < 0.15, "{word}: {start} instead of {expected}");
    }
}

#[test]
#[ignore = "needs a model and examples/recording.wav"]
fn leaves_out_what_is_not_said() {
    let unsaid = "Nobody in this recording ever mentions seventeen purple elephants dancing slowly around the harbour.";
    let text = text().replace("to connect", &format!("{unsaid} to connect"));
    let words = align_file(&mut model(), RECORDING, &text, &AlignOptions::default()).unwrap();
    let skipped: Vec<&str> =
        words.iter().filter(|word| word.status == Status::NotSpoken).map(|word| word.text.as_str()).collect();
    assert_eq!(skipped, unsaid.trim_end_matches('.').split(' ').collect::<Vec<_>>());
    for (word, expected) in EXPECTED {
        assert!((start(&words, word) - expected).abs() < 0.15, "{word}");
    }
}

#[test]
#[ignore = "needs a model and examples/recording.wav"]
fn tells_what_it_cannot_read_also_where_nothing_is_said() {
    let unsaid = "Nobody in this recording Привет 東京 ever mentions seventeen purple elephants.";
    let text = text().replace("to connect", &format!("{unsaid} to connect"));
    let words = align_file(&mut model(), RECORDING, &text, &AlignOptions::default()).unwrap();
    let unreadable: Vec<_> = words.iter().filter(|word| !word.is_readable).collect();
    assert_eq!(unreadable.iter().map(|word| word.text.as_str()).collect::<Vec<_>>(), ["Привет", "東京"]);
    assert!(unreadable.iter().all(|word| word.status == Status::NotSpoken));
}

#[test]
#[ignore = "needs a model and examples/recording.wav"]
fn hears_nothing_in_silence() {
    let mut model = model();
    let emissions = model.emissions([Ok(vec![0.0; 160_000])]).unwrap();
    let words = align(&emissions, &text(), &AlignOptions::default()).unwrap();
    assert!(words.iter().all(|word| word.status == Status::NotSpoken));
}

#[test]
fn refuses_what_is_not_a_model() {
    let load = |path: &str| Model::load(path, &ModelOptions::default()).unwrap_err();
    // A backend that is there says that the file is no model; one that is not cannot even try.
    let answer = |error: Error, tried: bool| match error {
        Error::Model(_) => assert!(tried),
        Error::Unsupported => assert!(!tried),
        other => panic!("{other:?}"),
    };
    answer(load("no such folder.mlmodelc"), cfg!(all(target_vendor = "apple", feature = "core-ml")));
    answer(load(TEXT), cfg!(feature = "onnx"));
}
