//! A click half a second after the start of each file. AAC has more silence in front of it, which has to go.

use speech_align::{FileAudio, SAMPLE_RATE};

/// When the click begins, in seconds.
fn click(name: &str) -> f32 {
    let path = format!("{}/tests/audio/{name}.m4a", env!("CARGO_MANIFEST_DIR"));
    let sound = FileAudio::open(path).unwrap().collect::<Result<Vec<_>, _>>().unwrap().concat();
    sound.iter().position(|sample| sample.abs() > 0.08).expect("a click") as f32 / SAMPLE_RATE as f32
}

#[test]
fn aac_starts_where_players_start_it() {
    // FFmpeg says it in a list of edits, Apple in a tag.
    for name in ["ffmpeg", "apple", "apple-he"] {
        assert!((click(name) - 0.5).abs() < 0.003, "{name}: {}", click(name));
    }
}

#[test]
fn sound_may_start_later_than_the_file() {
    assert!((click("late") - 0.75).abs() < 0.003, "{}", click("late"));
}
