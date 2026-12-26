//! cargo run --release --example align -- model.onnx recording.mp3 text.txt
//!
//! Prints start, end, score, word and, unless it is aligned, its status. WINDOW, CONTEXT and THREADS change the options.

use speech_align::{AlignOptions, Emissions, FileAudio, Model, ModelOptions, Status, align};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let [model, audio, text] = paths.as_slice() else { return Err("usage: align MODEL AUDIO TEXT".into()) };
    let number = |name: &str, or: f32| std::env::var(name).ok().and_then(|value| value.parse().ok()).unwrap_or(or);
    let usual = ModelOptions::default();
    let options = ModelOptions {
        window: number("WINDOW", usual.window),
        context: number("CONTEXT", usual.context),
        threads: number("THREADS", usual.threads as f32) as usize,
        ..usual
    };
    let text = std::fs::read_to_string(text)?;
    let start = Instant::now();
    let mut model = Model::load(model, &options)?;
    let loaded = start.elapsed();
    let emissions = model.emissions(FileAudio::open(audio)?)?;
    let heard = start.elapsed();
    let words = align(&emissions, &text, &AlignOptions::default())?;
    let done = start.elapsed();
    for word in &words {
        let status = match word.status {
            Status::Aligned => "",
            Status::Estimated => "\testimated",
            Status::NotSpoken => "\tnot spoken",
        };
        println!("{:.2}\t{:.2}\t{:.2}\t{}{status}", word.start, word.end, word.score, word.text);
    }
    let seconds = emissions.frames() as f32 * Emissions::FRAME_SECONDS;
    eprintln!(
        "{seconds:.0} s of sound, {} words; load {:.2} s, model {:.2} s ({:.0}x), alignment {:.3} s",
        words.len(),
        loaded.as_secs_f32(),
        (heard - loaded).as_secs_f32(),
        seconds / (heard - loaded).as_secs_f32(),
        (done - heard).as_secs_f32()
    );
    Ok(())
}
