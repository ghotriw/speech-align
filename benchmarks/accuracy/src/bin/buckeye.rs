//! cargo run --release -p accuracy --bin buckeye -- model.onnx corpus/s0901b corpus/s1001b ...
//!
//! Compares the times of words with the labels made by hand in the Buckeye Corpus. The interviewer is cut out, or stays
//! with RAW=1 as speech the text does not have. SECONDS takes only the start of every recording; WINDOW, CONTEXT and
//! JOBS (recordings at a time, a thread each) change how it runs. OUT is a folder for the errors of every word.

use std::path::Path;
use std::sync::Mutex;

use accuracy::TrueWord;
use speech_align::{AlignOptions, Model, ModelOptions, Status, align};

/// Errors of the start and the end of every word in seconds, and the silence after it. None for a word taken as not said.
fn measure(model: &mut Model, folder: &Path, seconds: f32, raw: bool) -> Vec<Option<(f32, f32, f32)>> {
    let (sound, truth) = accuracy::read(folder, seconds, raw);
    let (mut text, mut places) = (String::new(), Vec::new());
    for word in &truth {
        places.push(text.len());
        text.push_str(&word.text);
        text.push(' ');
    }
    let emissions = model.emissions([Ok(sound)]).expect("model");
    let words = align(&emissions, &text, &AlignOptions::default()).expect("alignment");
    let measure = |(index, truth): (usize, &TrueWord)| {
        let next = places.get(index + 1).copied().unwrap_or(text.len());
        let mut parts = words.iter().filter(|word| (places[index]..next).contains(&word.range.start));
        let first = parts.next().expect("every word is aligned");
        let last = parts.next_back().unwrap_or(first);
        let said = first.status != Status::NotSpoken && last.status != Status::NotSpoken;
        said.then_some((first.start - truth.start, last.end - truth.end, truth.silence))
    };
    let errors: Vec<_> = truth.iter().enumerate().map(measure).collect();
    if let Ok(out) = std::env::var("OUT") {
        let line = |(truth, error): (&TrueWord, &Option<(f32, f32, f32)>)| {
            let errors = error.map_or("-\t-".to_string(), |(start, end, _)| format!("{start:.3}\t{end:.3}"));
            format!("{}\t{:.3}\t{errors}\n", truth.text, truth.silence)
        };
        let lines: String = truth.iter().zip(&errors).map(line).collect();
        let name = folder.file_name().expect("folder").to_string_lossy();
        std::fs::write(Path::new(&out).join(format!("{name}.tsv")), lines).expect("OUT is a folder");
    }
    errors
}

fn report(name: &str, errors: &mut [f32]) {
    if errors.is_empty() {
        return;
    }
    errors.sort_unstable_by(f32::total_cmp);
    let shift = errors[errors.len() / 2];
    let share = |far: f32, shift: f32| {
        100.0 * errors.iter().filter(|error| (*error - shift).abs() > far).count() as f32 / errors.len() as f32
    };
    let mut sizes: Vec<f32> = errors.iter().map(|error| error.abs()).collect();
    sizes.sort_unstable_by(f32::total_cmp);
    println!(
        "  {name:16} {:5} words, median error {:3.0} ms, usually {:+4.0} ms; further than 100 ms from that {:5.2} %; >200 ms {:5.2} %; >500 ms {:5.2} %",
        errors.len(),
        sizes[sizes.len() / 2] * 1000.0,
        shift * 1000.0,
        share(0.1, shift),
        share(0.2, 0.0),
        share(0.5, 0.0)
    );
}

fn main() {
    let number = |name: &str, or: f32| std::env::var(name).ok().and_then(|value| value.parse().ok()).unwrap_or(or);
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let (model, folders) = arguments.split_first().expect("model and folders");
    let mut options = ModelOptions::default();
    options.window = number("WINDOW", options.window);
    options.context = number("CONTEXT", options.context);
    options.threads = 1;
    let (seconds, raw) = (number("SECONDS", f32::MAX), number("RAW", 0.0) != 0.0);
    let (queue, errors) = (Mutex::new(folders.iter()), Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for _ in 0..(number("JOBS", 6.0) as usize).min(folders.len()) {
            scope.spawn(|| {
                let mut model = Model::load(model, &options).expect("model");
                loop {
                    let Some(folder) = queue.lock().unwrap().next() else { break };
                    let measured = measure(&mut model, Path::new(folder), seconds, raw);
                    errors.lock().unwrap().extend(measured);
                }
            });
        }
    });
    let measured = errors.into_inner().unwrap();
    let errors: Vec<_> = measured.iter().flatten().collect();
    println!(
        "window {} s, context {} s{}",
        options.window,
        options.context,
        if raw { ", other speech left in" } else { "" }
    );
    let skipped = measured.len() - errors.len();
    println!(
        "  taken as not said {skipped} of {} words, {:.2} %",
        measured.len(),
        100.0 * skipped as f32 / measured.len() as f32
    );
    report("start", &mut errors.iter().map(|error| error.0).collect::<Vec<_>>());
    report("end", &mut errors.iter().map(|error| error.1).collect::<Vec<_>>());
    report(
        "end before pause",
        &mut errors.iter().filter(|error| error.2 > 0.4).map(|error| error.1).collect::<Vec<_>>(),
    );
}
