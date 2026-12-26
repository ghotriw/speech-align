//! One alignment with the time of every step, for the iPhone app and for `adb shell`.

use std::ffi::{CStr, CString, c_char};
use std::fmt::Write;
use std::time::Instant;

use speech_align::{AlignOptions, FileAudio, Model, ModelOptions, SAMPLE_RATE, Status, align};

type Failure = Box<dyn std::error::Error>;

pub struct Run {
    /// Steps in seconds, as the inside of a JSON object.
    pub report: String,
    /// Start, end and word, a line each; `-` instead of times for a word that is not spoken.
    pub words: String,
}

pub fn run(model: &str, audio: &str, text: &str, options: &ModelOptions) -> Result<Run, Failure> {
    let start = Instant::now();
    let mut model = Model::load(model, options)?;
    let load = start.elapsed().as_secs_f64();
    let text = std::fs::read_to_string(text)?;
    let start = Instant::now();
    let mut blocks = FileAudio::open(audio)?;
    // Seconds of sound given to the model, spent on decoding, and the clock at every minute of sound.
    let (mut sound, mut decoding, mut minutes) = (0.0, 0.0, Vec::new());
    let emissions = model.emissions(std::iter::from_fn(|| {
        let before = Instant::now();
        let block = blocks.next();
        decoding += before.elapsed().as_secs_f64();
        if let Some(Ok(block)) = &block {
            sound += block.len() as f64 / SAMPLE_RATE as f64;
            if sound >= 60.0 * (minutes.len() + 1) as f64 {
                minutes.push(start.elapsed().as_secs_f64());
            }
        }
        block
    }))?;
    let listening = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let found = align(&emissions, &text, &AlignOptions::default())?;
    let aligning = start.elapsed().as_secs_f64();
    let mut words = String::new();
    for word in &found {
        match word.status {
            Status::NotSpoken => writeln!(words, "-\t-\t{}", word.text)?,
            _ => writeln!(words, "{:.2}\t{:.2}\t{}", word.start, word.end, word.text)?,
        }
    }
    let minutes: Vec<String> = minutes.iter().map(|time| format!("{time:.2}")).collect();
    let report = format!(
        "\"sound\": {sound:.1}, \"words\": {}, \"load\": {load:.3}, \"decode\": {decoding:.3}, \"model\": {:.3}, \
         \"viterbi\": {aligning:.3}, \"total\": {:.3}, \"minutes\": [{}]",
        found.len(),
        listening - decoding,
        load + listening + aligning,
        minutes.join(", ")
    );
    Ok(Run { report, words })
}

/// The report, or `"error": "..."`. Writes the words to the file `output`. `phone_bench_free` takes the result back.
///
/// # Safety
/// The four strings must be valid C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phone_bench_run(
    model: *const c_char,
    audio: *const c_char,
    text: *const c_char,
    output: *const c_char,
    window: f32,
    context: f32,
    threads: usize,
) -> *mut c_char {
    let string = |pointer| unsafe { CStr::from_ptr(pointer) }.to_string_lossy();
    let mut options = ModelOptions::default();
    (options.window, options.context, options.threads) = (window, context, threads);
    let result = run(&string(model), &string(audio), &string(text), &options).and_then(|run| {
        std::fs::write(&*string(output), run.words)?;
        Ok(run.report)
    });
    let report = result.unwrap_or_else(|error| format!("\"error\": {:?}", error.to_string()));
    CString::new(report).expect("no zeros in the report").into_raw()
}

/// # Safety
/// `report` must come from `phone_bench_run`, once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phone_bench_free(report: *mut c_char) {
    drop(unsafe { CString::from_raw(report) });
}
