//! cargo run --release -p accuracy --bin emissions -- model.onnx corpus/s0901b corpus/s1001b ...
//!
//! Saves what the model hears in recordings of the Buckeye Corpus to .tmp/emissions/NAME, for
//! `mismatch`. JOBS recordings are read at a time.

use std::path::Path;
use std::sync::Mutex;

use speech_align::{Model, ModelOptions};

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let (model, folders) = arguments.split_first().expect("model and folders");
    let jobs = std::env::var("JOBS").ok().and_then(|jobs| jobs.parse().ok()).unwrap_or(6).min(folders.len());
    std::fs::create_dir_all(".tmp/emissions").expect("folder");
    let queue = Mutex::new(folders.iter());
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                let mut options = ModelOptions::default();
                options.threads = 1;
                let mut model = Model::load(model, &options).expect("model");
                loop {
                    let Some(folder) = queue.lock().unwrap().next().map(Path::new) else { break };
                    let (sound, _) = accuracy::read(folder, f32::MAX, false);
                    let emissions = model.emissions([Ok(sound)]).expect("model");
                    let name = folder.file_name().expect("folder").to_string_lossy();
                    let path = format!(".tmp/emissions/{name}");
                    std::fs::write(path, emissions.bytes()).expect("emissions");
                }
            });
        }
    });
}
