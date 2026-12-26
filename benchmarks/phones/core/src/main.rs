//! phone-bench MODEL AUDIO TEXT WINDOW CONTEXT THREADS OUTPUT, for `adb shell`; memory is read from /proc.

use speech_align::ModelOptions;

/// A line of /proc/self/status in MiB.
fn memory(name: &str) -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find_map(|line| line.strip_prefix(name)).unwrap_or(": 0 kB");
    line.trim_start_matches(':').trim().trim_end_matches(" kB").parse::<f64>().unwrap_or(0.0) / 1024.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [model, audio, text, window, context, threads, output] = arguments.as_slice() else {
        return Err("usage: phone-bench MODEL AUDIO TEXT WINDOW CONTEXT THREADS OUTPUT".into());
    };
    let options = ModelOptions {
        window: window.parse()?,
        context: context.parse()?,
        threads: threads.parse()?,
        ..Default::default()
    };
    let run = phone_bench::run(model, audio, text, &options)?;
    std::fs::write(output, run.words)?;
    println!(
        "{{\"engine\": \"rust {window}+{context} x{threads}\", {}, \"peak\": {:.0}, \"after\": {:.0}}}",
        run.report,
        memory("VmHWM"),
        memory("VmRSS")
    );
    Ok(())
}
