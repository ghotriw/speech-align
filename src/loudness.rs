//! Finds where the sound of a word stops before a pause. A model knows which word is said, but not how long its last
//! sound lasts: the loudness tells it better. The numbers were found on speakers 1 to 8 of the Buckeye Corpus.

use crate::{Emissions, SAMPLE_RATE};

/// Samples a step: 10 ms.
pub(crate) const STEP: usize = 160;
const STEPS_A_SECOND: f32 = (SAMPLE_RATE / STEP) as f32;
/// How much of the sample before is taken away. It makes hisses at the end of a word louder; more would do so with the
/// noise of a recording too.
const EMPHASIS: f32 = 0.5;
/// Steps of a byte in a decibel.
const FINENESS: f32 = 2.0;

/// Where the end is looked for, in steps before and after the one the model gives. More after it finds the ends of long
/// sounds, but also takes a breath after the word for a part of it.
const BEFORE: usize = 5;
const AFTER: usize = 40;
/// The pause is judged by this many steps after that at most.
const PAUSE: usize = 300;
/// Quiet steps in a row that end a word.
const QUIET: usize = 2;
/// Without this difference between word and pause, in decibels, there is music or noise, and loudness tells nothing.
const CONTRAST: f32 = 6.0;
/// People hear a word end a little after it has become quiet.
const LATER: f32 = 0.015;

/// The loudness of a step of sound: 0 is the loudest, 255 is -127 decibels or less.
pub(crate) fn of(sound: &[f32]) -> u8 {
    let energy: f32 = sound.windows(2).map(|pair| (pair[1] - EMPHASIS * pair[0]).powi(2)).sum();
    (energy / sound.len() as f32).log10().mul_add(-10.0 * FINENESS, 0.0).clamp(0.0, 255.0) as u8
}

/// The end of the word that starts at `start` and ends about `guess`, before the next one at `next`. None if the pause
/// is not quieter than the word.
pub(crate) fn end(emissions: &Emissions, start: f32, guess: f32, next: f32) -> Option<f32> {
    let step = |time: f32| (time * STEPS_A_SECOND) as usize;
    let (first, guess) = (step(start), step(guess));
    let last = step(next).min(guess + PAUSE).min(emissions.steps());
    if last < first + BEFORE || guess < first {
        return None;
    }
    let energy = |step: usize| 10.0_f32.powf(f32::from(emissions.loudness(step)) / (-10.0 * FINENESS));
    let smooth = |step: usize| {
        let around = step.saturating_sub(1)..(step + 2).min(emissions.steps());
        10.0 * (around.clone().map(energy).sum::<f32>() / around.len() as f32).log10()
    };
    let levels: Vec<f32> = (first..last).map(smooth).collect();
    let guess = guess - first;
    let word = part(&levels[..guess.max(3).min(levels.len())], 0.9);
    let pause = part(&levels, 0.05);
    if word - pause < CONTRAST {
        return None;
    }
    let quiet = |at: usize| levels[at] <= (word + pause) / 2.0;
    let from = guess.saturating_sub(BEFORE);
    let until = (guess + AFTER).min(levels.len());
    let mut end = (from..until.saturating_sub(QUIET - 1)).find(|&at| (at..at + QUIET).all(quiet))?;
    if end == from {
        // It was quiet before.
        while end > 1 && quiet(end - 1) {
            end -= 1;
        }
    }
    Some((first + end) as f32 / STEPS_A_SECOND + LATER)
}

/// The value that this share of the others is below.
fn part(values: &[f32], share: f32) -> f32 {
    let mut values = values.to_vec();
    let at = (share * (values.len() - 1) as f32).round() as usize;
    *values.select_nth_unstable_by(at, f32::total_cmp).1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sound of these volumes, a frame of 40 ms each.
    fn sound(volumes: impl IntoIterator<Item = f32>) -> Emissions {
        let mut emissions = Emissions::from_bytes(Vec::new()).unwrap();
        for volume in volumes {
            let sound: Vec<f32> = (0..640).map(|at| volume * (at as f32 * 0.3).sin()).collect();
            emissions.push(&[0.0; 1025], &sound).unwrap();
        }
        emissions
    }

    #[test]
    fn loudness_is_in_decibels() {
        let tone = |volume: f32| (0..160).map(|at| volume * (at as f32 * 0.3).sin()).collect::<Vec<_>>();
        assert_eq!(of(&tone(0.01)) - of(&tone(0.1)), 40);
        assert_eq!(of(&[0.0; 160]), 255);
        assert_eq!(of(&[1.0, -1.0].repeat(80)), 0);
    }

    #[test]
    fn finds_where_it_becomes_quiet() {
        // The word is said from 0.2 to 1 s, and the next one starts at 2 s.
        let word = |frame: usize| if (5..25).contains(&frame) || frame >= 50 { 0.3 } else { 0.001 };
        let emissions = sound((0..75).map(word));
        for guess in [0.8, 0.95, 1.0, 1.04, 1.3] {
            let end = end(&emissions, 0.2, guess, 2.0).unwrap();
            assert!((end - 1.0).abs() < 0.03, "{end} for {guess}");
        }
        // Nothing gets quiet near.
        assert_eq!(end(&emissions, 0.2, 0.3, 2.0), None);
    }

    #[test]
    fn stays_inside_the_recording() {
        // Quiet comes only in the last frame, so every search goes to the end.
        let emissions = sound((0..10).map(|frame| if frame < 9 { 0.3 } else { 0.001 }));
        let times = || (0..=45).map(|step| step as f32 / 100.0);
        for (start, guess) in times().flat_map(|start| times().map(move |guess| (start, guess))) {
            for next in times() {
                if let Some(end) = end(&emissions, start, guess, next) {
                    assert!((start..0.42).contains(&end), "{end} for {start}, {guess}, {next}");
                }
            }
        }
    }

    #[test]
    fn noise_tells_nothing() {
        let emissions = sound((0..50).map(|frame| if frame < 25 { 0.3 } else { 0.2 }));
        assert_eq!(end(&emissions, 0.2, 0.9, 2.0), None);
        assert_eq!(end(&emissions, 1.99, 2.0, 2.0), None);
        assert_eq!(end(&sound([]), 0.0, 0.0, 0.0), None);
    }
}
