//! The log mel spectrum the Conformer hears, as NVIDIA NeMo makes it.

use std::f32::consts::PI;
use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};

use crate::SAMPLE_RATE;

pub(crate) const BANDS: usize = 80;
/// Samples from one column of the spectrum to the next.
pub(crate) const STEP: usize = 160;
const SIZE: usize = 512;
const HEARD: usize = 400;
/// The model does not hear quiet speech, so every piece of sound is made as loud as this.
const LOUDNESS: f32 = 0.1;
const MOST_GAIN: f32 = 100.0;

pub(crate) struct Mel {
    transform: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    /// The weights of the frequencies in every band.
    bands: Vec<Vec<(usize, f32)>>,
}

impl Mel {
    pub fn new() -> Self {
        let window = (0..HEARD).map(|at| 0.5 - 0.5 * (2.0 * PI * at as f32 / (HEARD - 1) as f32).cos()).collect();
        // Slaney's scale: even up to 1000 Hz, logarithmic above.
        let step = 6.4_f64.ln() / 27.0;
        let hertz = |mel: f64| if mel < 15.0 { mel * 200.0 / 3.0 } else { 1000.0 * ((mel - 15.0) * step).exp() };
        let highest = 15.0 + (SAMPLE_RATE as f64 / 2000.0).ln() / step;
        let edges: Vec<f64> = (0..BANDS + 2).map(|edge| hertz(highest * edge as f64 / (BANDS + 1) as f64)).collect();
        let band = |edges: &[f64]| {
            let weight = |bin: usize| {
                let frequency = (bin * SAMPLE_RATE) as f64 / SIZE as f64;
                let rising = (frequency - edges[0]) / (edges[1] - edges[0]);
                let falling = (edges[2] - frequency) / (edges[2] - edges[1]);
                (bin, (rising.min(falling).max(0.0) * 2.0 / (edges[2] - edges[0])) as f32)
            };
            (0..=SIZE / 2).map(weight).filter(|(_, weight)| *weight > 0.0).collect()
        };
        Self {
            transform: RealFftPlanner::new().plan_fft_forward(SIZE),
            window,
            bands: edges.windows(3).map(band).collect(),
        }
    }

    /// `BANDS` rows of a column for every 10 ms.
    pub fn features(&self, sound: &[f32]) -> Vec<f32> {
        let columns = sound.len() / STEP;
        let loudness = (sound.iter().map(|sample| sample * sample).sum::<f32>() / sound.len().max(1) as f32).sqrt();
        let gain = (LOUDNESS / (loudness + 1e-9)).min(MOST_GAIN);
        let sample = |at: isize| usize::try_from(at).ok().and_then(|at| sound.get(at)).copied().unwrap_or(0.0) * gain;
        let mut input = self.transform.make_input_vec();
        let mut output = self.transform.make_output_vec();
        let mut result = vec![0.0; BANDS * columns];
        for column in 0..columns {
            input.fill(0.0);
            let first = (column * STEP) as isize - (HEARD / 2) as isize;
            for (at, weight) in self.window.iter().enumerate() {
                let place = first + at as isize;
                // Higher frequencies are raised.
                let before = if place == 0 { 0.0 } else { sample(place - 1) };
                input[(SIZE - HEARD) / 2 + at] = (sample(place) - 0.97 * before) * weight;
            }
            self.transform.process(&mut input, &mut output).expect("the sizes are the transform's own");
            for (band, weights) in self.bands.iter().enumerate() {
                let power: f32 = weights.iter().map(|&(bin, weight)| output[bin].norm_sqr() * weight).sum();
                result[band * columns + column] = (power + 2.0_f32.powi(-24)).ln();
            }
        }
        for row in result.chunks_mut(columns.max(1)) {
            let mean = row.iter().sum::<f32>() / row.len() as f32;
            let spread = row.iter().map(|value| (value - mean).powi(2)).sum::<f32>() / (row.len().max(2) - 1) as f32;
            row.iter_mut().for_each(|value| *value = (*value - mean) / (spread.sqrt() + 1e-5));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tone_is_loudest_in_its_band() {
        // A tone in the second half of a second.
        let tone = |at: usize| if at < 8000 { 0.0 } else { (2.0 * PI * 1000.0 * at as f32 / 16_000.0).sin() };
        let features = Mel::new().features(&(0..16_000).map(tone).collect::<Vec<_>>());
        assert_eq!(features.len(), BANDS * 100);
        let rise = |band: usize| features[band * 100 + 75] - features[band * 100 + 25];
        // 1000 Hz is 15 of 45.2 mel, in the 27th band.
        assert!(rise(26) > 1.5, "{}", rise(26));
    }

    #[test]
    fn loudness_does_not_matter() {
        let sound: Vec<f32> = (0..16_000).map(|at| ((at * at) as f32 * 0.001).sin() * 0.3).collect();
        let quiet: Vec<f32> = sound.iter().map(|sample| sample * 0.01).collect();
        let (loud, quiet) = (Mel::new().features(&sound), Mel::new().features(&quiet));
        assert!(loud.iter().zip(&quiet).all(|(a, b)| (a - b).abs() < 0.01));
        assert!(Mel::new().features(&[0.0; 16_000]).iter().all(|value| value.is_finite()));
    }
}
