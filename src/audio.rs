//! Decodes a file to 16 kHz mono, block by block.

use std::path::Path;

use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error as DecodeError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatReader, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::RawValue;

use crate::{Error, mp4};

/// Samples a second of the sound the models hear.
pub const SAMPLE_RATE: usize = 16_000;

/// Sample rates of real recordings. The memory for changing a rate grows with it.
const RATES: std::ops::RangeInclusive<usize> = 4_000..=384_000;

/// Blocks of 16 kHz mono samples of an audio file.
pub struct FileAudio {
    format: Box<dyn FormatReader>,
    decoder: Box<dyn AudioDecoder>,
    track: u32,
    interleaved: Vec<f32>,
    /// Samples of the last packet. Packets of one file are alike, but for the last one.
    length: usize,
    rate: Option<(usize, Rate)>,
    finished: bool,
    /// Samples of silence to give first.
    silence: usize,
    /// Samples at the start that are not part of the recording.
    skip: usize,
}

impl std::fmt::Debug for FileAudio {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("FileAudio").field("track", &self.track).finish_non_exhaustive()
    }
}

impl FileAudio {
    /// Opens an MP3, AAC, ALAC, FLAC, Vorbis or WAV file. The sound begins where a player lets it begin, except in AAC
    /// files without a container (`.aac`), which do not say how much silence the encoder has added.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        let stream = MediaSourceStream::new(Box::new(std::fs::File::open(path)?), Default::default());
        let mut hint = Hint::new();
        if let Some(extension) = path.extension().and_then(|extension| extension.to_str()) {
            hint.with_extension(extension);
        }
        let mut format = symphonia::default::get_probe()
            .probe(&hint, stream, Default::default(), Default::default())
            .map_err(Error::decode)?;
        let track = format.default_track(TrackType::Audio).ok_or(Error::NoAudio)?;
        let parameters = track.codec_params.as_ref().and_then(|codec| codec.audio()).ok_or(Error::NoAudio)?;
        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(parameters, &AudioDecoderOptions::default())
            .map_err(Error::decode)?;
        let (track, scale) = (track.id, track.time_base);
        // A damaged header is no reason to refuse a file that can be decoded.
        let (silence, mut skip) = std::fs::File::open(path)
            .and_then(|mut file| mp4::start(&mut file, track))
            .ok()
            .flatten()
            .unwrap_or_default();
        if skip == 0.0
            && let (Some(delay), Some(scale)) = (apple_delay(&mut *format), scale)
        {
            skip = f64::from(delay) * f64::from(scale.numer.get()) / f64::from(scale.denom.get());
        }
        let samples = |seconds: f64| (seconds * SAMPLE_RATE as f64).round() as usize;
        let (silence, skip) = (samples(silence), samples(skip));
        Ok(Self {
            format,
            decoder,
            track,
            interleaved: Vec::new(),
            length: 0,
            rate: None,
            finished: false,
            silence,
            skip,
        })
    }

    fn read(&mut self) -> Result<Option<Vec<f32>>, Error> {
        while !self.finished {
            let packet = match self.format.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => break,
                Err(DecodeError::IoError(error)) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(error) => return Err(Error::decode(error)),
            };
            if packet.track_id != self.track {
                continue;
            }
            let mono = match self.decoder.decode(&packet) {
                Ok(decoded) => {
                    let rate = decoded.spec().rate() as usize;
                    let channels = decoded.num_planes().max(1);
                    decoded.copy_to_vec_interleaved(&mut self.interleaved);
                    if self.rate.as_ref().is_none_or(|(current, _)| *current != rate) {
                        if !RATES.contains(&rate) {
                            return Err(Error::Decode(format!("a sample rate of {rate} Hz").into()));
                        }
                        self.rate = Some((rate, Rate::new(rate)?));
                    }
                    self.length = self.interleaved.len() / channels;
                    self.interleaved
                        .chunks_exact(channels)
                        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
                        .collect()
                }
                // Silence in place of a damaged packet keeps the times after it.
                Err(DecodeError::DecodeError(_)) if self.rate.is_some() => vec![0.0; self.length],
                Err(DecodeError::DecodeError(_)) => continue,
                Err(error) => return Err(Error::decode(error)),
            };
            let converted = self.rate.as_mut().expect("set above").1.convert(&mono, false)?;
            if !converted.is_empty() {
                return Ok(Some(converted));
            }
        }
        if !self.finished {
            self.finished = true;
            if let Some((_, rate)) = &mut self.rate {
                return rate.convert(&[], true).map(Some);
            }
        }
        Ok(None)
    }
}

impl Iterator for FileAudio {
    type Item = Result<Vec<f32>, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.silence > 0 {
            let silence = self.silence.min(SAMPLE_RATE);
            self.silence -= silence;
            return Some(Ok(vec![0.0; silence]));
        }
        loop {
            let mut block = match self.read().transpose()? {
                Ok(block) => block,
                Err(error) => return Some(Err(error)),
            };
            let skipped = self.skip.min(block.len());
            self.skip -= skipped;
            block.drain(..skipped);
            if skipped == 0 || !block.is_empty() {
                return Some(Ok(block));
            }
        }
    }
}

/// Samples that Apple's encoder says it has added, in a tag such as " 00000000 00000840 000001CA ...".
fn apple_delay(format: &mut dyn FormatReader) -> Option<u32> {
    let mut metadata = format.metadata();
    let tags = &metadata.skip_to_latest()?.media.tags;
    let tag = tags.iter().find(|tag| tag.raw.key == "com.apple.iTunes:iTunSMPB")?;
    let RawValue::String(value) = &tag.raw.value else { return None };
    u32::from_str_radix(value.split_whitespace().nth(1)?, 16).ok()
}

/// Changes the sample rate of a stream and keeps its times.
struct Rate {
    resampler: Option<Fft<f32>>,
    from: usize,
    waiting: Vec<f32>,
    /// Silence the resampler puts first, still to be dropped.
    delay: usize,
    taken: usize,
    given: usize,
}

impl Rate {
    fn new(from: usize) -> Result<Self, Error> {
        let resampler = if from == SAMPLE_RATE {
            None
        } else {
            let made = Fft::new(from, SAMPLE_RATE, 1024, 1, FixedSync::Both);
            Some(made.map_err(Error::resample)?)
        };
        let delay = resampler.as_ref().map_or(0, |resampler| resampler.output_delay());
        Ok(Self { resampler, from, waiting: Vec::new(), delay, taken: 0, given: 0 })
    }

    /// `last`: nothing follows, so what is still inside comes out too.
    fn convert(&mut self, samples: &[f32], last: bool) -> Result<Vec<f32>, Error> {
        let Some(resampler) = &mut self.resampler else { return Ok(samples.to_vec()) };
        self.waiting.extend_from_slice(samples);
        self.taken += samples.len();
        // In u64: with 32 bits this overflows after six seconds.
        let total = (self.taken as u64 * SAMPLE_RATE as u64).div_ceil(self.from as u64) as usize;
        let (mut result, mut used) = (Vec::new(), 0);
        loop {
            let size = resampler.input_frames_next();
            if self.waiting.len() - used < size {
                if !last || self.given + result.len() >= total {
                    break;
                }
                self.waiting.resize(used + size, 0.0);
            }
            let input = InterleavedSlice::new(&self.waiting[used..used + size], 1, size).map_err(Error::resample)?;
            let output = resampler.process(&input, None).map_err(Error::resample)?.take_data();
            used += size;
            let dropped = self.delay.min(output.len());
            self.delay -= dropped;
            result.extend_from_slice(&output[dropped..]);
        }
        self.waiting.drain(..used);
        if last {
            result.truncate(total - self.given.min(total));
        }
        self.given += result.len();
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_stereo_file() {
        // Half a second of silence, then a tone in the left channel only: 44.1 kHz, 16 bits.
        let (rate, frames) = (44_100_u32, 44_100_u32);
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + frames * 4).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        [1_u16, 2].iter().for_each(|value| wav.extend_from_slice(&value.to_le_bytes()));
        [rate, rate * 4].iter().for_each(|value| wav.extend_from_slice(&value.to_le_bytes()));
        [4_u16, 16].iter().for_each(|value| wav.extend_from_slice(&value.to_le_bytes()));
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(frames * 4).to_le_bytes());
        for frame in 0..frames {
            let left = if frame < frames / 2 { 0.0 } else { (frame as f32 * 0.1).sin() * 20_000.0 };
            wav.extend_from_slice(&(left as i16).to_le_bytes());
            wav.extend_from_slice(&0_i16.to_le_bytes());
        }
        let path = std::env::temp_dir().join(format!("speech-align-{}.wav", std::process::id()));
        std::fs::write(&path, wav).unwrap();
        let sound = FileAudio::open(&path).unwrap().collect::<Result<Vec<_>, _>>().unwrap().concat();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(sound.len(), SAMPLE_RATE);
        let loudest = |part: &[f32]| part.iter().fold(0.0_f32, |most, sample| most.max(sample.abs()));
        assert!(loudest(&sound[..SAMPLE_RATE / 2 - 200]) < 0.01);
        let tone = loudest(&sound[SAMPLE_RATE / 2 + 200..]);
        assert!((0.28..0.33).contains(&tone), "half of 20000 / 32768: {tone}");
    }

    #[test]
    fn a_file_without_audio_is_an_error() {
        assert!(matches!(FileAudio::open("no such file"), Err(Error::Io(_))));
        assert!(matches!(FileAudio::open(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")), Err(Error::Decode(_))));
    }

    #[test]
    fn resampling_keeps_length_and_time() {
        for from in [8_000, 22_050, 44_100, 48_000] {
            // One click at 0.5 s of a second, fed in uneven blocks.
            let mut source = vec![0.0; from];
            source[from / 2] = 1.0;
            let mut rate = Rate::new(from).unwrap();
            let mut result = Vec::new();
            for block in source.chunks(1152) {
                result.extend(rate.convert(block, false).unwrap());
            }
            result.extend(rate.convert(&[], true).unwrap());
            assert_eq!(result.len(), SAMPLE_RATE, "{from}");
            let peak = (0..result.len()).max_by(|&a, &b| result[a].total_cmp(&result[b])).unwrap();
            assert!(peak.abs_diff(SAMPLE_RATE / 2) <= 1, "{from}: {peak}");
        }
    }
}
