//! cargo run --release -p accuracy --bin mismatch -- conformer corpus/s0901b corpus/s1001b ...
//!
//! What happens when the text and the recording differ, with `wav2vec2` or `conformer`. Words are taken out of recordings of the Buckeye Corpus, or out
//! of their texts, by cutting what `emissions` saved. SKIP and SYMBOL change the cost of a skip (SKIP=inf
//! looks for every word), ROUNDS the number of random places.
//!
//! Printed for every kind of difference, over all recordings:
//! - words both written and said: the share taken as not said (false skips), then the share whose start is wrong by
//!   0.2 and 0.5 s, and by 0.5 s or skipped;
//! - words written but not said: the share found out (recall), and how many of all the words taken as not said are
//!   really not said (precision).

use std::ops::Range;
use std::path::Path;
use std::sync::Mutex;

use speech_align::{AlignOptions, Emissions, Kind, Status, align};

/// A word with its piece of the recording, which lasts until the next word.
#[derive(Clone)]
struct Word {
    text: String,
    /// Which recording, and the frames in it.
    source: usize,
    frames: Range<usize>,
    /// Seconds from the start of the frames to the start of the word.
    delay: f32,
    said: bool,
    written: bool,
}

struct Recording {
    emissions: Emissions,
    words: Vec<Word>,
}

fn load(kind: Kind, source: usize, folder: &Path) -> Recording {
    let name = folder.file_name().expect("folder").to_string_lossy();
    let bytes = std::fs::read(format!(".tmp/emissions/{name}.{kind:?}")).expect("run `emissions` first");
    let emissions = Emissions::from_bytes(kind, bytes).expect("saved by this version");
    let (total, frame) = (emissions.frames(), kind.frame_seconds());
    let truth = accuracy::read(folder, f32::MAX, false).1;
    let first = |start: f32| ((start / frame) as usize).min(total);
    let word = |(index, word): (usize, &accuracy::TrueWord)| {
        let start = first(word.start);
        Word {
            text: word.text.clone(),
            source,
            frames: start..truth.get(index + 1).map_or(total, |next| first(next.start)),
            delay: word.start - start as f32 * frame,
            said: true,
            written: true,
        }
    };
    Recording { emissions, words: truth.iter().enumerate().map(word).collect() }
}

/// Random numbers that are the same in every run.
struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % limit.max(1)
    }
}

#[derive(Clone, Copy)]
enum Side {
    Recording,
    Text,
}

#[derive(Clone, Copy)]
enum Difference {
    None,
    /// One side lacks `count` passages of `words` words.
    Lacks {
        side: Side,
        count: usize,
        words: usize,
    },
    /// A phrase of so many words is put in 12 places, and one side lacks six of them.
    Phrase {
        side: Side,
        words: usize,
    },
    /// One side lacks the first 1000 words, which come from another recording.
    Chapter {
        side: Side,
    },
}

const KINDS: [(&str, Difference); 17] = {
    use Difference::*;
    use Side::*;
    [
        ("no difference", None),
        ("text lacks 3 x 60 words", Lacks { side: Text, count: 3, words: 60 }),
        ("text lacks 300 words", Lacks { side: Text, count: 1, words: 300 }),
        ("recording lacks 3 x 60 words", Lacks { side: Recording, count: 3, words: 60 }),
        ("recording lacks 300 words", Lacks { side: Recording, count: 1, words: 300 }),
        ("phrase of 4 not said in 6 of 12", Phrase { side: Recording, words: 4 }),
        ("phrase of 12 not said in 6 of 12", Phrase { side: Recording, words: 12 }),
        ("phrase of 4 not written in 6 of 12", Phrase { side: Text, words: 4 }),
        ("phrase of 12 not written in 6 of 12", Phrase { side: Text, words: 12 }),
        ("recording lacks 20 x 1 word", Lacks { side: Recording, count: 20, words: 1 }),
        ("recording lacks 10 x 2 words", Lacks { side: Recording, count: 10, words: 2 }),
        ("recording lacks 10 x 5 words", Lacks { side: Recording, count: 10, words: 5 }),
        ("recording lacks 5 x 15 words", Lacks { side: Recording, count: 5, words: 15 }),
        ("text lacks 20 x 1 word", Lacks { side: Text, count: 20, words: 1 }),
        ("text lacks 10 x 5 words", Lacks { side: Text, count: 10, words: 5 }),
        ("1000 other words written in front", Chapter { side: Recording }),
        ("1000 other words said in front", Chapter { side: Text }),
    ]
};

fn leave_out(word: &mut Word, side: Side) {
    match side {
        Side::Recording => word.said = false,
        Side::Text => word.written = false,
    }
}

fn change(own: &[Word], other: &[Word], difference: Difference, random: &mut Random) -> Vec<Word> {
    let mut words = own.to_vec();
    match difference {
        Difference::None => {}
        Difference::Lacks { side, count, words: length } => {
            // One passage in every part of the recording, away from its edges so that passages do not touch.
            let part = words.len() / count;
            for index in 0..count {
                let start = index * part + 1 + random.below(part.saturating_sub(length + 2));
                words[start..start + length].iter_mut().for_each(|word| leave_out(word, side));
            }
        }
        Difference::Phrase { side, words: length } => {
            let start = random.below(words.len() - length);
            let phrase = words[start..start + length].to_vec();
            let part = words.len() / 12;
            let mut order: Vec<usize> = (0..12).collect();
            (1..12).rev().for_each(|last| order.swap(last, random.below(last + 1)));
            for index in (0..12).rev() {
                let mut phrase = phrase.clone();
                if order[index] < 6 {
                    phrase.iter_mut().for_each(|word| leave_out(word, side));
                }
                let place = index * part + random.below(part);
                words.splice(place..place, phrase);
            }
        }
        Difference::Chapter { side } => {
            let mut chapter: Vec<Word> = other.iter().take(1000).cloned().collect();
            chapter.iter_mut().for_each(|word| leave_out(word, side));
            words.splice(0..0, chapter);
        }
    }
    words
}

#[derive(Default, Clone, Copy)]
struct Counts {
    said: usize,
    skipped: usize,
    far: usize,
    very_far: usize,
    unsaid: usize,
    found: usize,
    failed: usize,
}

fn measure(recordings: &[Recording], words: &[Word], options: &AlignOptions, counts: &mut Counts) {
    let kind = recordings[0].emissions.kind();
    let symbols = kind.symbols();
    let (mut bytes, mut text, mut truth) = (Vec::new(), String::new(), Vec::new());
    for word in words {
        let start = (bytes.len() / symbols) as f32 * kind.frame_seconds() + word.delay;
        if word.said {
            let Range { start, end } = word.frames;
            bytes.extend_from_slice(&recordings[word.source].emissions.bytes()[start * symbols..end * symbols]);
        }
        if word.written {
            truth.push((text.len(), word.said.then_some(start)));
            text.push_str(&word.text);
            text.push(' ');
        }
    }
    let Ok(aligned) = align(&Emissions::from_bytes(kind, bytes).expect("whole frames"), &text, options) else {
        counts.failed += 1;
        return;
    };
    let mut aligned = aligned.iter();
    for (place, start) in truth {
        let word = aligned.find(|word| word.range.start >= place).expect("every word is aligned");
        let skipped = word.status == Status::NotSpoken;
        if let Some(start) = start {
            let error = (word.start - start).abs();
            counts.said += 1;
            counts.skipped += usize::from(skipped);
            counts.far += usize::from(!skipped && error > 0.2);
            counts.very_far += usize::from(!skipped && error > 0.5);
        } else {
            counts.unsaid += 1;
            counts.found += usize::from(skipped);
        }
    }
}

fn main() {
    let number = |name: &str| std::env::var(name).ok().and_then(|value| value.parse::<f32>().ok());
    let usual = AlignOptions::default();
    let options = AlignOptions { skip_penalty: number("SKIP"), skip_symbol_penalty: number("SYMBOL"), ..usual };
    let rounds = number("ROUNDS").unwrap_or(3.0) as usize;
    let mut arguments = std::env::args().skip(1);
    let kind = match arguments.next().as_deref() {
        Some("wav2vec2") => Kind::Wav2Vec2,
        Some("conformer") => Kind::Conformer,
        _ => panic!("the model comes first: wav2vec2 or conformer"),
    };
    let folders: Vec<String> = arguments.collect();
    let mut recordings: Vec<Recording> = Vec::new();
    for folder in &folders {
        let recording = load(kind, recordings.len(), Path::new(folder));
        // 300 words are taken out of some.
        if recording.words.len() >= 500 {
            recordings.push(recording);
        } else {
            println!("{folder} is left out: {} words", recording.words.len());
        }
    }
    let queue = Mutex::new((0..KINDS.len() * recordings.len()).collect::<Vec<_>>());
    let totals = Mutex::new([Counts::default(); KINDS.len()]);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                while let Some(job) = { queue.lock().unwrap().pop() } {
                    let (kind, index) = (job % KINDS.len(), job / KINDS.len());
                    let other = &recordings[(index + 1) % recordings.len()];
                    let mut random = Random(job as u64);
                    let mut counts = Counts::default();
                    for _ in 0..if kind == 0 { 1 } else { rounds } {
                        let words = change(&recordings[index].words, &other.words, KINDS[kind].1, &mut random);
                        measure(&recordings, &words, &options, &mut counts);
                    }
                    let total = &mut totals.lock().unwrap()[kind];
                    total.said += counts.said;
                    total.skipped += counts.skipped;
                    total.far += counts.far;
                    total.very_far += counts.very_far;
                    total.unsaid += counts.unsaid;
                    total.found += counts.found;
                    total.failed += counts.failed;
                }
            });
        }
    });
    println!("{} recordings, {kind:?}", recordings.len());
    println!(
        "{:36} {:>7} {:>7} {:>7} {:>7} {:>9} | {:>7} {:>7} {:>7} {:>6}",
        "", "said", "skipped", ">200 ms", ">500 ms", "or skipped", "unsaid", "found", "precise", "failed"
    );
    for ((name, _), counts) in KINDS.iter().zip(totals.into_inner().unwrap()) {
        let share = |part: usize, all: usize| {
            if all == 0 { "-".to_string() } else { format!("{:.2}%", 100.0 * part as f32 / all as f32) }
        };
        println!(
            "{name:36} {:7} {:>7} {:>7} {:>7} {:>9} | {:7} {:>7} {:>7} {:6}",
            counts.said,
            share(counts.skipped, counts.said),
            share(counts.far, counts.said - counts.skipped),
            share(counts.very_far, counts.said - counts.skipped),
            share(counts.very_far + counts.skipped, counts.said),
            counts.unsaid,
            share(counts.found, counts.unsaid),
            share(counts.found, counts.found + counts.skipped),
            counts.failed
        );
    }
}
