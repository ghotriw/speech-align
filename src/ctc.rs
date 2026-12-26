//! Finds the most probable way to say the text in the probabilities of the letters.

use std::collections::HashMap;
use std::ops::Range;

use crate::text::Word;
use crate::{Emissions, Error};

/// How a text is looked for in what the model heard. The defaults were measured; there is seldom a reason to change them.
#[derive(Debug, Clone)]
pub struct AlignOptions {
    /// Seconds around the place where a word was heard in which it is looked for.
    pub search: f32,
    /// Between words any sound may stand at this cost a frame: music, or speech the text does not have. None: what
    /// suits the model.
    pub other_sound_penalty: Option<f32>,
    /// What it costs to take a passage of the text as not said, whatever its length. Infinity looks for every word.
    pub skip_penalty: Option<f32>,
    /// What it costs besides for every symbol of the passage: a letter or a part of a word.
    pub skip_symbol_penalty: Option<f32>,
}

impl AlignOptions {
    fn check(&self) -> Result<(), Error> {
        if !(self.search > 0.0 && self.search.is_finite()) {
            return Err(Error::InvalidOption("search"));
        }
        for (name, cost) in [
            ("other_sound_penalty", self.other_sound_penalty),
            ("skip_penalty", self.skip_penalty),
            ("skip_symbol_penalty", self.skip_symbol_penalty),
        ] {
            if cost.is_some_and(|cost| cost.is_nan() || cost < 0.0) {
                return Err(Error::InvalidOption(name));
            }
        }
        Ok(())
    }
}

impl Default for AlignOptions {
    fn default() -> Self {
        Self { search: 5.0, other_sound_penalty: None, skip_penalty: None, skip_symbol_penalty: None }
    }
}

/// The largest search, in steps of 2 bits: 250 MB.
const MOST_STEPS: usize = 1_000_000_000;
const NEVER: f64 = f64::NEG_INFINITY;

/// What the sound is at one place of the text.
#[derive(Clone, Copy, PartialEq)]
enum State {
    /// Nothing between two words, or sound the text does not have.
    Between,
    Blank,
    Symbol(usize),
}

/// What became of a word.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Found {
    Said {
        start: f32,
        end: f32,
        score: f32,
        /// Letters of the last symbol.
        last: usize,
    },
    NotSaid,
    /// It has no letters the model knows.
    Unreadable,
}

pub(crate) fn align(emissions: &Emissions, words: &[Word], options: &AlignOptions) -> Result<Vec<Found>, Error> {
    options.check()?;
    let frames = emissions.frames();
    if frames == 0 {
        return Err(Error::TooShort);
    }
    let profile = emissions.kind().profile();
    let vocabulary = (profile.vocabulary)();
    let seconds = emissions.kind().frame_seconds();
    let skip_symbol = f64::from(options.skip_symbol_penalty.unwrap_or(profile.skip_symbol_penalty));
    // Every spoken word is its symbols, and a word end if the model has one, with blanks in between.
    let mut states = vec![State::Between];
    let mut costs = Vec::new(); // of taking each readable word as not said
    let mut spoken = Vec::new(); // the word and the state of the first letter
    for (index, word) in words.iter().enumerate() {
        let mut symbols = 0;
        for (place, letters) in word.spoken.iter().enumerate() {
            let piece = vocabulary.spell(letters);
            if piece.is_empty() {
                continue;
            }
            symbols += piece.len();
            // Nothing else is said inside a word such as "example.com".
            let after = if place + 1 < word.spoken.len() { State::Blank } else { State::Between };
            let first = states.len();
            states.extend(piece.iter().flat_map(|&symbol| [State::Symbol(symbol), State::Blank]));
            if let Some(end) = vocabulary.word_end() {
                states.extend([State::Symbol(end), State::Blank]);
            }
            *states.last_mut().expect("symbols") = after;
            spoken.push((index, first, piece, letters.to_ascii_lowercase()));
        }
        if symbols > 0 {
            costs.push(skip_symbol * symbols as f64);
        }
    }
    if spoken.is_empty() {
        return Err(Error::NoWords);
    }
    let other_sound = options.other_sound_penalty.unwrap_or(profile.other_sound_penalty);
    let best = emissions.best().enumerate();
    let between: Vec<f32> =
        best.map(|(frame, (_, best))| emissions.get(frame, profile.blank).max(best - other_sound)).collect();

    let said: Vec<&str> = spoken.iter().map(|(.., letters)| letters.as_str()).collect();
    let places: Vec<(usize, usize)> =
        matches(&said, &heard(emissions)).into_iter().map(|(word, frame)| (spoken[word].1, frame)).collect();
    let skips = Skips { start: f64::from(options.skip_penalty.unwrap_or(profile.skip_penalty)), words: costs };
    // The words may not fit between two heard ones when none can be skipped: look further then.
    let mut search = ((options.search / seconds) as usize).max(1);
    let path = loop {
        let limits = limits(&places, states.len(), frames, search);
        if limits.iter().map(|(low, high)| high - low + 1).sum::<usize>() > MOST_STEPS {
            return Err(Error::NotMatched);
        }
        if let Some(path) = viterbi(emissions, &between, &states, &limits, &skips) {
            break path;
        }
        if search >= frames {
            return Err(Error::TooShort);
        }
        search *= 4;
    };

    let mut result = vec![Found::Unreadable; words.len()];
    for (index, first, piece, _) in spoken {
        let last = first + 2 * (piece.len() - 1);
        if path[first].is_empty() {
            result[index] = Found::NotSaid;
            continue;
        }
        let (mut sum, mut count) = (0.0, 0);
        for state in (first..=last).step_by(2) {
            let State::Symbol(symbol) = states[state] else { unreachable!() };
            for frame in path[state].clone() {
                sum += emissions.get(frame, symbol);
                count += 1;
            }
        }
        let time = |frame: usize| frame as f32 * seconds;
        let last_letters = vocabulary.letters(piece[piece.len() - 1]);
        let (start, end, score) = (time(path[first].start), time(path[last].end), (sum / count as f32).exp());
        result[index] = match result[index] {
            Found::Said { start, score: worst, .. } => {
                Found::Said { start, end, score: score.min(worst), last: last_letters }
            }
            _ => Found::Said { start, end, score, last: last_letters },
        };
    }
    Ok(result)
}

/// The words the model hears by itself, in small letters, and their first frames.
fn heard(emissions: &Emissions) -> Vec<(String, usize)> {
    let profile = emissions.kind().profile();
    let vocabulary = (profile.vocabulary)();
    let (mut result, mut word, mut start, mut previous) = (Vec::new(), String::new(), 0, profile.blank);
    for (frame, (best, _)) in emissions.best().enumerate() {
        if best != previous && best != profile.blank {
            let symbol = vocabulary.hear(best);
            if (symbol.starts_word || symbol.ends_word) && !word.is_empty() {
                result.push((std::mem::take(&mut word), start));
            }
            if word.is_empty() {
                start = frame;
            }
            word.push_str(&symbol.letters.to_ascii_lowercase());
        }
        previous = best;
    }
    if !word.is_empty() {
        result.push((word, start));
    }
    result
}

/// Words of the text and the frames they were heard at, both ascending. Three words in a row must be the same, and
/// be said and heard once.
fn matches(said: &[&str], heard: &[(String, usize)]) -> Vec<(usize, usize)> {
    fn once<'a>(words: impl Iterator<Item = &'a str>) -> HashMap<[&'a str; 3], Option<usize>> {
        let words: Vec<&str> = words.collect();
        let mut places = HashMap::new();
        for (index, three) in words.windows(3).enumerate() {
            places.entry([three[0], three[1], three[2]]).and_modify(|place| *place = None).or_insert(Some(index));
        }
        places
    }
    let there = once(heard.iter().map(|(word, _)| word.as_str()));
    let mut pairs: Vec<(usize, usize)> = once(said.iter().copied())
        .into_iter()
        .filter_map(|(three, place)| Some((place?, (*there.get(&three)?)?)))
        .collect();
    pairs.sort_unstable();
    // The longest part of them that ascends on both sides.
    let (mut ends, mut before): (Vec<usize>, Vec<Option<usize>>) = (Vec::new(), Vec::new());
    for (index, pair) in pairs.iter().enumerate() {
        let length = ends.partition_point(|&end| pairs[end].1 < pair.1);
        before.push(length.checked_sub(1).map(|last| ends[last]));
        if length == ends.len() {
            ends.push(index);
        } else {
            ends[length] = index;
        }
    }
    let mut chain: Vec<usize> = std::iter::successors(ends.last().copied(), |&index| before[index]).collect();
    chain.reverse();
    let mut result: Vec<(usize, usize)> = Vec::new();
    for index in chain {
        for word in 0..3 {
            let pair = (pairs[index].0 + word, heard[pairs[index].1 + word].1);
            if result.last().is_none_or(|last| last.0 < pair.0 && last.1 < pair.1) {
                result.push(pair);
            }
        }
    }
    result
}

/// First and last frame to look for every state in.
fn limits(places: &[(usize, usize)], states: usize, frames: usize, search: usize) -> Vec<(usize, usize)> {
    let mut result = vec![(0, frames - 1); states];
    for &(state, frame) in places {
        result[state] = (frame.saturating_sub(search), (frame + search).min(frames - 1));
    }
    for state in 1..states {
        result[state].0 = result[state].0.max(result[state - 1].0);
    }
    for state in (1..states).rev() {
        result[state - 1].1 = result[state - 1].1.min(result[state].1);
    }
    result
}

/// Moves of 2 bits: how many states back the frame before was.
#[derive(Default)]
struct Moves {
    packed: Vec<u8>,
    count: usize,
}

impl Moves {
    fn push(&mut self, value: u8) {
        if self.count.is_multiple_of(4) {
            self.packed.push(0);
        }
        *self.packed.last_mut().expect("pushed above") |= value << (2 * (self.count % 4));
        self.count += 1;
    }

    fn get(&self, index: usize) -> usize {
        (self.packed[index / 4] >> (2 * (index % 4)) & 3) as usize
    }
}

/// The best scores of a state, from its first frame on.
#[derive(Default)]
struct Column {
    first: usize,
    scores: Vec<f64>,
}

impl Column {
    fn start(&mut self, first: usize) {
        self.first = first;
        self.scores.clear();
    }

    fn copy(&mut self, other: &Column) {
        self.start(other.first);
        self.scores.extend_from_slice(&other.scores);
    }

    fn get(&self, frame: usize) -> f64 {
        frame.checked_sub(self.first).and_then(|index| self.scores.get(index)).copied().unwrap_or(NEVER)
    }
}

/// What it costs to leave words of the text out.
struct Skips {
    start: f64,
    /// Of every readable word.
    words: Vec<f64>,
}

/// The move into a pause that comes from a skipped word before it, at the same frame.
const FROM_SKIP: u8 = 3;

/// Frames of every state on the best path; none for the letters of a skipped word. None when no path fits the limits.
fn viterbi(
    emissions: &Emissions,
    between: &[f32],
    states: &[State],
    limits: &[(usize, usize)],
    skips: &Skips,
) -> Option<Vec<Range<usize>>> {
    let blank = emissions.kind().profile().blank;
    let mut moves = Moves::default();
    let mut starts = Vec::with_capacity(states.len());
    let (mut before, mut last, mut current) = (Column::default(), Column::default(), Column::default());
    // Between two words there is a second row: the words before it are being skipped. It takes no frames.
    let mut skip_moves = Moves::default(); // 0 inside a skip, 1 where it starts after a pause, 2 right after a word
    let mut skip_starts = Vec::new(); // the place in `skip_moves` and the pause before the word, for every word
    let (mut pause, mut skipped, mut next_skipped) = (Column::default(), Column::default(), Column::default());
    let (mut word_end, mut pause_state) = (Column::default(), 0);
    for (index, (&state, &(low, high))) in states.iter().zip(limits).enumerate() {
        starts.push(moves.count);
        current.start(low);
        let after_word = state == State::Between && index > 0;
        if after_word {
            let cost = skips.words[skip_starts.len()];
            skip_starts.push((skip_moves.count, pause_state));
            next_skipped.start(low);
            for frame in low..=high {
                let (mut score, mut step) = (skipped.get(frame), 0);
                for (from, column) in [(1, &pause), (2, &word_end)] {
                    let new = column.get(frame) - skips.start;
                    if new > score {
                        (score, step) = (new, from);
                    }
                }
                next_skipped.scores.push(score - cost);
                skip_moves.push(step);
            }
            std::mem::swap(&mut skipped, &mut next_skipped);
        }
        // A blank may be left out between different letters, and the pause between words always.
        let may_skip = index > 1 && matches!(state, State::Symbol(_)) && state != states[index - 2];
        let mut score = NEVER;
        #[expect(clippy::needless_range_loop, reason = "the frame is a place in four tables, not only in this one")]
        for frame in low..=high {
            let mut step = 0;
            if frame == 0 {
                if index < 2 {
                    (score, step) = (0.0, 1);
                }
            } else {
                let from = last.get(frame - 1);
                if from > score {
                    (score, step) = (from, 1);
                }
                if may_skip {
                    let from = before.get(frame - 1);
                    if from > score {
                        (score, step) = (from, 2);
                    }
                }
            }
            score += f64::from(match state {
                State::Between => between[frame],
                State::Blank => emissions.get(frame, blank),
                State::Symbol(symbol) => emissions.get(frame, symbol),
            });
            if after_word && skipped.get(frame) > score {
                (score, step) = (skipped.get(frame), FROM_SKIP);
            }
            current.scores.push(score);
            moves.push(step);
        }
        if state == State::Between {
            pause.copy(&current);
            word_end.copy(&last);
            pause_state = index;
        }
        std::mem::swap(&mut before, &mut last);
        std::mem::swap(&mut last, &mut current);
    }
    let frames = emissions.frames();
    // The recording may end with the last word, without a pause.
    let (pause, word) = (last.get(frames - 1), before.get(frames - 1));
    if pause.max(word) == NEVER {
        return None;
    }
    let mut path = vec![0..0; states.len()];
    let mut state = states.len() - if word > pause { 2 } else { 1 };
    for frame in (0..frames).rev() {
        let mut step = moves.get(starts[state] + frame - limits[state].0);
        while states[state] == State::Between && step == usize::from(FROM_SKIP) {
            let mut word = skip_starts.partition_point(|&(_, pause)| pause < state) - 1;
            let start = loop {
                let step = skip_moves.get(skip_starts[word].0 + frame - limits[state].0);
                state = skip_starts[word].1;
                if step > 0 {
                    break step;
                }
                word -= 1;
            };
            state -= start - 1;
            step = moves.get(starts[state] + frame - limits[state].0);
        }
        let end = if path[state].is_empty() { frame + 1 } else { path[state].end };
        path[state] = frame..end;
        if frame > 0 {
            state -= step;
        }
    }
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Kind;
    use crate::text;

    const FRAME: f32 = 0.02;

    /// One symbol of wav2vec2 a frame: `-` is a blank, `|` ends a word.
    fn sound(said: &str) -> Emissions {
        let vocabulary = (Kind::Wav2Vec2.profile().vocabulary)();
        let mut emissions = Emissions::from_bytes(Kind::Wav2Vec2, Vec::new()).unwrap();
        for letter in said.chars() {
            let mut row = [-8.0; 32];
            row[match letter {
                '-' => 0,
                '|' => 4,
                _ => vocabulary.spell(&letter.to_string())[0],
            }] = 0.0;
            emissions.push(&row, &[0.0; 320]).unwrap();
        }
        emissions
    }

    #[test]
    fn finds_words_made_of_parts() {
        // The Conformer: a frame for every part, without a word end.
        let vocabulary = (Kind::Conformer.profile().vocabulary)();
        let mut emissions = Emissions::from_bytes(Kind::Conformer, Vec::new()).unwrap();
        let mut starts = Vec::new();
        for word in ["", "remember", "these", "", "real", "conversations"] {
            starts.push(emissions.frames());
            for symbol in vocabulary.spell(word).into_iter().chain([1024]) {
                let mut row = [-15.0; 1025];
                row[symbol] = 0.0;
                emissions.push(&row, &[0.0; 640]).unwrap();
            }
        }
        let text = "Remember these nobody reads this extraordinary passage real conversations";
        let found = align(&emissions, &text::words(text), &AlignOptions::default()).unwrap();
        let start = |found: &Found| match found {
            Found::Said { start, .. } => Some((start / 0.04).round() as usize),
            _ => None,
        };
        let expected =
            [Some(starts[1]), Some(starts[2]), None, None, None, None, None, Some(starts[4]), Some(starts[5])];
        assert_eq!(found.iter().map(start).collect::<Vec<_>>(), expected);
    }

    fn frames(said: &str, text: &str) -> Vec<(usize, usize)> {
        let times = align(&sound(said), &text::words(text), &AlignOptions::default()).unwrap();
        let frame = |time: f32| (time / FRAME).round() as usize;
        let said = |found| match found {
            Found::Said { start, end, .. } => Some((frame(start), frame(end))),
            _ => None,
        };
        times.into_iter().filter_map(said).collect()
    }

    #[test]
    fn finds_words_and_pauses() {
        assert_eq!(frames("--HHI-|-----AL-L--|--", "Hi, all!"), [(2, 5), (12, 16)]);
    }

    #[test]
    fn leaves_out_other_speech() {
        let said = "NOISE|FROM|A|RADIO|--ONE|TWO|MORE|NOISE|HERE|THRE-E|FOUR|--AND|MUSIC|AFTER|";
        assert_eq!(frames(said, "one two three four"), [(21, 24), (25, 28), (45, 51), (52, 56)]);
    }

    #[test]
    fn repeats_do_not_mislead() {
        // The same words again and again, and one passage that is not said at all.
        let text = "la la la la one two three la la la la";
        let said = "LA|LA|LA|LA|ONE|TWO|THRE-E|LA|LA|LA|LA|";
        let starts: Vec<usize> = frames(said, text).iter().map(|word| word.0).collect();
        assert_eq!(starts, [0, 3, 6, 9, 12, 16, 20, 27, 30, 33, 36]);
    }

    /// The words of the text that were found.
    fn said(sound: &Emissions, text: &str, options: &AlignOptions) -> String {
        let words = text::words(text);
        let found = align(sound, &words, options).unwrap();
        let said = words.iter().zip(found).filter(|(_, found)| matches!(found, Found::Said { .. }));
        said.map(|(word, _)| &text[word.range.clone()]).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn leaves_out_text_that_is_not_said() {
        let unsaid = "a passage nobody reads ".repeat(20);
        let options = AlignOptions::default();
        let sound = sound("-ONE|TWO|THRE-E|FOUR|---FIVE|SIX|SEVEN|EIGHT|");
        let all = "one two three four five six seven eight";
        assert_eq!(said(&sound, all, &options), all);
        for (before, after) in all.match_indices(' ').map(|(place, _)| all.split_at(place)) {
            assert_eq!(said(&sound, &format!("{before} {unsaid}{after}"), &options), all);
        }
        assert_eq!(said(&sound, &format!("{unsaid}{all}"), &options), all);
        assert_eq!(said(&sound, &format!("{all} {unsaid}"), &options), all);
        assert_eq!(
            said(&sound, &format!("{unsaid}one two three {unsaid}four five six {unsaid}seven eight"), &options),
            all
        );
    }

    #[test]
    fn text_of_another_recording_is_not_said() {
        assert_eq!(said(&sound("---ONE|TWO|--"), "quick brown foxes jumping everywhere", &AlignOptions::default()), "");
    }

    #[test]
    fn senseless_options_are_refused() {
        let words = text::words("one");
        let check = |options| align(&sound("-ONE|"), &words, &options);
        let search = AlignOptions { search: f32::NAN, ..Default::default() };
        assert!(matches!(check(search), Err(Error::InvalidOption("search"))));
        let penalty = AlignOptions { skip_penalty: Some(-1.0), ..Default::default() };
        assert!(matches!(check(penalty), Err(Error::InvalidOption("skip_penalty"))));
    }

    #[test]
    fn refuses_what_cannot_fit() {
        let words = text::words("many more words than sound");
        let options = AlignOptions { skip_penalty: Some(f32::INFINITY), ..Default::default() };
        assert!(matches!(align(&sound("-A-"), &words, &options), Err(Error::TooShort)));
        assert!(matches!(align(&sound(""), &words, &AlignOptions::default()), Err(Error::TooShort)));
        assert!(matches!(align(&sound("-A-"), &[], &AlignOptions::default()), Err(Error::NoWords)));
    }

    #[test]
    fn search_widens_when_every_word_is_looked_for() {
        // 36 unsaid letters between two heard passages need more frames than a search of one frame gives.
        let sound = sound(&format!("ONE|TWO|THRE-E|{}SIX|SEVEN|EIGHT|", "-".repeat(60)));
        let text = format!("one two three {} six seven eight", "unsaid ".repeat(6));
        let options = AlignOptions { search: FRAME, skip_penalty: Some(f32::INFINITY), ..Default::default() };
        let words = align(&sound, &text::words(&text), &options).unwrap();
        assert_eq!(words.len(), 12);
        assert!(matches!(words[11], Found::Said { start, .. } if (start / FRAME).round() == 85.0));
    }
}
