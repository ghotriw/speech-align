//! What the symbols of a model stand for.

use std::sync::LazyLock;

/// The symbols of a CTC model.
pub(crate) enum Vocabulary {
    /// A symbol for every letter, and one that ends a word.
    Letters { symbols: &'static [u8], word_end: usize },
    /// Parts of words, as SentencePiece makes them. The first part of a word begins with `▁`.
    Pieces(Pieces),
}

pub(crate) struct Pieces {
    pieces: Vec<(&'static str, f32)>,
}

/// A symbol as it is heard.
pub(crate) struct Heard<'a> {
    pub starts_word: bool,
    pub ends_word: bool,
    pub letters: &'a str,
}

/// The symbols of wav2vec2-base-960h. The first one is the CTC blank, the next three stand for nothing that is said.
pub(crate) static WAV2VEC2: Vocabulary =
    Vocabulary::Letters { symbols: b"-<>?|ETAONIHSRDLUMWCFGYPBVK'XJQZ", word_end: 4 };

/// The pieces of stt_en_conformer_ctc_small by NVIDIA (CC-BY-4.0) and how likely each is. The blank follows them.
pub(crate) static CONFORMER: LazyLock<Vocabulary> = LazyLock::new(|| {
    let line = |line: &'static str| line.split_once('\t').map(|(piece, score)| (piece, score.parse().expect("score")));
    let pieces = include_str!("conformer_pieces.tsv").lines().map(|text| line(text).expect("a piece and its score"));
    Vocabulary::Pieces(Pieces { pieces: pieces.collect() })
});

impl Vocabulary {
    /// The symbols of a word of letters and apostrophes; other characters are left out.
    pub fn spell(&self, word: &str) -> Vec<usize> {
        match self {
            Self::Letters { symbols, word_end } => {
                let place = |letter: char| {
                    let letter = u8::try_from(letter).ok()?.to_ascii_uppercase();
                    symbols.iter().skip(word_end + 1).position(|&symbol| symbol == letter).map(|at| at + word_end + 1)
                };
                word.chars().filter_map(place).collect()
            }
            Self::Pieces(pieces) => {
                let known = |c: &char| c.is_ascii_alphabetic() || *c == '\'';
                let word: String = word.chars().filter(known).map(|c| c.to_ascii_lowercase()).collect();
                if word.is_empty() { Vec::new() } else { pieces.split(&format!("▁{word}")) }
            }
        }
    }

    /// What follows the letters of a word.
    pub fn word_end(&self) -> Option<usize> {
        match self {
            Self::Letters { word_end, .. } => Some(*word_end),
            Self::Pieces(_) => None,
        }
    }

    pub fn hear(&self, symbol: usize) -> Heard<'_> {
        match self {
            Self::Letters { symbols, word_end } => Heard {
                starts_word: false,
                ends_word: symbol == *word_end,
                letters: if symbol > *word_end {
                    std::str::from_utf8(&symbols[symbol..=symbol]).unwrap_or("")
                } else {
                    ""
                },
            },
            Self::Pieces(pieces) => {
                let piece = pieces.pieces.get(symbol).map_or("", |piece| piece.0);
                let letters = piece.strip_prefix('▁');
                Heard { starts_word: letters.is_some(), ends_word: false, letters: letters.unwrap_or(piece) }
            }
        }
    }

    /// How many letters a symbol has.
    pub fn letters(&self, symbol: usize) -> usize {
        self.hear(symbol).letters.len()
    }
}

impl Pieces {
    /// The most likely pieces that make up the word.
    fn split(&self, word: &str) -> Vec<usize> {
        // The best score of every start of the word, its last piece and where that begins.
        let mut best: Vec<Option<(f32, usize, usize)>> = vec![None; word.len() + 1];
        best[0] = Some((0.0, 0, 0));
        for start in 0..word.len() {
            let Some((score, ..)) = best[start] else { continue };
            for (symbol, (piece, likely)) in self.pieces.iter().enumerate() {
                let end = start + piece.len();
                if word[start..].starts_with(piece) && best[end].is_none_or(|(other, ..)| score + likely > other) {
                    best[end] = Some((score + likely, symbol, start));
                }
            }
        }
        let (mut result, mut end) = (Vec::new(), word.len());
        while end > 0 {
            let Some((_, symbol, start)) = best[end] else { return Vec::new() };
            result.push(symbol);
            end = start;
        }
        result.reverse();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(word: &str) -> String {
        CONFORMER
            .spell(word)
            .iter()
            .map(|&symbol| {
                let heard = CONFORMER.hear(symbol);
                format!("{}{}", if heard.starts_word { "▁" } else { "" }, heard.letters)
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn splits_as_sentencepiece() {
        for (word, expected) in EXPECTED {
            assert_eq!(pieces(word), expected, "{word}");
        }
        assert_eq!(pieces("—"), "");
    }

    #[test]
    fn spells_letters() {
        assert_eq!(WAV2VEC2.spell("Té'x"), [6, 27, 28]);
        assert!(WAV2VEC2.hear(4).ends_word);
        assert_eq!(WAV2VEC2.hear(5).letters, "E");
    }

    const EXPECTED: [(&str, &str); 6] = [
        ("the", "▁the"),
        ("Hobbit", "▁ho b b it"),
        ("don't", "▁don ' t"),
        ("learning", "▁learn ing"),
        ("extraordinary", "▁ex tra or d in ary"),
        ("zzyzx", "▁ z z y z x"),
    ];
}
