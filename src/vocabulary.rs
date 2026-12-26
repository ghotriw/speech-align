//! What the symbols of the model stand for.

use std::sync::LazyLock;

/// Parts of words, as SentencePiece makes them, and how likely each is. The first part of a word begins with `▁`.
pub(crate) struct Vocabulary {
    pieces: Vec<(&'static str, f32)>,
}

/// The pieces of stt_en_conformer_ctc_small by NVIDIA (CC-BY-4.0).
pub(crate) static VOCABULARY: LazyLock<Vocabulary> = LazyLock::new(|| {
    let line = |line: &'static str| line.split_once('\t').map(|(piece, score)| (piece, score.parse().expect("score")));
    let pieces = include_str!("conformer_pieces.tsv").lines().map(|text| line(text).expect("a piece and its score"));
    Vocabulary { pieces: pieces.collect() }
});

impl Vocabulary {
    /// The symbols of a word of letters and apostrophes; other characters are left out.
    pub fn spell(&self, word: &str) -> Vec<usize> {
        let known = |c: &char| c.is_ascii_alphabetic() || *c == '\'';
        let word: String = word.chars().filter(known).map(|c| c.to_ascii_lowercase()).collect();
        if word.is_empty() { Vec::new() } else { self.split(&format!("▁{word}")) }
    }

    /// Whether a word starts with the symbol, and its letters.
    pub fn hear(&self, symbol: usize) -> (bool, &str) {
        let piece = self.pieces.get(symbol).map_or("", |piece| piece.0);
        let letters = piece.strip_prefix('▁');
        (letters.is_some(), letters.unwrap_or(piece))
    }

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
        VOCABULARY
            .spell(word)
            .iter()
            .map(|&symbol| {
                let (starts_word, letters) = VOCABULARY.hear(symbol);
                format!("{}{letters}", if starts_word { "▁" } else { "" })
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

    const EXPECTED: [(&str, &str); 6] = [
        ("the", "▁the"),
        ("Hobbit", "▁ho b b it"),
        ("don't", "▁don ' t"),
        ("learning", "▁learn ing"),
        ("extraordinary", "▁ex tra or d in ary"),
        ("zzyzx", "▁ z z y z x"),
    ];
}
