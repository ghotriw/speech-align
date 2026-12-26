//! Splits a text into words and spells them with the letters the model knows.

use std::ops::Range;

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

/// A word of the text.
pub(crate) struct Word {
    /// Byte range in the text, without the punctuation around it.
    pub range: Range<usize>,
    /// What is said, in letters: "3rd" is one spoken word, "bbc.com" three. Empty for a word without Latin letters.
    pub spoken: Vec<String>,
}

pub(crate) fn words(text: &str) -> Vec<Word> {
    let letters: Vec<(usize, char)> = text.char_indices().collect();
    let part = |index: usize| letters.get(index).is_some_and(|&(_, c)| c.is_alphanumeric() || is_combining_mark(c));
    let digit = |index: usize| letters.get(index).is_some_and(|&(_, c)| c.is_ascii_digit());
    let mut result = Vec::new();
    let mut index = 0;
    while index < letters.len() {
        if !part(index) {
            index += 1;
            continue;
        }
        let first = index;
        loop {
            index += 1;
            if part(index) {
                continue;
            }
            // A mark inside a word: "don't", "1,000", "3.5", "example.com".
            let joins = part(index + 1)
                && match letters[index].1 {
                    '\'' | '’' => true,
                    ',' => digit(index - 1) && digit(index + 1),
                    '.' => {
                        let after = letters[index + 1].1;
                        digit(index - 1) && digit(index + 1)
                            || letters[index - 1].1.is_alphabetic() && after.is_lowercase()
                    }
                    _ => false,
                };
            if !joins {
                break;
            }
        }
        let range = letters[first].0..letters.get(index).map_or(text.len(), |&(place, _)| place);
        let spoken = spell(&text[range.clone()]);
        result.push(Word { range, spoken });
    }
    result
}

const SHORTENED: [(&str, &str); 4] = [("Mr", "mister"), ("Mrs", "missus"), ("Dr", "doctor"), ("Messrs", "messers")];

fn spell(word: &str) -> Vec<String> {
    let plain: String = word
        .nfd()
        .filter(|&c| !is_combining_mark(c))
        .collect::<String>()
        .replace('’', "'")
        .replace(['æ', 'Æ'], "ae")
        .replace(['œ', 'Œ'], "oe");
    let mut said = String::new();
    if let Some((_, full)) = SHORTENED.iter().find(|(short, _)| *short == plain) {
        said.push_str(full);
    } else if plain.contains(|c: char| c.is_ascii_digit()) {
        spell_digits(&plain, &mut said);
    } else {
        // "example.com" is said with a dot, "e.g" without.
        let dotted = plain.split('.').any(|piece| piece.chars().count() > 1);
        said = plain.replace('.', if dotted { " dot " } else { " " });
    }
    said.split_whitespace()
        .map(|piece| piece.chars().filter(|c| c.is_ascii_alphabetic() || *c == '\'').collect::<String>())
        .filter(|piece| piece.contains(|c: char| c.is_ascii_alphabetic()))
        .collect()
}

/// Reads the numbers of a word such as "3rd", "1,000", "2.5" or "B2".
fn spell_digits(word: &str, said: &mut String) {
    let mut rest = word;
    while let Some(first) = rest.chars().next() {
        let digits = first.is_ascii_digit();
        let size = rest
            .find(|c: char| if digits { !c.is_ascii_digit() && c != ',' } else { c.is_ascii_digit() })
            .unwrap_or(rest.len());
        let (piece, after) = rest.split_at(size);
        rest = after;
        said.push(' ');
        if !digits {
            said.push_str(&piece.replace('.', " point "));
            continue;
        }
        let Ok(number) = piece.replace(',', "").parse::<u64>() else { continue };
        let suffix = ["st", "nd", "rd", "th"].iter().find(|suffix| rest.eq_ignore_ascii_case(suffix));
        if let Some(suffix) = suffix {
            rest = &rest[suffix.len()..];
            said.push_str(&ordinal(number));
        } else if piece.len() == 4 && (1100..2000).contains(&number) {
            // A year: "nineteen eighty four".
            let years = number % 100;
            let end = if years == 0 { "hundred".into() } else { cardinal(years) };
            let zero = if (1..10).contains(&years) { "oh " } else { "" };
            said.push_str(&format!("{} {zero}{end}", cardinal(number / 100)));
        } else {
            said.push_str(&cardinal(number));
        }
    }
}

const SMALL: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

fn cardinal(number: u64) -> String {
    let rest = |rest: u64, word: &str| if rest == 0 { String::new() } else { format!("{word}{}", cardinal(rest)) };
    match number {
        0..20 => SMALL[number as usize].into(),
        20..100 => TENS[number as usize / 10].to_string() + &rest(number % 10, " "),
        100..1000 => format!("{} hundred{}", cardinal(number / 100), rest(number % 100, " and ")),
        _ => {
            let (size, name) = [(1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")]
                .into_iter()
                .find(|(size, _)| number >= *size)
                .expect("1000 or more");
            format!("{} {name}{}", cardinal(number / size), rest(number % size, " "))
        }
    }
}

fn ordinal(number: u64) -> String {
    let said = cardinal(number);
    let (start, last) = said.rsplit_once(' ').map_or(("", said.as_str()), |(start, last)| (start, last));
    let last = match last {
        "one" => "first".into(),
        "two" => "second".into(),
        "three" => "third".into(),
        "five" => "fifth".into(),
        "eight" => "eighth".into(),
        "nine" => "ninth".into(),
        "twelve" => "twelfth".into(),
        _ => match last.strip_suffix('y') {
            Some(stem) => format!("{stem}ieth"),
            None => format!("{last}th"),
        },
    };
    format!("{start} {last}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Vec<(&str, String)> {
        let spoken = |word: &Word| word.spoken.join(" ").to_uppercase();
        words(text).iter().map(|word| (&text[word.range.clone()], spoken(word))).collect()
    }

    #[test]
    fn splits_and_spells() {
        let expected = [
            ("I", "I"),
            ("can’t", "CAN'T"),
            ("even", "EVEN"),
            ("hobbit", "HOBBIT"),
            ("hole", "HOLE"),
            ("coats", "COATS"),
            ("the", "THE"),
            ("Café", "CAFE"),
        ];
        let expected: Vec<_> = expected.iter().map(|&(word, said)| (word, said.to_string())).collect();
        assert_eq!(read("I can’t even… hobbit-hole, coats—the “Café”."), expected);
    }

    #[test]
    fn reads_numbers_and_addresses() {
        for (word, said) in [
            ("3rd", "THIRD"),
            ("21st", "TWENTY FIRST"),
            ("40th", "FORTIETH"),
            ("1,250", "ONE THOUSAND TWO HUNDRED AND FIFTY"),
            ("1984", "NINETEEN EIGHTY FOUR"),
            ("1905", "NINETEEN OH FIVE"),
            ("2.5", "TWO POINT FIVE"),
            ("B2", "B TWO"),
            ("bbclearningenglish.com", "BBCLEARNINGENGLISH DOT COM"),
            ("e.g", "E G"),
            ("Mr", "MISTER"),
            ("слово", ""),
        ] {
            assert_eq!(read(&format!("({word}).")), [(word, said.to_string())]);
        }
        assert_eq!(read("end. Next").len(), 2);
    }
}
