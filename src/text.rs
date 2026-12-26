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
            if letters[index - 1].1 == '&' {
                let range = letters[index - 1].0..letters[index - 1].0 + 1;
                result.push(Word { range, spoken: vec!["and".into()] });
            }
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
        let place = |index: usize| letters.get(index).map_or(text.len(), |&(place, _)| place);
        let money = first.checked_sub(1).filter(|&sign| digit(first) && unit(letters[sign].1).is_some());
        if digit(index - 1) && letters.get(index).is_some_and(|&(_, c)| c == '%') {
            index += 1;
        }
        let range = place(money.unwrap_or(first))..place(index);
        // "$5 million" is said "five million dollars": the unit belongs to no word then.
        let next = text[range.end..].trim_start().split(|c: char| !c.is_alphabetic()).next().unwrap_or("");
        let scaled = ["hundred", "thousand", "million", "billion", "trillion"]
            .iter()
            .any(|size| next.eq_ignore_ascii_case(size));
        let spoken = spell(&text[if scaled { place(first) } else { range.start }..range.end]);
        result.push(Word { range, spoken });
    }
    result
}

/// The name of a currency.
fn unit(sign: char) -> Option<&'static str> {
    match sign {
        '$' => Some("dollar"),
        '£' => Some("pound"),
        '€' => Some("euro"),
        _ => None,
    }
}

/// Letters that do not come apart into a Latin one and a mark.
const LETTERS: [(char, &str); 9] =
    [('’', "'"), ('æ', "ae"), ('œ', "oe"), ('ø', "o"), ('ß', "ss"), ('ł', "l"), ('đ', "d"), ('ð', "d"), ('þ', "th")];

const SHORTENED: [(&str, &str); 4] = [("Mr", "mister"), ("Mrs", "missus"), ("Dr", "doctor"), ("Messrs", "messers")];

fn spell(word: &str) -> Vec<String> {
    let mut plain = String::new();
    for c in word.nfd().filter(|&c| !is_combining_mark(c)) {
        let small = c.to_lowercase().next();
        match LETTERS.iter().find(|(letter, _)| Some(*letter) == small) {
            Some((_, letters)) => plain.push_str(letters),
            None => plain.push(c),
        }
    }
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

/// Reads the numbers of a word such as "3rd", "1,000", "2.5", "1980s", "$20", "5%" or "B2".
fn spell_digits(word: &str, said: &mut String) {
    let money = word.chars().next().and_then(unit);
    let word = word.trim_start_matches(|c| unit(c).is_some());
    let (word, percent) = word.strip_suffix('%').map_or((word, ""), |word| (word, " percent"));
    if let Some(unit) = money
        && word.chars().all(|c| c.is_ascii_digit() || c == ',' || c == '.')
    {
        // "$2.50" is "two dollars fifty", but "$2.5 million" has a point.
        let (whole, cents) = word.split_once('.').filter(|(_, cents)| cents.len() == 2).unwrap_or((word, ""));
        if let Ok(number) = whole.replace(',', "").parse::<u64>() {
            said.push_str(&cardinal(number));
        } else {
            spell_digits(whole, said);
        }
        said.push_str(&format!(" {unit}{}", if whole == "1" { "" } else { "s" }));
        if let Ok(cents @ 1..) = cents.parse::<u64>() {
            said.push_str(&format!(" {}", cardinal(cents)));
        }
        return;
    }
    // "10.30pm" is a time, "2.5ppm" is not.
    let time = word.split_once('.').is_some_and(|(hours, rest)| {
        let (minutes, half) = rest.split_at_checked(2).unwrap_or_default();
        let number = |digits: &str| !digits.is_empty() && digits.bytes().all(|digit| digit.is_ascii_digit());
        number(hours) && number(minutes) && ["am", "pm"].iter().any(|name| half.eq_ignore_ascii_case(name))
    });
    let (mut rest, mut decimal) = (word, false);
    while let Some(first) = rest.chars().next() {
        let digits = first.is_ascii_digit();
        let size = rest
            .find(|c: char| if digits { !c.is_ascii_digit() && c != ',' } else { c.is_ascii_digit() })
            .unwrap_or(rest.len());
        let (piece, after) = rest.split_at(size);
        rest = after;
        said.push(' ');
        if !digits {
            decimal = piece == "." && !time;
            said.push_str(&piece.replace('.', if time { " " } else { " point " }));
            continue;
        }
        let number = piece.replace(',', "").parse::<u64>();
        let number = match number {
            Ok(number) if !decimal && (number == 0 || !piece.starts_with('0')) => number,
            // "0.05", "007", or a number longer than any that has a name.
            _ => {
                let digits = piece.bytes().filter(u8::is_ascii_digit).map(|digit| SMALL[usize::from(digit - b'0')]);
                said.push_str(&digits.collect::<Vec<_>>().join(" "));
                continue;
            }
        };
        let suffix = ["st", "nd", "rd", "th"].iter().find(|suffix| rest.eq_ignore_ascii_case(suffix));
        if let Some(suffix) = suffix {
            rest = &rest[suffix.len()..];
            said.push_str(&ordinal(number));
            continue;
        }
        if piece.len() == 4 && matches!(number, 1100..2000 | 2010..2100) {
            // A year: "nineteen eighty four".
            let years = number % 100;
            let end = if years == 0 { "hundred".into() } else { cardinal(years) };
            let zero = if (1..10).contains(&years) { "oh " } else { "" };
            said.push_str(&format!("{} {zero}{end}", cardinal(number / 100)));
        } else {
            said.push_str(&cardinal(number));
        }
        // "1980s" and "90s", but not "5s".
        if matches!(rest, "s" | "'s") && number % 10 == 0 && matches!(number, 20..100 | 1100..2100) {
            rest = "";
            match said.strip_suffix('y') {
                Some(stem) => *said = format!("{stem}ies"),
                None => said.push('s'),
            }
        }
    }
    said.push_str(percent);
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
            ("1.25", "ONE POINT TWO FIVE"),
            ("0.05", "ZERO POINT ZERO FIVE"),
            ("10.30pm", "TEN THIRTY PM"),
            ("007", "ZERO ZERO SEVEN"),
            ("0", "ZERO"),
            ("2005", "TWO THOUSAND FIVE"),
            ("2024", "TWENTY TWENTY FOUR"),
            ("1980s", "NINETEEN EIGHTIES"),
            ("1900s", "NINETEEN HUNDREDS"),
            ("90s", "NINETIES"),
            ("5s", "FIVE S"),
            ("10s", "TEN S"),
            ("747s", "SEVEN HUNDRED AND FORTY SEVEN S"),
            ("2.5ppm", "TWO POINT FIVE PPM"),
            ("2.5am", "TWO POINT FIVE AM"),
            ("3.50gpm", "THREE POINT FIVE ZERO GPM"),
            ("10.30PM", "TEN THIRTY PM"),
            ("60’s", "SIXTIES"),
            (
                "99999999999999999999",
                "NINE NINE NINE NINE NINE NINE NINE NINE NINE NINE NINE NINE NINE NINE NINE NINE NINE NINE NINE NINE",
            ),
            ("50%", "FIFTY PERCENT"),
            ("2.5%", "TWO POINT FIVE PERCENT"),
            ("$1", "ONE DOLLAR"),
            ("$1,984", "ONE THOUSAND NINE HUNDRED AND EIGHTY FOUR DOLLARS"),
            ("£2.50", "TWO POUNDS FIFTY"),
            ("€20", "TWENTY EUROS"),
            ("&", "AND"),
            ("Straße", "STRASSE"),
            ("Øre", "ORE"),
            ("Łódź", "LODZ"),
            ("B2", "B TWO"),
            ("bbclearningenglish.com", "BBCLEARNINGENGLISH DOT COM"),
            ("e.g", "E G"),
            ("Mr", "MISTER"),
            ("слово", ""),
        ] {
            assert_eq!(read(&format!("({word}).")), [(word, said.to_string())]);
        }
        assert_eq!(read("end. Next").len(), 2);
        assert_eq!(read("$1.25 million")[0], ("$1.25", "ONE POINT TWO FIVE".to_string()));
        assert_eq!(read("$3 Million")[0], ("$3", "THREE".to_string()));
        assert_eq!(read("$3 BILLION")[0], ("$3", "THREE".to_string()));
        assert_eq!(read("$3 millionaires")[0], ("$3", "THREE DOLLARS".to_string()));
        assert_eq!(read("$3")[0], ("$3", "THREE DOLLARS".to_string()));
        assert_eq!(read("Q&A").len(), 3);
    }
}
