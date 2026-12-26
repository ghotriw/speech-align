//! Finds where the recording starts in an MP4 file. An encoder of AAC puts 20 to 100 ms of silence first, which players
//! leave out. The file says how much, but the decoder does not.

use std::io::{Read, Result, Seek, SeekFrom};
use std::ops::Range;

/// Longer silence before a recording is not believed.
const MOST_SILENCE: f64 = 600.0;
/// More boxes in a box than any real file has.
const MOST_BOXES: usize = 10_000;

/// Seconds of silence that a player adds in front of the track, and seconds of its sound that it leaves out.
pub(crate) fn start(file: &mut (impl Read + Seek), track: u32) -> Result<Option<(f64, f64)>> {
    let end = file.seek(SeekFrom::End(0))?;
    let file_boxes = boxes(file, 0..end)?;
    if file_boxes.first().is_none_or(|(name, _)| name != b"ftyp") {
        return Ok(None);
    }
    let Some(movie) = find(&file_boxes, b"moov") else { return Ok(None) };
    let movie = boxes(file, movie)?;
    for (_, place) in movie.iter().filter(|(name, _)| name == b"trak") {
        let parts = boxes(file, place.clone())?;
        // After the version and the flags there are two times, of 4 or 8 bytes. The number of the track follows them.
        if after_times(file, find(&parts, b"tkhd"))? != Some(track) {
            continue;
        }
        let Some(edits) = find(&parts, b"edts") else { return Ok(None) };
        let edits = boxes(file, edits)?;
        let media = find(&parts, b"mdia").map(|media| boxes(file, media)).transpose()?.unwrap_or_default();
        let movie_scale = after_times(file, find(&movie, b"mvhd"))?;
        let media_scale = after_times(file, find(&media, b"mdhd"))?;
        let (Some(list), Some(movie_scale @ 1..), Some(media_scale @ 1..)) =
            (find(&edits, b"elst"), movie_scale, media_scale)
        else {
            return Ok(None);
        };
        return first_edit(file, list, movie_scale, media_scale);
    }
    Ok(None)
}

fn first_edit(
    file: &mut (impl Read + Seek),
    list: Range<u64>,
    movie_scale: u32,
    media_scale: u32,
) -> Result<Option<(f64, f64)>> {
    file.seek(SeekFrom::Start(list.start))?;
    let [version, ..] = bytes::<4>(file)?;
    let count = u32::from_be_bytes(bytes(file)?);
    let mut silence = 0.0;
    for _ in 0..count.min(MOST_BOXES as u32) {
        let (length, place) = if version == 0 {
            (u64::from(u32::from_be_bytes(bytes(file)?)), i64::from(i32::from_be_bytes(bytes(file)?)))
        } else {
            (u64::from_be_bytes(bytes(file)?), i64::from_be_bytes(bytes(file)?))
        };
        let [..] = bytes::<4>(file)?; // the speed
        if place >= 0 {
            return Ok(Some((silence, place as f64 / f64::from(media_scale))));
        }
        silence += length as f64 / f64::from(movie_scale);
        if silence > MOST_SILENCE {
            break;
        }
    }
    Ok(None)
}

/// The names of the boxes in a part of the file, and where what they hold is.
fn boxes(file: &mut (impl Read + Seek), part: Range<u64>) -> Result<Vec<([u8; 4], Range<u64>)>> {
    let mut result = Vec::new();
    let mut at = part.start;
    while at + 8 <= part.end && result.len() < MOST_BOXES {
        file.seek(SeekFrom::Start(at))?;
        let short = u32::from_be_bytes(bytes(file)?);
        let name = bytes(file)?;
        let (header, size) = match short {
            0 => (8, part.end - at),
            1 => (16, u64::from_be_bytes(bytes(file)?)),
            size => (8, u64::from(size)),
        };
        let Some(end) = at.checked_add(size).filter(|&end| size >= header && end <= part.end) else { break };
        result.push((name, at + header..end));
        at = end;
    }
    Ok(result)
}

fn find(boxes: &[([u8; 4], Range<u64>)], name: &[u8; 4]) -> Option<Range<u64>> {
    boxes.iter().find(|(other, _)| other == name).map(|(_, place)| place.clone())
}

/// The number after the version, the flags and two times.
fn after_times(file: &mut (impl Read + Seek), place: Option<Range<u64>>) -> Result<Option<u32>> {
    let Some(place) = place else { return Ok(None) };
    file.seek(SeekFrom::Start(place.start))?;
    let [version, ..] = bytes::<4>(file)?;
    file.seek(SeekFrom::Current(if version == 0 { 8 } else { 16 }))?;
    Ok(Some(u32::from_be_bytes(bytes(file)?)))
}

fn bytes<const N: usize>(file: &mut impl Read) -> Result<[u8; N]> {
    let mut result = [0; N];
    file.read_exact(&mut result)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn boxed(name: &str, content: &[u8]) -> Vec<u8> {
        [&(content.len() as u32 + 8).to_be_bytes(), name.as_bytes(), content].concat()
    }

    /// A header without sound: track 7 has `edits` of length and place, in 600 and 44100 a second.
    fn file(edits: &[(u32, i32)]) -> Vec<u8> {
        let numbers = |numbers: &[u32]| numbers.iter().flat_map(|number| number.to_be_bytes()).collect::<Vec<u8>>();
        let list = edits.iter().flat_map(|&(length, place)| [length, place as u32, 0x1_0000]);
        let list = numbers(&[0, edits.len() as u32].into_iter().chain(list).collect::<Vec<_>>());
        let track = |id: u32, list: &[u8]| {
            let media = boxed("mdia", &boxed("mdhd", &numbers(&[0, 0, 0, 44_100])));
            boxed(
                "trak",
                &[boxed("tkhd", &numbers(&[0, 0, 0, id])), boxed("edts", &boxed("elst", list)), media].concat(),
            )
        };
        let other = track(3, &numbers(&[0, 1, 5, 5, 0x1_0000]));
        let movie = [boxed("mvhd", &numbers(&[0, 0, 0, 600])), other, track(7, &list)].concat();
        [boxed("ftyp", b"M4A "), boxed("moov", &movie)].concat()
    }

    #[test]
    fn reads_the_first_edit() {
        let start = |edits: &[(u32, i32)]| start(&mut Cursor::new(file(edits)), 7).unwrap();
        assert_eq!(start(&[(6000, 1024)]), Some((0.0, 1024.0 / 44_100.0)));
        assert_eq!(start(&[(300, -1), (6000, 2112), (5, 9)]), Some((0.5, 2112.0 / 44_100.0)));
        assert_eq!(start(&[(u32::MAX, -1), (6000, 0)]), None);
        assert_eq!(start(&[]), None);
    }

    #[test]
    fn damaged_files_do_no_harm() {
        let whole = file(&[(300, -1), (6000, 1024)]);
        for end in 0..whole.len() {
            let _ = start(&mut Cursor::new(&whole[..end]), 7);
        }
        for at in 0..whole.len() {
            for value in [0, 1, 0x7f, 0xff] {
                let mut damaged = whole.clone();
                damaged[at] = value;
                let _ = start(&mut Cursor::new(damaged), 7);
            }
        }
        assert_eq!(start(&mut Cursor::new(b"RIFF....WAVE"), 7).unwrap(), None);
    }
}
