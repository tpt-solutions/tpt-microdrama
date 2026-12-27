//! SentencePiece Unigram tokenizer (the umT5 tokenizer), read from `tokenizer.json`.
//!
//! Written here because the `tokenizers` crate is Apache-2.0 only, which the licence policy
//! rejects. It follows the pipeline the file declares: runs of spaces collapse to one, the
//! Metaspace pre-tokeniser replaces spaces with U+2581 and adds one leading U+2581, the
//! Unigram model picks the segmentation with the best total score (Viterbi), and an
//! end-of-sequence token is appended.
//!
//! Limitations, stated rather than hidden:
//! - Text must be ASCII. The umT5 file has no NFKC normaliser in the pipeline it declares,
//!   but the SentencePiece model it was built from applies one, so non-ASCII text could
//!   tokenise differently. It is an error for now.
//! - Special tokens written inside the text (such as `</s>`) are split as ordinary characters,
//!   not as single tokens.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{Error, Result};

/// Replacement character for spaces (SentencePiece's "lower one eighth block").
const SPACE: char = '\u{2581}';

pub struct Unigram {
    /// Piece text to (token id, score).
    pieces: HashMap<String, (u32, f64)>,
    /// Longest piece, in characters.
    max_chars: usize,
    unk: u32,
    /// Lowest piece score; an unknown character costs this minus a penalty.
    min_score: f64,
    eos: u32,
}

impl Unigram {
    /// Reads the vocabulary, unknown id and end-of-sequence id from a `tokenizer.json`.
    pub fn from_file(path: &Path, eos: u32) -> Result<Unigram> {
        let text = std::fs::read_to_string(path)?;
        let root: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        let model = &root["model"];
        if model["type"] != "Unigram" {
            return Err(Error::Model(format!("{}: expected a Unigram model", path.display())));
        }
        let unk = model["unk_id"].as_u64().ok_or_else(|| Error::Model("tokenizer has no unk_id".into()))? as u32;
        let vocab = model["vocab"].as_array().ok_or_else(|| Error::Model("tokenizer has no vocab".into()))?;
        let mut pieces = HashMap::with_capacity(vocab.len());
        let mut min_score = f64::INFINITY;
        let mut max_chars = 1;
        for (id, entry) in vocab.iter().enumerate() {
            let piece = entry[0].as_str().ok_or_else(|| Error::Model(format!("vocab entry {id} is not a pair")))?;
            let score = entry[1].as_f64().ok_or_else(|| Error::Model(format!("vocab entry {id} has no score")))?;
            min_score = min_score.min(score);
            max_chars = max_chars.max(piece.chars().count());
            pieces.insert(piece.to_string(), (id as u32, score));
        }
        Ok(Unigram { pieces, max_chars, unk, min_score, eos })
    }

    /// Token ids for `text`, ending with the end-of-sequence id. Fails on non-ASCII text.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if !text.is_ascii() {
            return Err(Error::Model("the umT5 tokenizer accepts ASCII text only for now".into()));
        }
        // The file's normaliser collapses runs of spaces to one, keeping a single space at either
        // end. Metaspace then adds one leading space mark and replaces every space.
        let mut normalised = String::with_capacity(text.len() + 1);
        normalised.push(SPACE);
        let mut prev_space = false;
        for c in text.chars() {
            if c == ' ' {
                if !prev_space {
                    normalised.push(SPACE);
                }
                prev_space = true;
            } else {
                normalised.push(c);
                prev_space = false;
            }
        }
        let chars: Vec<char> = normalised.chars().collect();
        let mut ids = self.viterbi(&chars);
        ids.push(self.eos);
        Ok(ids)
    }

    /// Best segmentation of `chars`. An unknown character costs `min_score - 10`, and runs of
    /// unknown characters become one unknown token, as in SentencePiece.
    fn viterbi(&self, chars: &[char]) -> Vec<u32> {
        let n = chars.len();
        let unk_penalty = self.min_score - 10.0;
        let mut best = vec![f64::NEG_INFINITY; n + 1];
        // For each end position: the start of its best piece, and that piece's id.
        let mut back: Vec<(usize, u32)> = vec![(0, self.unk); n + 1];
        best[0] = 0.0;
        for end in 1..=n {
            let lo = end.saturating_sub(self.max_chars);
            for start in lo..end {
                if best[start] == f64::NEG_INFINITY {
                    continue;
                }
                let piece: String = chars[start..end].iter().collect();
                if let Some(&(id, score)) = self.pieces.get(&piece) {
                    let cand = best[start] + score;
                    if cand > best[end] {
                        best[end] = cand;
                        back[end] = (start, id);
                    }
                }
            }
            // One unknown character is always a candidate, so every position is reachable.
            let cand = best[end - 1] + unk_penalty;
            if cand > best[end] {
                best[end] = cand;
                back[end] = (end - 1, self.unk | UNK_MARK);
            }
        }
        // Backtrack from the end.
        let mut ids = Vec::new();
        let mut end = n;
        while end > 0 {
            let (start, id) = back[end];
            ids.push(id);
            end = start;
        }
        ids.reverse();
        // Merge runs of unknown characters into one unknown token.
        let mut merged: Vec<u32> = Vec::with_capacity(ids.len());
        let mut prev_unk = false;
        for id in ids {
            let is_unk = id & UNK_MARK != 0;
            let id = id & !UNK_MARK;
            if is_unk && prev_unk {
                continue;
            }
            merged.push(id);
            prev_unk = is_unk;
        }
        merged
    }
}

/// Flag on a back-pointer id marking an unknown-character step, so runs can be merged.
const UNK_MARK: u32 = 1 << 31;

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> Option<Unigram> {
        let path = Path::new("models/wan2.1-t2v-1.3b/google/umt5-xxl/tokenizer.json");
        path.exists().then(|| Unigram::from_file(path, 1).unwrap())
    }

    /// Token ids from the Python `tokenizers` library on the same file.
    #[test]
    #[ignore = "needs models/wan2.1-t2v-1.3b"]
    fn matches_reference_ids() {
        let Some(t) = tokenizer() else { return };
        let cases: [(&str, &[u32]); 3] = [
            (
                "A woman in a red coat runs across a rain-soaked station platform at night.",
                &[320, 27502, 301, 289, 4062, 83072, 48083, 14104, 289, 46327, 280, 1967, 161346, 14834, 7016, 367, 10870, 274, 1],
            ),
            ("Close-up: she finds the letter and reads it, shaking.", &[35293, 280, 1753, 283, 3482, 163775, 312, 25270, 333, 5505, 281, 681, 275, 122615, 439, 274, 1]),
            ("Hello,   world!  ", &[23231, 275, 3914, 332, 273, 1]),
        ];
        for (text, want) in cases {
            assert_eq!(t.encode(text).unwrap(), want, "{text:?}");
        }
    }

    #[test]
    fn rejects_non_ascii() {
        let Some(t) = tokenizer() else { return };
        assert!(t.encode("café").is_err());
    }
}
