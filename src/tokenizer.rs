//! Qwen2/Qwen3 byte-level BPE tokenizer, read from `tokenizer.json`.
//!
//! Written here because the `tokenizers` crate is Apache-2.0 only, which the
//! licence policy rejects. It follows the published pipeline: special tokens
//! are split out first, then the pre-tokeniser regex, then byte-level BPE.
//!
//! Limitations, stated rather than hidden:
//! - Text must be ASCII. The file's normaliser is NFC, and NFC needs Unicode
//!   tables we do not ship yet, so non-ASCII text is an error for now.
//! - The regex's `\p{L}`, `\p{N}` and `\s` use Rust's `char` classes. These
//!   match exactly for ASCII and approximately beyond it.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::error::{Error, Result};

/// Token id of `<|endoftext|>`, which is also the pad token.
pub const PAD_ID: u32 = 151_643;

#[derive(Deserialize)]
struct TokenizerFile {
    model: ModelSection,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(Deserialize)]
struct ModelSection {
    vocab: HashMap<String, u32>,
    merges: Vec<Merge>,
}

/// Merges appear either as `"a b"` or as `["a", "b"]`, depending on the export.
#[derive(Deserialize)]
#[serde(untagged)]
enum Merge {
    Pair([String; 2]),
    Text(String),
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
}

/// A loaded tokenizer.
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    /// Pair rank: a lower rank merges first.
    ranks: HashMap<(String, String), usize>,
    /// Special tokens, longest first so overlapping names match greedily.
    specials: Vec<(String, u32)>,
    /// GPT-2 byte-to-character table.
    byte_chars: [char; 256],
}

impl Tokenizer {
    /// Loads `tokenizer.json`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let file: TokenizerFile = serde_json::from_str(&text)
            .map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        let mut ranks = HashMap::with_capacity(file.model.merges.len());
        for (rank, merge) in file.model.merges.into_iter().enumerate() {
            let (a, b) = match merge {
                Merge::Pair([a, b]) => (a, b),
                Merge::Text(line) => {
                    let (a, b) = line
                        .split_once(' ')
                        .ok_or_else(|| Error::Model(format!("bad merge line {rank}")))?;
                    (a.to_string(), b.to_string())
                }
            };
            ranks.insert((a, b), rank);
        }
        let mut specials: Vec<(String, u32)> = file
            .added_tokens
            .into_iter()
            .map(|t| (t.content, t.id))
            .collect();
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        Ok(Tokenizer {
            vocab: file.model.vocab,
            ranks,
            specials,
            byte_chars: byte_to_char_table(),
        })
    }

    /// Encodes text that contains no special tokens (they are matched too).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if !text.is_ascii() {
            return Err(Error::Model(
                "non-ASCII text needs NFC normalisation, which the Rust tokenizer does not implement yet"
                    .into(),
            ));
        }
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Earliest special token in the remaining text, if any.
            let next = self
                .specials
                .iter()
                .filter_map(|(s, id)| rest.find(s.as_str()).map(|pos| (pos, s.len(), *id)))
                .min_by_key(|&(pos, len, _)| (pos, std::cmp::Reverse(len)));
            match next {
                Some((pos, len, id)) => {
                    self.encode_plain(&rest[..pos], &mut ids)?;
                    ids.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_plain(rest, &mut ids)?;
                    break;
                }
            }
        }
        Ok(ids)
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        for piece in pre_tokenize(text) {
            let mapped: Vec<String> = piece
                .bytes()
                .map(|b| self.byte_chars[usize::from(b)].to_string())
                .collect();
            for sym in self.bpe(mapped) {
                let id = self.vocab.get(&sym).ok_or_else(|| {
                    Error::Model(format!("token '{sym}' is not in the vocabulary"))
                })?;
                ids.push(*id);
            }
        }
        Ok(())
    }

    /// Applies merges to one pre-token until no ranked pair remains.
    fn bpe(&self, mut word: Vec<String>) -> Vec<String> {
        while word.len() > 1 {
            // The adjacent pair with the lowest merge rank, and that rank.
            let mut best: Option<(usize, &(String, String))> = None;
            for i in 0..word.len() - 1 {
                let pair = (word[i].clone(), word[i + 1].clone());
                if let Some((rank, key)) = self.ranks.get_key_value(&pair).map(|(k, &r)| (r, k)) {
                    if best.is_none_or(|(r, _)| rank < r) {
                        best = Some((rank, key));
                    }
                }
            }
            let Some((_, (a, b))) = best else { break };
            let (a, b) = (a.clone(), b.clone());
            // Merge every non-overlapping occurrence of the pair, left to right.
            let mut merged = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                    merged.push(format!("{a}{b}"));
                    i += 2;
                } else {
                    merged.push(word[i].clone());
                    i += 1;
                }
            }
            word = merged;
        }
        word
    }
}

/// The GPT-2 byte-to-unicode mapping used by byte-level BPE.
fn byte_to_char_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let code = if printable {
            b
        } else {
            let c = 256 + extra;
            extra += 1;
            c
        };
        table[b as usize] = char::from_u32(code).expect("valid code point");
    }
    table
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_space(c: char) -> bool {
    c.is_whitespace()
}

/// Neither whitespace, letter nor number.
fn is_other(c: char) -> bool {
    !is_space(c) && !is_letter(c) && !is_number(c)
}

/// Splits text the way the Qwen pre-tokeniser regex does. The regex is
///
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
///
/// Its alternatives are tried in order at each position, leftmost first, so
/// the scanner below does the same.
fn pre_tokenize(text: &str) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let end = match_at(&cs, i);
        out.push(cs[i..end].iter().collect());
        i = end;
    }
    out
}

fn match_at(cs: &[char], i: usize) -> usize {
    let n = cs.len();
    let c = cs[i];

    // 1. Contractions, case-insensitive.
    if c == '\'' {
        for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
            let len = suffix.len();
            if i + 1 + len <= n
                && cs[i + 1..i + 1 + len]
                    .iter()
                    .zip(suffix.chars())
                    .all(|(a, b)| a.to_ascii_lowercase() == b)
            {
                return i + 1 + len;
            }
        }
    }

    // 2. One optional non-letter, non-number, non-newline char, then letters.
    if !matches!(c, '\r' | '\n') && !is_letter(c) && !is_number(c)
        && i + 1 < n && is_letter(cs[i + 1])
    {
        let mut j = i + 1;
        while j < n && is_letter(cs[j]) {
            j += 1;
        }
        return j;
    }
    if is_letter(c) {
        let mut j = i;
        while j < n && is_letter(cs[j]) {
            j += 1;
        }
        return j;
    }

    // 3. A single number.
    if is_number(c) {
        return i + 1;
    }

    // 4. An optional space, one or more "other" chars, then trailing newlines.
    {
        let mut j = i;
        if cs[j] == ' ' && j + 1 < n && is_other(cs[j + 1]) {
            j += 1;
        }
        if is_other(cs[j]) {
            while j < n && is_other(cs[j]) {
                j += 1;
            }
            while j < n && matches!(cs[j], '\r' | '\n') {
                j += 1;
            }
            return j;
        }
    }

    if is_space(c) {
        // Whole whitespace run, and where it ends.
        let mut k = i;
        while k < n && is_space(cs[k]) {
            k += 1;
        }
        // 5. Whitespace up to and including the last newline in the run.
        if let Some(p) = (i..k).rev().find(|&p| matches!(cs[p], '\r' | '\n')) {
            return p + 1;
        }
        // 6. Whitespace not followed by a non-space char: give back one char
        //    when the run is followed by a non-space char.
        if k == n {
            return k;
        }
        if k - i >= 2 {
            return k - 1;
        }
        // 7. Plain whitespace run of one char.
        return k;
    }

    i + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(s: &str) -> Vec<String> {
        pre_tokenize(s)
    }

    #[test]
    fn pre_tokenizer_splits_words_numbers_and_punctuation() {
        assert_eq!(pieces("Hello, world!"), vec!["Hello", ",", " world", "!"]);
        assert_eq!(pieces("a 123b"), vec!["a", " ", "1", "2", "3", "b"]);
    }

    #[test]
    fn pre_tokenizer_handles_whitespace_runs() {
        // Two spaces before a word: the last space joins the word.
        assert_eq!(pieces("a  b"), vec!["a", " ", " b"]);
        // Trailing whitespace stays together.
        assert_eq!(pieces("a  "), vec!["a", "  "]);
        // Newlines end a whitespace piece.
        assert_eq!(pieces("a\n\nb"), vec!["a", "\n\n", "b"]);
    }

    #[test]
    fn pre_tokenizer_matches_contractions() {
        assert_eq!(pieces("don't"), vec!["don", "'t"]);
        assert_eq!(pieces("I'LL"), vec!["I", "'LL"]);
    }

    #[test]
    fn byte_table_is_a_bijection() {
        let t = byte_to_char_table();
        let mut seen = std::collections::HashSet::new();
        for c in t {
            assert!(seen.insert(c));
        }
        // Printable ASCII maps to itself.
        assert_eq!(t[usize::from(b'A')], 'A');
        // Space maps outside ASCII, as in GPT-2.
        assert_eq!(t[usize::from(b' ')], 'Ġ');
    }
}

/// The chat-formatted prompt the FLUX.2 klein pipeline encodes: one user
/// turn, then the assistant prefix with thinking disabled.
pub fn chat_user_prompt(prompt: &str) -> String {
    format!(
        "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
}

#[cfg(test)]
mod reference_tests {
    use super::*;
    use crate::safetensors::{Dtype, Header};
    use std::path::PathBuf;

    fn model_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("flux2-klein-4b")
    }

    /// Reads an int64 tensor from a reference file.
    fn read_i64(header: &Header, name: &str) -> Vec<i64> {
        let t = header.get(name).expect("tensor present");
        assert_eq!(t.dtype, Dtype::I64);
        header
            .read_bytes(t)
            .unwrap()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn matches_diffusers_token_ids_when_present() {
        let dir = model_dir();
        let reference = dir.join("refs").join("text_encoder_courier.safetensors");
        let tokenizer_path = dir.join("tokenizer").join("tokenizer.json");
        if !reference.exists() || !tokenizer_path.exists() {
            eprintln!("skipping: references or tokenizer not downloaded");
            return;
        }
        let tok = Tokenizer::from_file(&tokenizer_path).unwrap();
        let header = Header::read(&reference).unwrap();
        let prompt = "A courier arrives at a rainy station at night";

        let ids = read_i64(&header, "input_ids");
        let mask = read_i64(&header, "attention_mask");
        let real: Vec<u32> = ids
            .iter()
            .zip(&mask)
            .filter(|(_, &m)| m == 1)
            .map(|(&i, _)| i as u32)
            .collect();

        let got = tok.encode(&chat_user_prompt(prompt)).unwrap();
        assert_eq!(got, real, "token ids differ from diffusers");
        // Padding to the reference length: right-padded with <|endoftext|>.
        assert!(ids[real.len()..].iter().all(|&i| i == i64::from(PAD_ID)));
    }

    #[test]
    fn special_tokens_are_not_split() {
        let dir = model_dir();
        let tokenizer_path = dir.join("tokenizer").join("tokenizer.json");
        if !tokenizer_path.exists() {
            eprintln!("skipping: tokenizer not downloaded");
            return;
        }
        let tok = Tokenizer::from_file(&tokenizer_path).unwrap();
        let ids = tok.encode("<|im_start|>user").unwrap();
        assert_eq!(ids[0], 151_644);
        assert!(tok.encode("café").is_err());
    }
}
