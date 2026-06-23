use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::LazyLock;
use anyhow::{Context, Result};
use regex::Regex;

static PAT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"
    ).unwrap()
});

static WHITESPACE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());

// Returns (bs, cs) in the exact insertion order of the Python bytes_to_unicode().
// Order matters: the position of cs[i] in the vocab determines its token ID.
fn bytes_to_unicode() -> (Vec<u8>, Vec<char>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    let mut cs: Vec<char> = Vec::with_capacity(256);

    // Initial ranges map to themselves
    for b in 33u8..=126 {
        bs.push(b);
        cs.push(char::from_u32(b as u32).unwrap());
    }
    for b in 161u8..=172 {
        bs.push(b);
        cs.push(char::from_u32(b as u32).unwrap());
    }
    for b in 174u8..=255 {
        bs.push(b);
        cs.push(char::from_u32(b as u32).unwrap());
    }

    // Remaining bytes in 0..256 ascending order map to codepoints 256+n
    let initial: HashSet<u8> = bs.iter().copied().collect();
    let mut n = 0u32;
    let mut b: u16 = 0;
    loop {
        if !initial.contains(&(b as u8)) {
            bs.push(b as u8);
            cs.push(char::from_u32(256 + n).unwrap());
            n += 1;
        }
        if b == 255 {
            break;
        }
        b += 1;
    }

    (bs, cs)
}

// Minimal HTML entity decoder for the two-pass unescape in basic_clean().
fn html_unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut result = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        result.push_str(&rest[..amp]);
        rest = &rest[amp + 1..];
        // Look for ';' within a reasonable window
        match rest.find(';') {
            Some(semi) if semi <= 10 => {
                let entity = &rest[..semi];
                let replacement: Option<&str> = match entity {
                    "amp" => Some("&"),
                    "lt" => Some("<"),
                    "gt" => Some(">"),
                    "quot" => Some("\""),
                    "apos" => Some("'"),
                    "nbsp" => Some("\u{00A0}"),
                    _ => None,
                };
                if let Some(rep) = replacement {
                    result.push_str(rep);
                    rest = &rest[semi + 1..];
                    continue;
                }
                // Numeric reference: &#NNN; or &#xHHH;
                if entity.starts_with('#') {
                    let num = &entity[1..];
                    let cp = if num.to_ascii_lowercase().starts_with('x') {
                        u32::from_str_radix(&num[1..], 16).ok()
                    } else {
                        num.parse::<u32>().ok()
                    };
                    if let Some(ch) = cp.and_then(char::from_u32) {
                        result.push(ch);
                        rest = &rest[semi + 1..];
                        continue;
                    }
                }
                // Unrecognised — keep verbatim
                result.push('&');
                result.push_str(entity);
                result.push(';');
                rest = &rest[semi + 1..];
            }
            _ => result.push('&'),
        }
    }
    result.push_str(rest);
    result
}

// Note: ftfy.fix_text() (mojibake repair) is not implemented.
// Inputs with encoding errors will not be corrected to exactly match
// the Python reference for those specific cases.
fn basic_clean(text: &str) -> String {
    let t = html_unescape(text);
    let t = html_unescape(&t);
    t.trim().to_string()
}

fn whitespace_clean(text: &str) -> String {
    WHITESPACE_RE.replace_all(text, " ").trim().to_string()
}

fn get_pairs(word: &[String]) -> HashSet<(String, String)> {
    word.windows(2)
        .map(|w| (w[0].clone(), w[1].clone()))
        .collect()
}

pub struct BpeTokenizer {
    byte_encoder: HashMap<u8, char>,
    byte_decoder: HashMap<char, u8>,
    encoder: HashMap<String, u32>,
    decoder: HashMap<u32, String>,
    bpe_ranks: HashMap<(String, String), usize>,
    cache: HashMap<String, String>,
}

impl BpeTokenizer {
    pub fn from_file<P: AsRef<Path>>(bpe_path: P) -> Result<Self> {
        let path = bpe_path.as_ref();
        let content =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;

        let (bs, cs) = bytes_to_unicode();
        let byte_encoder: HashMap<u8, char> =
            bs.iter().copied().zip(cs.iter().copied()).collect();
        let byte_decoder: HashMap<char, u8> =
            cs.iter().copied().zip(bs.iter().copied()).collect();

        // Skip header line, take exactly 48894 merge rules (mirrors Python's [1:49152-256-2+1])
        let merge_count = 49152 - 256 - 2; // 48894
        let lines: Vec<&str> = content.lines().collect();
        let merges: Vec<(String, String)> = lines[1..]
            .iter()
            .filter(|l| !l.trim().is_empty())
            .take(merge_count)
            .map(|line| {
                let mut it = line.splitn(2, ' ');
                let a = it.next().unwrap_or("").to_string();
                let b = it.next().unwrap_or("").to_string();
                (a, b)
            })
            .collect();

        // Build vocab in the same order Python does
        let mut vocab: Vec<String> = Vec::with_capacity(49408);
        for &c in &cs {
            vocab.push(c.to_string());
        }
        for &c in &cs {
            vocab.push(format!("{}</w>", c));
        }
        for (a, b) in &merges {
            vocab.push(format!("{}{}", a, b));
        }
        vocab.push("<|startoftext|>".to_string());
        vocab.push("<|endoftext|>".to_string());

        let encoder: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        let decoder: HashMap<u32, String> =
            encoder.iter().map(|(s, &i)| (i, s.clone())).collect();

        let bpe_ranks: HashMap<(String, String), usize> = merges
            .iter()
            .enumerate()
            .map(|(i, (a, b))| ((a.clone(), b.clone()), i))
            .collect();

        let mut cache = HashMap::new();
        cache.insert("<|startoftext|>".to_string(), "<|startoftext|>".to_string());
        cache.insert("<|endoftext|>".to_string(), "<|endoftext|>".to_string());

        Ok(Self {
            byte_encoder,
            byte_decoder,
            encoder,
            decoder,
            bpe_ranks,
            cache,
        })
    }

    fn bpe_inner(&mut self, token: &str) -> String {
        if let Some(hit) = self.cache.get(token) {
            return hit.clone();
        }

        let chars: Vec<char> = token.chars().collect();
        if chars.is_empty() {
            return String::new();
        }

        // Initial word representation: all chars as individual strings,
        // last char gets the </w> suffix
        let mut word: Vec<String> = if chars.len() == 1 {
            vec![format!("{}</w>", chars[0])]
        } else {
            let mut w: Vec<String> = chars[..chars.len() - 1]
                .iter()
                .map(|c| c.to_string())
                .collect();
            w.push(format!("{}</w>", chars[chars.len() - 1]));
            w
        };

        let mut pairs = get_pairs(&word);
        if pairs.is_empty() {
            let result = format!("{}</w>", token);
            self.cache.insert(token.to_string(), result.clone());
            return result;
        }

        loop {
            let best = pairs
                .iter()
                .min_by_key(|(a, b)| {
                    self.bpe_ranks
                        .get(&(a.clone(), b.clone()))
                        .copied()
                        .unwrap_or(usize::MAX)
                })
                .cloned();

            let (first, second) = match best {
                Some(bg) if self.bpe_ranks.contains_key(&bg) => bg,
                _ => break,
            };

            let mut new_word: Vec<String> = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                let j = word[i..].iter().position(|s| s == &first).map(|p| p + i);
                match j {
                    Some(j) => {
                        new_word.extend_from_slice(&word[i..j]);
                        i = j;
                        if word[i] == first && i + 1 < word.len() && word[i + 1] == second {
                            new_word.push(format!("{}{}", first, second));
                            i += 2;
                        } else {
                            new_word.push(word[i].clone());
                            i += 1;
                        }
                    }
                    None => {
                        new_word.extend_from_slice(&word[i..]);
                        break;
                    }
                }
            }

            word = new_word;
            if word.len() == 1 {
                break;
            }
            pairs = get_pairs(&word);
        }

        let result = word.join(" ");
        self.cache.insert(token.to_string(), result.clone());
        result
    }

    pub fn encode(&mut self, text: &str) -> Vec<u32> {
        let text = whitespace_clean(&basic_clean(text)).to_lowercase();
        let mut tokens: Vec<u32> = Vec::new();
        for m in PAT.find_iter(&text) {
            let encoded: String = m
                .as_str()
                .bytes()
                .filter_map(|b| self.byte_encoder.get(&b).copied())
                .collect();
            for part in self.bpe_inner(&encoded).split(' ') {
                if let Some(&id) = self.encoder.get(part) {
                    tokens.push(id);
                }
            }
        }
        tokens
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let text: String = tokens
            .iter()
            .filter_map(|t| self.decoder.get(t))
            .flat_map(|s| s.chars())
            .collect();
        let bytes: Vec<u8> = text
            .chars()
            .filter_map(|c| self.byte_decoder.get(&c).copied())
            .collect();
        String::from_utf8_lossy(&bytes)
            .replace("</w>", " ")
            .trim()
            .to_string()
    }

    /// Tokenize text to a fixed-length sequence.
    ///
    /// Returns [SOT, ...tokens[:n_text-1], EOT] padded to n_text+1 with EOT
    /// when pad=true. Mirrors Python's BPETokenizer.tokenize() (unwrapped).
    pub fn tokenize(&mut self, text: &str, n_text: usize, pad: bool) -> Vec<u32> {
        let sot = *self.encoder.get("<|startoftext|>").expect("SOT missing from vocab");
        let eot = *self.encoder.get("<|endoftext|>").expect("EOT missing from vocab");

        let inner = self.encode(text);
        let mut result = Vec::with_capacity(n_text + 1);
        result.push(sot);
        result.extend(inner.into_iter().take(n_text - 1));
        result.push(eot);

        if pad {
            let needed = (n_text + 1).saturating_sub(result.len());
            result.extend(std::iter::repeat(eot).take(needed));
        }
        result
    }

    pub fn sot(&self) -> u32 {
        *self.encoder.get("<|startoftext|>").unwrap()
    }

    pub fn eot(&self) -> u32 {
        *self.encoder.get("<|endoftext|>").unwrap()
    }
}
