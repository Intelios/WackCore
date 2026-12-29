//! Reasoning that arrives inside the reply's own text, between tags: `<think>…</think>`, as many
//! local servers and Google's Chat Completions write it.

const NAMES: [&str; 3] = ["think", "thinking", "thought"];

/// Tells the reply from the reasoning in it, a piece at a time.
///
/// Only pairs count. A closing tag with nothing open, or an opening one inside a thought, is
/// ordinary text, so an answer that merely mentions a tag keeps it. A thought never closed runs
/// to the end.
#[derive(Default)]
pub(crate) struct Thoughts {
    inside: bool,
    /// The end of what has arrived, for as long as it could still become a tag.
    held: String,
}

impl Thoughts {
    /// Hands each stretch of `piece` to `out`, with whether it is reasoning.
    pub fn push(&mut self, piece: &str, mut out: impl FnMut(bool, &str)) {
        let mut text = std::mem::take(&mut self.held);
        text.push_str(piece);
        // `from` is where the stretch not handed out yet begins, `at` how far it has been read.
        let (mut from, mut at) = (0, 0);
        while let Some(open) = text[at..].find('<').map(|offset| at + offset) {
            match tag(&text[open..]) {
                Tag::None => at = open + 1,
                Tag::Whole { length, closing } if closing == self.inside => {
                    if open > from {
                        out(self.inside, &text[from..open]);
                    }
                    self.inside = !self.inside;
                    at = open + length;
                    from = at;
                }
                Tag::Whole { length, .. } => at = open + length,
                Tag::Maybe => {
                    if open > from {
                        out(self.inside, &text[from..open]);
                    }
                    self.held = text.split_off(open);
                    return;
                }
            }
        }
        if from < text.len() {
            out(self.inside, &text[from..]);
        }
    }

    /// What was held back in case, once nothing more can come.
    pub fn finish(&mut self, mut out: impl FnMut(bool, &str)) {
        let held = std::mem::take(&mut self.held);
        if !held.is_empty() {
            out(self.inside, &held);
        }
    }
}

enum Tag {
    None,
    /// All there is so far fits one.
    Maybe,
    Whole { length: usize, closing: bool },
}

/// Reads the tag at the start of `text`, which begins with `<`.
fn tag(text: &str) -> Tag {
    let closing = text[1..].starts_with('/');
    let name_at = 1 + usize::from(closing);
    let rest = &text[name_at..];
    let letters = rest.bytes().take_while(u8::is_ascii_alphabetic).count();
    let name = rest[..letters].to_ascii_lowercase();
    let after = &rest[letters..];
    if after.is_empty() {
        return if NAMES.iter().any(|known| known.starts_with(&name)) { Tag::Maybe } else { Tag::None };
    }
    if !NAMES.contains(&name.as_str()) {
        return Tag::None;
    }
    let end = after.trim_start_matches(char::is_whitespace);
    match end.chars().next() {
        None => Tag::Maybe,
        Some('>') => Tag::Whole { length: text.len() - end.len() + 1, closing },
        Some(_) => Tag::None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (what was said, what was thought)
    fn split(pieces: &[&str]) -> (String, String) {
        let mut thoughts = Thoughts::default();
        let (mut said, mut thought) = (String::new(), String::new());
        let mut out = |inside: bool, text: &str| if inside { thought.push_str(text) } else { said.push_str(text) };
        for piece in pieces {
            thoughts.push(piece, &mut out);
        }
        thoughts.finish(&mut out);
        (said, thought)
    }

    #[test]
    fn thoughts_are_told_from_the_reply() {
        for (text, said, thought) in [
            ("<think>Hm.</think>\n\nHello.", "\n\nHello.", "Hm."),
            ("<Thinking >Hm.</THINKING\n>Hello.", "Hello.", "Hm."),
            ("A<thought>b</think>c<think>d</thought>e", "Ace", "bd"),
            // Never closed.
            ("Hello.<think>But then", "Hello.", "But then"),
            // Nothing opened it, and one inside another.
            ("a</think>b", "a</think>b", ""),
            ("<think>a<think>b</think>c", "c", "a<think>b"),
            // Not one of them.
            ("1 < 2, <thinker>, <think/>, <b>bold</b>, < think>", "1 < 2, <thinker>, <think/>, <b>bold</b>, < think>", ""),
            ("cut short <thi", "cut short <thi", ""),
            ("é<think>è</think>ê", "éê", "è"),
        ] {
            assert_eq!(split(&[text]), (said.to_string(), thought.to_string()), "{text}");
        }
    }

    #[test]
    fn it_makes_no_difference_where_a_piece_ends() {
        let text = "é<think>1 < 2 <thin air></think >Hello</think> <<think>x</thinking>y<think";
        let whole = split(&[text]);
        assert_eq!(whole.1, "1 < 2 <thin air>x");
        let ends: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
        for &first in &ends {
            for &second in ends.iter().filter(|second| **second >= first) {
                assert_eq!(split(&[&text[..first], &text[first..second], &text[second..]]), whole, "{first} {second}");
            }
        }
        let letters: Vec<String> = text.chars().map(String::from).collect();
        assert_eq!(split(&letters.iter().map(String::as_str).collect::<Vec<_>>()), whole);
    }

    #[test]
    fn plain_text_is_never_held_back() {
        let mut thoughts = Thoughts::default();
        let mut seen = Vec::new();
        for piece in ["Hello ", "there <", "3", " and <thi", "stle>"] {
            thoughts.push(piece, |_, text| seen.push(text.to_string()));
        }
        assert_eq!(seen, ["Hello ", "there ", "<3", " and ", "<thistle>"]);
    }
}
