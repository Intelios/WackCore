//! Lays a conversation out the way a format takes it, for [`Provider::answer`](crate::Provider::answer):
//! which system messages may stand as one, who is speaking, and where the cache marks go.
//!
//! Everything here depends only on the messages up to a point, except a system message Claude
//! reads in place, which also needs the one after it. So a conversation that grows keeps the
//! beginning it had, and the prompt cache holds.

use std::{borrow::Cow, collections::BTreeMap};

use crate::{After, Block, Cache, CachePoint, Extras, Keep, Message, Request, Role, WireFormat};

/// Anthropic refuses a fifth.
const MOST_MARKS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Speaker {
    System,
    User,
    Assistant,
}

/// Where a system message may stand. One that may not goes as user text, which every model reads
/// where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Places {
    Anywhere,
    /// Ahead of everything else.
    Start,
    /// At the start, and between the person and the assistant's reply to them. Claude refuses
    /// a request with one anywhere else.
    BeforeReply,
    /// Anywhere but straight after the assistant or a tool, which Mistral refuses.
    NotAfterReply,
}

pub(crate) struct Turn<'a> {
    pub speaker: Speaker,
    pub message: Cow<'a, Message>,
    /// Only for a format with names: elsewhere it is already in the text.
    pub name: Option<&'a str>,
    /// The cache mark at the end of this message.
    pub keep: Option<Keep>,
}

pub(crate) struct Layout<'a> {
    pub turns: Vec<Turn<'a>>,
    /// How many of `turns` are system messages ahead of everything else.
    pub opening: usize,
    /// The cache mark at the end of [`Request::system`].
    pub system: Option<Keep>,
}

impl<'a> Layout<'a> {
    pub fn new(request: &'a Request, extras: &'a Extras, format: WireFormat, places: Places) -> Self {
        let marks = match &extras.cache {
            Cache::At(points) => marks(request, points),
            Cache::Automatic(_) => BTreeMap::new(),
        };
        let with_names = format == WireFormat::OpenaiChat;
        let mut turns: Vec<Turn<'a>> = Vec::new();
        for (index, message) in request.messages.iter().enumerate() {
            if !speaks(message, format) {
                continue;
            }
            let instructs = extras.system.contains(&index)
                && message.role == Role::User
                && message.content.iter().all(|block| matches!(block, Block::Text { .. }));
            let speaker = match message.role {
                Role::User if instructs => Speaker::System,
                Role::User => Speaker::User,
                Role::Assistant => Speaker::Assistant,
            };
            let name = extras.names.get(&index).map(|name| name.trim()).filter(|name| !name.is_empty());
            turns.push(Turn {
                speaker,
                message: match name {
                    Some(name) if !with_names => Cow::Owned(signed(message, name)),
                    _ => Cow::Borrowed(message),
                },
                name: name.filter(|_| with_names),
                keep: marks.get(&After::Message(index)).copied(),
            });
        }
        let opening = turns.iter().take_while(|turn| turn.speaker == Speaker::System).count();
        place(&mut turns, opening, places);
        let mut layout = Self { turns, opening, system: marks.get(&After::System).copied() };
        if let Cache::Automatic(keep) = extras.cache {
            layout.mark_ends(request, keep);
        }
        layout
    }

    /// The marks for a conversation that only ever grows: the end of its instructions, which the
    /// next one starts with too, and the end of it so far.
    ///
    /// Claude looks no more than twenty blocks back from a mark for what it kept before, and a
    /// reply and what came of it can be longer. So the place the request before this one ended
    /// is marked again. That costs nothing: it was paid for then.
    fn mark_ends(&mut self, request: &Request, keep: Keep) {
        let marked = |turns: &mut [Turn<'_>]| {
            let last = turns.iter_mut().rev().find(|turn| carries(&turn.message));
            last.map(|turn| turn.keep = Some(keep)).is_some()
        };
        if !marked(&mut self.turns[..self.opening]) && instructs(request) {
            self.system = Some(keep);
        }
        let reply = self.turns.iter().rposition(|turn| turn.speaker == Speaker::Assistant);
        marked(&mut self.turns[..reply.unwrap_or(0)]);
        marked(&mut self.turns);
    }

    /// Without a word from the person there is nothing to answer, and a format that keeps its
    /// system prompt apart refuses the empty conversation. The last instruction is then said by them.
    pub fn say_something(&mut self) {
        if self.opening == self.turns.len()
            && let Some(last) = self.turns.last_mut()
        {
            last.speaker = Speaker::User;
            self.opening -= 1;
        }
    }
}

/// Whether `format` sends anything at all for this message.
fn speaks(message: &Message, format: WireFormat) -> bool {
    message.content.iter().any(|block| match block {
        // Anthropic refuses text that is nothing but space.
        Block::Text { text } if format == WireFormat::AnthropicMessages => !text.trim().is_empty(),
        Block::Text { text } => !text.is_empty(),
        Block::Thinking { signature, .. } => signature.is_some() && format == WireFormat::AnthropicMessages,
        Block::Opaque { format: own, .. } => *own == format,
        Block::ToolUse { .. } | Block::ToolResult { .. } | Block::Image { .. } => true,
    })
}

/// The message with who said it in front, for a format with no other way to say so.
pub(crate) fn signed(message: &Message, name: &str) -> Message {
    let mut message = message.clone();
    let first = message.content.iter_mut().find_map(|block| match block {
        Block::Text { text } if !text.is_empty() => Some(text),
        _ => None,
    });
    if let Some(text) = first {
        *text = format!("{name}: {text}");
    }
    message
}

fn place(turns: &mut [Turn<'_>], opening: usize, places: Places) {
    let answers_tools = |turn: &Turn<'_>| turn.message.content.iter().any(|block| matches!(block, Block::ToolResult { .. }));
    match places {
        Places::Anywhere => {}
        Places::Start => {
            for turn in turns[opening..].iter_mut().filter(|turn| turn.speaker == Speaker::System) {
                turn.speaker = Speaker::User;
            }
        }
        Places::NotAfterReply => {
            for at in opening..turns.len() {
                if turns[at].speaker == Speaker::System
                    && (turns[at - 1].speaker == Speaker::Assistant || answers_tools(&turns[at - 1]))
                {
                    turns[at].speaker = Speaker::User;
                }
            }
        }
        // Neighbours are judged together: all of them fit there, or none.
        Places::BeforeReply => {
            let mut at = opening;
            while at < turns.len() {
                let together = turns[at..].iter().take_while(|turn| turn.speaker == Speaker::System).count();
                if together == 0 {
                    at += 1;
                    continue;
                }
                let end = at + together;
                let fits = turns[at - 1].speaker == Speaker::User
                    && turns.get(end).is_none_or(|next| next.speaker == Speaker::Assistant);
                if !fits {
                    turns[at..end].iter_mut().for_each(|turn| turn.speaker = Speaker::User);
                }
                at = end;
            }
        }
    }
}

fn instructs(request: &Request) -> bool {
    request.system.iter().any(|part| !part.text.trim().is_empty())
}

/// Whether a message has words to put a mark on.
fn carries(message: &Message) -> bool {
    message.content.iter().any(|block| match block {
        Block::Text { text } => !text.trim().is_empty(),
        Block::ToolResult { content, .. } => !content.is_empty(),
        _ => false,
    })
}

/// The marks an app asked for that can be sent: on something with text, four at most.
fn marks(request: &Request, points: &[CachePoint]) -> BTreeMap<After, Keep> {
    let there = |point: &&CachePoint| match point.after {
        After::System => instructs(request),
        After::Message(index) => request.messages.get(index).is_some_and(carries),
    };
    let mut marks: BTreeMap<After, Keep> = BTreeMap::new();
    for point in points.iter().filter(there) {
        let keep = marks.entry(point.after).or_insert(point.keep);
        *keep = (*keep).max(point.keep);
    }
    while marks.len() > MOST_MARKS {
        marks.pop_first();
    }
    // What is kept longer has to come first, or the request is refused. Raising an early mark
    // costs nothing: the later one covers the same text, which is paid at the longer rate anyway.
    let mut keep = Keep::FiveMinutes;
    for mark in marks.values_mut().rev() {
        keep = keep.max(*mark);
        *mark = keep;
    }
    marks
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `s`ystem, `u`ser, `a`ssistant, `t`ool results: one letter for each message.
    fn conversation(said: &str) -> (Request, Extras) {
        let mut request = Request::new("some-model");
        let mut extras = Extras::default();
        for (index, who) in said.chars().enumerate() {
            let text = format!("{who}{index}");
            request.messages.push(match who {
                'a' => Message::assistant(text),
                't' => Message::tool_results([Block::result("call", text)]),
                '-' => Message::user(""),
                _ => Message::user(text),
            });
            if who == 's' || who == '-' {
                extras.system.insert(index);
            }
        }
        (request, extras)
    }

    fn laid_out(said: &str, places: Places) -> String {
        let (request, extras) = conversation(said);
        let layout = Layout::new(&request, &extras, WireFormat::OpenaiChat, places);
        layout
            .turns
            .iter()
            .map(|turn| match turn.speaker {
                Speaker::System => 's',
                Speaker::User => 'u',
                Speaker::Assistant => 'a',
            })
            .collect()
    }

    #[test]
    fn a_system_message_stands_where_the_model_reads_it() {
        // Two instructions, a chat, a note four messages deep, and one at the end.
        let chat = "ssauauassuauas";
        assert_eq!(laid_out(chat, Places::Anywhere), chat);
        assert_eq!(laid_out(chat, Places::Start), "ssauauauuuauau");
        // The two after the assistant's words and before the person's can't stay; nor can the last.
        assert_eq!(laid_out(chat, Places::BeforeReply), "ssauauauuuauau");
        // Mistral minds only what comes before.
        assert_eq!(laid_out(chat, Places::NotAfterReply), "ssauauausuauau");

        assert_eq!(laid_out("suasuassausa", Places::BeforeReply), "suauuauuausa");
        assert_eq!(laid_out("sausa", Places::BeforeReply), "sausa");
        assert_eq!(laid_out("sauss", Places::BeforeReply), "sauss");
        assert_eq!(laid_out("sausu", Places::BeforeReply), "sauuu");
        assert_eq!(laid_out("suats", Places::BeforeReply), "suaus");
        assert_eq!(laid_out("suats", Places::NotAfterReply), "suauu");
        assert_eq!(laid_out("suatss", Places::NotAfterReply), "suauus");
    }

    #[test]
    fn an_empty_message_is_nobody() {
        // It isn't sent, so it can't come between two others either.
        assert_eq!(laid_out("-su-sa-", Places::BeforeReply), "susa");
        assert_eq!(laid_out("", Places::Start), "");
    }

    #[test]
    fn a_growing_chat_keeps_its_beginning() {
        for places in [Places::Start, Places::NotAfterReply, Places::BeforeReply] {
            let whole = "ssauauauauaua";
            for end in 3..whole.len() {
                // The note sits a little higher every turn. Everything ahead of it is what it was.
                let mut turn = whole[..end].to_string();
                turn.insert(end - 1, 's');
                assert_eq!(laid_out(&turn, places)[..end - 1], whole[..end - 1], "{places:?} {turn}");
            }
        }
    }

    #[test]
    fn instructions_alone_leave_something_to_answer() {
        let (request, extras) = conversation("ss");
        let mut layout = Layout::new(&request, &extras, WireFormat::AnthropicMessages, Places::BeforeReply);
        assert_eq!(layout.opening, 2);
        layout.say_something();
        assert_eq!((layout.opening, layout.turns[1].speaker), (1, Speaker::User));

        let (request, extras) = conversation("su");
        let mut layout = Layout::new(&request, &extras, WireFormat::AnthropicMessages, Places::BeforeReply);
        layout.say_something();
        assert_eq!((layout.opening, layout.turns.len()), (1, 2));

        let nothing = Request::new("some-model");
        Layout::new(&nothing, &extras, WireFormat::AnthropicMessages, Places::Start).say_something();
    }

    #[test]
    fn only_words_can_be_instructions() {
        let (mut request, mut extras) = conversation("suat");
        extras.system.extend([2, 3, 99]);
        request.messages[1].content.push(Block::Image { media_type: "image/png".into(), data: String::new(), label: None, id: None });
        extras.system.insert(1);
        let layout = Layout::new(&request, &extras, WireFormat::OpenaiChat, Places::Anywhere);
        let speakers: Vec<Speaker> = layout.turns.iter().map(|turn| turn.speaker).collect();
        assert_eq!(speakers, [Speaker::System, Speaker::User, Speaker::Assistant, Speaker::User]);
    }

    #[test]
    fn a_name_goes_in_the_text_where_there_is_no_other_place() {
        let (request, mut extras) = conversation("sua");
        extras.names.extend([(0, "example_user".to_string()), (2, " Ada ".to_string()), (1, "  ".to_string())]);
        let chat = Layout::new(&request, &extras, WireFormat::OpenaiChat, Places::Anywhere);
        assert_eq!(chat.turns.iter().map(|turn| turn.name).collect::<Vec<_>>(), [Some("example_user"), None, Some("Ada")]);
        assert_eq!(chat.turns[2].message.text(), "a2");

        let google = Layout::new(&request, &extras, WireFormat::GoogleGenerativeAi, Places::Start);
        let said: Vec<String> = google.turns.iter().map(|turn| turn.message.text()).collect();
        assert_eq!(said, ["example_user: s0", "u1", "Ada: a2"]);
        assert!(google.turns.iter().all(|turn| turn.name.is_none()));
    }

    fn marked(said: &str, points: Vec<CachePoint>) -> Vec<(After, Keep)> {
        let (request, _) = conversation(said);
        marks(&request.system("Be brief."), &points).into_iter().collect()
    }

    /// The conversation with a `|` after every message that is marked.
    fn marked_by_itself(said: &str) -> (Option<Keep>, String) {
        let (request, extras) = conversation(said);
        let layout = Layout::new(&request, &extras, WireFormat::OpenaiChat, Places::Anywhere);
        let marks = layout.turns.iter().map(|turn| if turn.keep.is_some() { format!("{}|", turn.message.text()) } else { turn.message.text() });
        (layout.system, marks.collect::<String>().replace(|ch: char| ch.is_ascii_digit(), ""))
    }

    #[test]
    fn a_conversation_that_only_grows_is_marked_where_the_last_request_ended_too() {
        assert_eq!(marked_by_itself("ssu"), (None, "ss|u|".into()));
        // Three requests of a loop with tools. Each marks the ends of the ones before and after it.
        assert_eq!(marked_by_itself("suas"), (None, "s|u|as|".into()));
        assert_eq!(marked_by_itself("uau"), (None, "u|au|".into()));
        assert_eq!(marked_by_itself("uauau"), (None, "uau|au|".into()));
        assert_eq!(marked_by_itself("ua"), (None, "u|a|".into()));
        assert_eq!(marked_by_itself("s"), (None, "s|".into()));
        assert_eq!(marked_by_itself(""), (None, String::new()));

        // Instructions of the request's own, with an hour asked for.
        let (request, mut extras) = conversation("u");
        extras.cache = Cache::Automatic(Keep::Hour);
        let request = request.system("Be brief.");
        let layout = Layout::new(&request, &extras, WireFormat::OpenaiChat, Places::Anywhere);
        assert_eq!((layout.system, layout.turns[0].keep), (Some(Keep::Hour), Some(Keep::Hour)));
    }

    #[test]
    fn a_reply_with_nothing_but_calls_carries_no_mark() {
        let mut request = Request::new("some-model").message(Message::user("u"));
        request.messages.push(Message {
            role: Role::Assistant,
            content: vec![Block::ToolUse { id: "call".into(), name: "read".into(), input: serde_json::json!({}) }],
        });
        request.messages.push(Message::tool_results([Block::result("call", "all of it")]));
        let extras = Extras::default();
        let kept = |request: &Request| -> Vec<bool> {
            let layout = Layout::new(request, &extras, WireFormat::AnthropicMessages, Places::Start);
            layout.turns.iter().map(|turn| turn.keep.is_some()).collect()
        };
        assert_eq!(kept(&request), [true, false, true]);
        request.messages.pop();
        assert_eq!(kept(&request), [true, false]);
    }

    #[test]
    fn marks_go_on_words_and_the_latest_four_win() {
        use After::{Message, System};
        use Keep::{FiveMinutes, Hour};
        let at = |index| CachePoint::message(index, FiveMinutes);

        // An empty message, one that isn't there, and the same place twice.
        assert_eq!(marked("s-ua", vec![at(1), at(9), at(2), at(2)]), [(Message(2), FiveMinutes)]);
        assert_eq!(
            marked("suauaua", vec![at(6), at(0), CachePoint::system(FiveMinutes), at(3), at(2), at(1)]),
            [1, 2, 3, 6].map(|index| (Message(index), FiveMinutes))
        );
        // An hour after five minutes would be refused.
        assert_eq!(
            marked("suaua", vec![CachePoint::system(FiveMinutes), at(1), CachePoint::message(3, Hour), at(4)]),
            [(System, Hour), (Message(1), Hour), (Message(3), Hour), (Message(4), FiveMinutes)]
        );
        assert_eq!(marked("sua", vec![at(1), CachePoint::message(1, Hour)]), [(Message(1), Hour)]);
        assert_eq!(marked("sua", vec![]), []);
    }
}
