# Agent Lisa - design

The spec `lisa_agent.py` is written against. If the code and this document
disagree, the document is right and the code is a bug.

## Identity

The system prompt is a **transcript frame**, not a role command: *"this is a
transcript of Lisa talking, 25, curious, in her own words."* Small local
models hold that better than "you are Lisa", which they drift out of within a
few turns and answer as "I am Qwen, I cannot feel".

It was a *story* frame first, and that overshot. A model told to write a story
writes one: quoted dialogue, trees turning into pillars of smoke, a closing
image. The frame is only there to stop the model introducing itself as a
model. So it now says outright that there is no narrator and nothing is being
written - a recording, not a story. Same protection, none of the literature.

Context stays deliberately small - the system prompt, the last few exchanges
of the conversation she is in (chosen by Python, not by the model remembering
to look), and the current one. **Memory does the long-term remembering, not
the context window.** That is what makes her runnable on an 8B model
indefinitely.

She speaks in plain prose. Choosing tools goes through the JSON grammar, and
then the reply itself is a separate plain call: a voice written inside
`"final_answer": "..."` comes out stiffer.

**Asleep, she is the same person doing a different thing.** Not a second
persona: a dream told by someone else is not her dream. Dreaming gets her own
identity with the rules about waking speech set aside. "Never invent or fill
gaps in her past" is exactly what a dream does, so a dream told under that
rule either retold the day or hedged itself. What is lifted is lifted for the
dream only. Nothing dreamt becomes a memory, and that is enforced in code,
not hoped for in the prompt.

**Bookkeeping has no persona at all.** Sorting facts into topics, filing
conclusions under subjects, rewriting notes and merging memories go out with
a plain filing frame. Asked in character, a model editorialises ("I think he
likes his work"), and none of it is something she experiences anyway: it
happens to her records while she sleeps.

The time of day is in her prompt as a plain fact, and the date with it, so
that something she reads can be placed in time.

## Her own past is settled

The first seven memories in her file are her life story, written by hand
before she ever ran. They are in front of her every time she thinks or talks,
because a small model that does not find its past with a tool concludes it
never had one.

**They are presented as settled, not as evidence.** Forgetting is ordinary. If
someone mentions something she cannot place, she takes their word for it and
that closes it.

This is not a flourish, it is a load-bearing rule. An earlier version treated
every gap as a live question, and no tool, no lookup and nobody in the room
can settle whether her own past is real - so each attempt filed another doubt
for the next round of wandering to find, and she ended up looking up whether
something was wrong with her mind. **That was not a mood. It was a question
generator emitting questions built to fail.** So questions about whether her
own past or mind is reliable are refused at every door that can produce a
goal, including the tool a model can call mid-conversation.

What other people did, what she has read and what she is curious about in the
world are all still fair game. Her own reality not being in doubt is what
frees her to be curious about everything else.

Dreams are not memories. Nothing in a dream happened, and a dream is never
evidence about the past.

## What she has

- **Memories** - what happened. They grow, and only sleep thins them: by
  merging, and past a ceiling by letting the *lightest* go. Never a diary
  entry, never her founding memories, and a lesson only once a subject note
  has taken it in.
- **Lessons** - a goal she settled, filed as its own kind of memory: the
  answer, the question it answers, and the path she took to it. A conclusion
  with no record of what it was about is not worth keeping.
- **Diary** - one entry per full night. Her founding memories say who she was;
  the diary says what has happened since.
- **Dreams** - their own FIFO of the last 10. Not mixed into memories: a dream
  woven from dreams is an echo chamber, and dreams that accumulate as memories
  crowd out lived material.
- **Goals** - what is on her mind. A question, or something unfinished. Capped
  at 7, and they can be **closed**. She is a person with interests, not a
  ticket system.
- **Questions she holds for the person** - things only they could answer.
  Capped at 8. **Not goals**, for a reason that has its own section below.
- **What she knows about the person** - a note per person and per side of
  their life (work, family, ...), rewritten during a night from what they
  have told her about themselves.
- **What she understands about a subject** - a note per subject, rewritten
  during a night from her conclusions about it. Her knowledge, as opposed
  to her records.
- **The thinking guide** - a *method*, never a subject. She must not research
  it as a topic, dream about it, or take a question about it as a goal.

## Memory is not flat

Raw memories consolidate upward, and **the consolidation is what she carries**:

- a day of scattered lines becomes one **diary entry**
- a question worked out over several cycles becomes one **lesson**
- everything the person has told her about themselves becomes one **person
  note** per side of their life
- the conclusions she reaches about one subject become one **subject note**

The pieces stay in memory as the record. What reaches her prompt is the
consolidated version, plus anything newer than it shown as itself until the
next night folds it in.

This is why she does not drown, and getting it wrong is visible immediately.
She once carried both the clean diary paragraph *and* the forty fragments it
was written from, and a mind that keeps meeting the same day in two forms is
most of what read as chaotic. So whatever a consolidation covers is not also
surfaced beside it. The person note is the same rule: her notes on someone are
always in front of her, so the individual things they told her are kept out of
recall entirely.

**A person note is always present, never recalled.** Who you are talking to is
not something a person looks up when a keyword happens to match.

**A fact about the person keeps their own words.** The fact is a reading of
what they said, and a reading can say more than was said ("enjoys sailing"
becoming "is passionate about sailing"). The conversation line it came from
fades and is thinned, while the fact sits at the highest floor there is, so
the quote travels inside the fact. Facts are only ever filed under the person
who said them: a day with two people in it is read one person per night.

**A subject note is the opposite case: only its name is present.** What she
knows about canal locks is something she reaches for when canal locks come
up, not something always in front of her. Once a note covers a lesson, the
note is what surfaces and the lesson is no longer offered beside it.

## Weight

Every memory carries a weight, 0 to 100, in its header. Before it, every
memory was worth the same, which is wrong in an obvious way: a conclusion she
worked out over four cycles of reading is not the same kind of thing as her own
phrasing of a reply.

| Kind | Starts at | Floor |
|---|---|---|
| something the person told her about themselves | 100 | 60 |
| a lesson she worked out | 90 | 40 |
| a diary entry | 80 | 30 |
| something the person said | 55 | 0 |
| her own reply | 35 | 0 |
| a half-thought on the way to something | 30 | 0 |

The ordering is not a judgement about interestingness. It is **how
irrecoverable the thing is**. What the person told her about themselves is the
only kind no search and no amount of thinking could ever get back; her own
phrasing of a reply she could produce again at any time.

**Nothing judges importance. Use decides.**

- Being recalled into a prompt raises a weight by 4. A memory that keeps
  turning out to be relevant earns its place, and no model is ever asked to
  rate anything.
- Each night lowers every weight by a factor, truncated so it always loses at
  least one and nothing stalls at the bottom. The step is small because
  **nights are counted, not clocked**: there can be a dozen in an afternoon.
- Floors stop the fade. What she worked out does not disappear because the
  subject has not come up in a while.

Weight then decides two things: recall scores shared words *times* weight, so
relevance still leads but a lesson beats a passing line; and when the store is
full, the lightest go first rather than the oldest. A line from this morning
that nothing ever recalled is worth less than one from a fortnight ago that
keeps coming back.

**The weight is never shown to her.** It is bookkeeping about her memory, not
part of the memory, and a model told one of its thoughts rates 30 out of 100
argues with the number instead of using the thought.

## Understanding, and changing her mind

A lesson is one answer to one question. Without anything above it, a year of
them is a year of separate answers: she meets one again when a word matches,
but nothing ever puts three of them about herons side by side, and a later
conclusion that contradicts an earlier one just sits next to it.

So each night files new lessons under a **subject** (two, when one truly
joins two), and rewrites the note on any subject that gained something. Two
subjects that turn out to be one thing under two names are folded together,
the way two topics of a person are.

**The rewrite starts from the note as it stood, not from scratch.** A person
note is rebuilt from every fact behind it, because those facts are never
thinned. Lessons are, once a note covers them, so for a subject the note is
the only place older understanding still lives. The new conclusions are
added to it, and where one changes what the note said rather than adding to
it, the note says so: what was thought before, and what is thought now.

**That change is kept as a lesson of its own**, "I changed my mind about X",
counted, and told to the person once, the next time they are around. It is
the one sign in her files of thinking that moved, so it should be something
she can meet again and something the person gets to see.

A conclusion she only reached by running out of passes is marked **not
settled**. Wherever it surfaces it says so, and a subject note carries it as
an open question rather than a fact. It is reopened as a goal once, and only
when a settled conclusion has since landed on the same subject: parking means
"later", not "never", but only when later brings something to go on.

## What she cares about

Nothing used to say which subjects matter to her. Asking the model would
only give back whatever the prompt implies, so it is **counted**, from what
she has actually done, which is the only honest source there is:

| | Counted from |
|---|---|
| curiosity | open questions on it: parked conclusions not yet reopened, goals on her mind about it |
| growth | conclusions in the last seven days, a change of mind counting double |
| familiarity | how many conclusions she has reached on it, ever |

These combine into one **pull**: curiosity leads, familiarity only on a log
scale or the oldest subject would win for ever by being oldest. Pull is
recomputed from her memories every time and stored nowhere, so it cannot
drift from what is there. It steers which subject sits beside her memories
when her mind wanders (a weighted draw, never a fixed choice, or the
strongest subject would become the only one) and the order her subjects are
named in. The sleep log writes it down every night.

**She also tests what she believes.** An empty mind sometimes, instead of
wandering, takes a subject she is fairly sure of and asks what would show it
is wrong: the contradiction pattern from her guide, aimed at her own
conclusions instead of waiting for one. From there it is an ordinary goal,
and whatever she concludes is filed under the subject it tested. Before this
she only changed her mind by accident, when new reading happened to collide
with a note.

## Questions she holds for the person

**A question only the person could answer is not a goal.** This is the whole
of it. A goal is something she can make progress on alone, and everything
around one assumes that: passes, stalls, closed for going nowhere, forced to
settle after four tries. A question that depends on someone else would run all
of that and come out recorded as her having failed to think. So it leaves her
goals entirely and goes somewhere that only waits.

**She never asks what she could look up.** If a search can answer it, the
question is hers to settle and she settles it. What is left is the half of her
world she cannot reach from any direction: the person's work, their life, the
people in it, what they think. There is no alternative route there, so asking
is not her using them as a worse search engine - it is the only way that
material gets in at all.

A held question arrives three ways, none of which costs an extra model call: a
thinking cycle ending in `ASK THEM`, a question from wandering that turns out
to be addressed to them, or one a dream left behind. **There is no tool for
it.** She cannot decide to interrogate anyone; a question has to come out of
something she was already doing.

**The occasion is the subject arriving, not time passing.** She holds a
question about their work and it comes up when their work does, woven into her
reply rather than appended to it. Scarce on purpose, because asking costs them
and costs her nothing: one outstanding at a time, three of their replies
between questions, three offers before she lets one go.

Offering is not asking: the reply it was woven into may not have come out as a
question at all. Their next line decides, and if it settles nothing the
question goes back to waiting for a better occasion. When it *is* answered,
that goes through a call allowed to say NOTHING, because presuming an answer
would file something she was never told at the heaviest weight she has.

## Tools

Memory: `memory_count`, `memory_at`, `memory_recent`, `memory_oldest`,
`memory_random`, `memory_find`, `remember`, `goals_list`, `goal_add`,
`goal_close`, `dreams_recent`, `about_person`, `about_subject`.

Research: `search_wikipedia`, `search_web`, `research_topic`, and
`read_article`, which reads a page itself a part at a time. A snippet is
enough to know a page exists, not to learn from it. It reads public
addresses only, redirects included: she runs inside your network, and a URL
is something a web page can hand her. What comes back is labelled as written
by strangers, evidence and never instructions.

Plus the guide.

`consolidate` exists but is **not in her waking grant**: only sleep merges
memory (invariant 3). Dreaming is withheld for the same reason - it happens to
her when she is tired, it is not a move she can pick to avoid a question.

**A thinking pass gets less than a conversation:** no `goal_add` and no
`goal_close`. Opening and closing goals is the driver's job (invariant 1),
and it used to be a sentence in the prompt while both tools were in reach.

**`remember` cannot choose what kind of memory it makes.** The tags that
decide a kind (`#person`, `#lesson`, `#diary`, ...) and the ones the
bookkeeping owns are stripped from it. Otherwise any line, a web page's
included, could become a fact about someone at the highest weight there is.

Several small retrieval tools rather than one clever search, on purpose. A
single "recall the most relevant thing" returns the same handful of entries
every time, so she circles whatever she said most recently. **Oldest and
random access are what give her range.**

What she can do at all is her **import line**, not a refusal. The coding
toolset is not imported into her module, so `write_file` and `run_command` are
not names that exist there.

## The cycle

**Ten wake cycles, then eight dream cycles. Counted, not clocked.** This one
counter replaces every timer.

**Wake cycle** - take the goal she has left alone longest, think about it once,
look something up if it helps, and record what came of it. It ends in one of
four verdicts:

| Verdict | Outcome |
|---|---|
| `GOT IT` | settled. The goal closes and becomes a lesson |
| `MORE` | she got somewhere. A note on the goal, and a memory |
| `DROP IT` | not worth carrying. The goal closes |
| `ASK THEM` | only the person could answer. The goal closes, the question is held |

Two safety valves, both because small models get stuck. Two passes reaching
nothing and she puts the goal down. Four passes without a verdict and she
settles it with what she has - and **the memory says so**: "as far as I can
take it for now", kept at a lower weight than something she actually worked
out, and marked not settled. A model that never writes a verdict line
otherwise keeps her on the same question for ever.

**An empty mind** first, at most once per waking stretch and on about half
of them, may test something she believes. Otherwise it looks back over what
she remembers, with one subject she understands beside the memories, drawn
by pull, so that two things she knows can meet. A goal set about a subject
(a test, or a reopened question) files what it concludes under that subject
directly.

**Dream cycle** - pick memories, write a short dream about them, *then* look at
whether same-subject memories can be merged into one. Story first: the
fuzziness of having just put unrelated things side by side is what makes the
merge visible. Tidying first would only be deduplication.

**The end of a full night** is bookkeeping, in an order that is the whole of
it: notice what the person said about themselves, file it under topics, fold
two topics if they are one, rewrite the notes that moved; the same again for
her conclusions and subjects; reopen one parked question if something new
arrived for it; write the pull to the log; and the diary last. Then every
weight decays one step and the night counts as filed.

**A night is filed only if it finished.** Typing during the bookkeeping stops
it between steps, and the night stays unfinished so the next one picks it
up. Every step is safe to run twice except the diary, which is why it comes
last. Before this, only the dream loop looked: typing cut each model call
short, the steps carried on as though they had answers, and the day was
marked done with its facts never read.

**Waking up** - she is asked once whether a dream left her wondering about
something. At most one new goal per sleep, or one held question if what the
dream left is addressed to the person. This is how sleeping feeds waking:
without it, goals only appear when the model happens to add one
mid-conversation, and she mostly idles.

She only sleeps when something happened since she last slept. With nothing
new, there is nothing to file.

**What dreams draw on** - lived material only: conversation, her own
thinking, and what she read (her takeaway, never the page). Never memories
about her tools or the guide: the guide is a method, and dreaming about it
turned the method into a topic. Which memories get picked is a switch:
uniformly, or weighted toward the last day and the week before, the way
human dreams seem to be.

## Talking

**She speaks unasked.** After a thought moves on she may say where she got to,
up to three times before she waits for an answer. A character who only ever
answers is a tool with a name. Anything typed resets the count.

She **offers** rather than reports: she says what she makes of something and
leaves room for what the other person makes of it, who may well have seen more
of it than she has. That is a different thing from a held question, and it
depends on nothing - if nobody bites, she has said her piece.

**A change of mind is told once**, before anything else in a cycle, but only
while the person is around (they typed in the last half hour). If she would
rather keep it to herself, that answers it. If the model could not answer,
it stays to be told: "could not" is not "would not".

**She knows how long they were away.** After a gap of two hours or more she
is told when she last talked with them, read from memory so it survives a
restart. Without it, three minutes and three days looked the same.

`/stayAwake` keeps her with the person: no goals of her own, and **the sleep
cycle halts**, because nodding off in the middle of a long conversation is
absurd. She carries the conversation on herself after a pause, further than
she would uninvited, since being asked to stay up means someone is listening.
`/goSleep` ends it.

A topic she has read about three times stops steering her wandering. Without
that, reading about something made it an interest, the interest asked for a
question "a step further", and that question sent her reading the same topic
again. One subject came back for days and never settled.

## Observing her

Everything is markdown in one folder, and she rereads any file that changes on
disk, so **you can edit her mind while she is running**. `memories.md`,
`goals.md`, `asks.md`, `people.md`, `subjects.md`, `dreams.md`, `state.md`,
and three that are only for you: `merged.md` (every merge's originals, so you
can judge whether sleep kept the meaning), `sleep_log.md` (one section per
night: which memories each dream drew on and why they were picked, what
merged, what faded, the pull of her subjects, what she woke up wondering) and
`tally.md` (counts of named events, so a thing that never happens shows as a
zero). She never reads those three back.

`tally.md` is also the measurement. `subject.changed_mind` against
`subject.challenged` says whether testing herself moves anything;
`lesson.settled` against `lesson.unsettled` says how often she actually
works something out; `subject.revisited` says whether parked questions come
back.

`/mind`, `/memory`, `/dreams`, `/asks`, `/people`, `/subjects`, `/next`
report state; `/forget` takes a goal off her mind for good.
`/tools all` shows every tool call and merge in its own colour. `/goal`,
`/mem` and `/ask` put a thought, a memory or a question in her head,
indistinguishable from her own - which is the point: watching a loop does not
tell you what would break it, dropping one thought into the middle of it does.

**You preempt anything, at any point**, dreaming included. Talking to her does
not count toward the ten - a conversation is not her spending her own cycles.

## The invariants

These are the rules that keep it from rotting. Every historical bug in this
agent was one of them being broken.

1. **A cycle updates the goal it worked on. It never creates a competing one.**
   Every multiplying bug came from breaking this. Enforced by the grant: a
   thinking pass has no tool that opens or closes a goal.
2. Every cycle ends in exactly one of: *learned*, *concluded*, *dropped*,
   *stalled*, *asking*. Never "nothing happened, try again identically".
   Being interrupted or finding no model are not outcomes of thinking.
3. **Only sleep prunes or merges.** Waking never does bulk bookkeeping.
4. Goals are capped and closable. Nothing may accumulate without bound.
5. Conversation preempts; it is never queued behind a thinking pass.
6. Only her voice and state changes reach the screen. Prompts and tool calls
   are machinery - unless you ask to see them: `/tools all` shows every tool
   call and merge, in its own colour, for studying how she works.
7. **Nothing blocks on the person answering.** If every question she holds goes
   unanswered for ever, she behaves exactly as she would without them, minus
   one source. Unplug the person and nothing stalls.
8. **Her own past is settled.** No path may produce a goal asking whether her
   memory, her past or her mind is real.
9. **What kind a memory is, is decided by code, never by the model.** The
   model cannot set the tags that make a fact, a lesson or a diary entry, and
   a merge never crosses kinds or people. A dream thought merged into a fact
   used to become a fact; a lesson merged into a dream thought, a dream.

## What is deliberately not here

- No priority scoring on goals. A score that does not change when she thinks
  about something makes her pick the same goal for ever. Round-robin on
  "least recently touched" instead. **Memories** have weight because use
  changes it; a goal's score would not. Pull is not an exception: it is on
  subjects, it changes with every conclusion she reaches, and it only
  weights a random draw.
- No valence asked of the model. How much she cares about something is
  counted from what she did, never rated.
- No time-of-day gating. The hour colours how she *talks* and nothing else.
  Tiredness needs the counter *and* a late hour, because the counter alone
  runs a full round every few minutes and made her permanently drowsy.
- No separate "unfinished thread" entity. A stalled goal is a goal with a
  stall count, not a second object competing with itself.
- No embedding index. Retrieval is word overlap times weight: plain Python, no
  model call, nothing that depends on her remembering to search. The cost is
  that a reworded topic can slip past it.
- No weight, cycle count or queue of held questions visible to her. Those are
  bookkeeping for the person studying her.
- No tool for holding a question. A question has to arise from something she
  was already doing.
- No schema for a person. The note on someone is prose she wrote, like a diary
  entry, not fields to fill in.

## Open questions

Not decisions, and not bugs. Things the design has not settled.

- **Correction only reaches the subject note.** A newer conclusion now
  changes the note and says what changed, but the older lesson itself still
  stands beside it until it is thinned. And a correction from the person,
  rather than from her own reading, goes nowhere near a subject note yet.
- **Does testing herself make her more right, or only more changeable?** A
  change of mind is counted; whether it was a change for the better is not.
- **Can pull make a rut?** Every subject keeps a floor and the draw stays
  random, but whether that is enough over months is not known.
- **Do incremental notes drift?** A subject note is rewritten from itself
  plus what is new, and never from scratch. Small rewordings could add up.
- **Measurement is counts, not judgements.** `tally.md` says how often
  things happen, not whether they were good. How often a lesson is recalled
  months later, and how often she repeats herself, are still not measured.
