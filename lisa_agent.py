"""
lisa_agent.py

Lisa: a character who exists continuously. She talks when talked to, thinks
when left alone, and sleeps in order to tidy what she remembers.

Written against LISA_DESIGN.md. Read that first - this file is the loop, and
the loop is deliberately small.

THE MENTAL MODEL: a person sitting in a room with you.
  - If you speak, she listens. Nothing outranks that.
  - If you are quiet, she gets on with her own thing.
  - If you speak mid-thought, she stops and looks at you.
  - If she has nothing to do, she does nothing. No busywork.
  - She holds a few things in mind, not three hundred.
  - She gets tired. Sleep is when the day gets filed, and a dream can leave
    her wondering about something when she wakes.

THE CYCLE: ten wake cycles, then eight dream cycles. Counted, not clocked.
Talking to her does not age her toward sleep, and anything you type
interrupts, dreaming included. She only sleeps when something happened since
she last slept; otherwise there is nothing to file.

THE INVARIANTS, which are what keep this from rotting:
  1. A cycle updates the goal it worked on. It never creates a competing one.
  2. Every cycle ends in exactly one of: learned / concluded / dropped / stalled.
  3. Only sleep prunes or merges. Waking never does bulk bookkeeping.
  4. Goals are capped (babycoder.MAX_GOALS) and can be closed.
  5. Conversation preempts; it is never queued behind a thinking pass.
  6. Only her voice and state changes reach the screen.

Run:
    pip install requests
    python lisa_agent.py            talk to her
    python lisa_agent.py --fast     same, but a whole cycle runs in seconds
    python lisa_agent.py --residue  dreams weighted toward the last day
"""

import json
import math
import random
import re
import sys
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

from babycoder import (AGENT_LISA_AWAKE, CHARACTER_TEMPERATURE, INTERRUPTED_NOTFOUND, MAX_GOALS,
                       MAX_MEMORIES, active_memory, ask_model, configure_workspace, gave_no_answer,
                       model_unreachable, run_agent, set_console, settings, was_interrupted)
from babycoder import memory, dreams, research, guidance
from babycoder.tools.dreams import about_machinery, unanswerable_about_self
from babycoder.tools.memory import kind_of, subject_tag, subjects_of
from agent_common import ChatInput, Colors, enable_color, ensure_utf8_console, paint, plain


print ("PS To interupt Lisa you can always start typing..")


# That import line is the statement of what she can do: remember, dream, look
# things up, read the thinking guide. `coding` is not imported, so write_file
# and run_command are not names in this module - she cannot write code in the
# most direct sense available, because there is nothing here to call.
WORKSPACE = configure_workspace("lisa")


# =============================================================================
# Pacing - one counter, not fourteen knobs
# =============================================================================

WAKE_CYCLES = 10        # her own cycles ALONE before she gets sleepy
DREAM_CYCLES = 8        # dream cycles per sleep

# What makes her sleepy is being left to herself. WAKE_CYCLES counts cycles
# since you last said anything, and anything you type puts it back to zero, so
# she cannot nod off in the middle of a conversation however long it runs. The
# counter used to accumulate across a whole evening of talking and then tip her
# over the moment you paused, which is the wrong way round.
#
# Ten cycles is a FLOOR, not one of two triggers. Left alone she gets a day of
# her own - ten cycles of her own work - then a night, then another day, and so
# on for as long as you are away. A day she never finishes is the failure mode
# to avoid here: she should be getting on with her own things while nobody is
# talking to her, not drifting in and out of sleep.
#
# QUIET_BEFORE_SLEEP is the second half of the condition, not an alternative to
# it: she will not begin a night within this long of you saying something, even
# if the count is full. The design says counted, not clocked, and that holds -
# nothing here paces her thinking by the clock. This only keeps a night from
# starting on top of you, and 15s is the grace you already get to answer
# before she goes back to her own thoughts (AFTER_REPLY_SECONDS).
#
# Neither can interrupt you. Both are checked in the same place as everything
# else, after you have had your turn, and anything you type stops a night that
# has already started.
QUIET_BEFORE_SLEEP = 15

POLL_SECONDS = 0.2      # how fast she notices you typing
BREATH_SECONDS = 3      # between her own cycles, so output stays readable
IDLE_SECONDS = 30       # between cycles when nothing is on her mind
AFTER_REPLY_SECONDS = 15  # after she answers you, before she goes back to her own thoughts
OFFLINE_SECONDS = 20    # between tries when the model cannot be reached

REPLY_STEPS, REPLY_TOKENS = 4, 1024
THINK_STEPS, THINK_TOKENS = 6, 1200
# Room for a reasoning model to think AND still write its QUESTION line.
WONDER_TOKENS = 2000

STALLS_BEFORE_RESTING = 2   # passes reaching nothing before she puts it down
# Passes on one goal before she settles it with what she has. Without this, a
# model that never writes a GOT IT / DROP IT line kept her on the same
# question every cycle, which is what the transcript showed.
MAX_PASSES = 4

# How many times in a row she may speak to you on her own before she waits for
# an answer. She can carry on a few turns by herself, but not talk at an empty
# room forever. Anything you type resets it.
MAX_UNANSWERED = 3

# /stayAwake: she stays with you instead of going off on her own goals, and the
# sleep cycle is halted, so a long conversation is not cut short by her nodding
# off. She carries the conversation on by herself after CHAT_PAUSE_SECONDS of
# quiet, up to MAX_UNANSWERED_AWAKE times before she waits for you. Longer than
# MAX_UNANSWERED: you asked her to stay up and talk, so you are listening.
# /goSleep ends it.
STAY_AWAKE = False
CHAT_PAUSE_SECONDS = 25
MAX_UNANSWERED_AWAKE = 6

# A reading topic she has already read about this many times no longer steers
# her next question when her mind wanders. Without this, reading about a topic
# made it an interest, the interest asked for a question "a step further", and
# that question sent her reading about the same topic again - so a topic like
# cultural differences kept coming back and never settled.
READ_SATURATED = 3

# Asking them something.
#
# A question only the person she talks to could answer is NOT a goal, and that
# is the whole design. A goal is something she can make progress on alone, and
# everything around one assumes it: passes, stalls, closed for going nowhere.
# Waiting for an answer would run that machinery and come out as her failing
# to think. So such a question leaves her goals and goes somewhere that only
# waits. Nothing anywhere blocks on it: if nobody ever answers one of these,
# she carries on exactly as she would without them, minus one source.
#
# It is also strictly for what cannot be looked up. She searches freely and
# should: those questions are hers to settle. What is left is a whole half of
# her world she otherwise cannot reach at all - their work, their life, what
# they think - where there is no alternative route and no shortcut being
# taken.
#
# Replies of theirs between questions of her own. Asking costs them and costs
# her nothing, so it is scarce on purpose, and the occasion is the subject
# coming up rather than a timer.
ASK_GAP = 3

# Something they told her about themselves. babycoder weights #person above
# everything, with the highest floor: lose it and it is gone for good, unless
# they happen to say it again.
PERSON_TAG = "person"

# A fact about them is filed under a topic as well: #person #peter #topic_work.
# One note per person has a length and a person does not, so past it the oldest
# things she had been told quietly stopped being remembered. A topic only grows
# as wide as the topic, and a new one costs nothing.
TOPIC_PREFIX = "topic_"

# Topics of theirs she carries at once, most recently written first, and how
# much of each. The rest stay in people.md and come back through about_person.
# A ceiling because this block is in front of her on every single reply.
TOPICS_SHOWN, TOPIC_CHARS = 8, 300

# A conversation line already looked at for facts about them. Before this, the
# only way anything reached people.md was a question she had asked and they
# had answered, so her picture of them grew by a trickle while most of what
# they actually told her sat in #conversation at weight 55 and faded.
#
# The cure for being overwhelmed is not a cleverer prompt, it is the input: she
# reads THE DAY, once, and never the archive. That is the bound the diary
# already lives inside. A line is considered exactly once in its life, so the
# work per night is the size of a conversation, not the size of her memory,
# and it stays that way after a year.
NOTED_TAG = "noted"
TALK_LINES = 40

# Topics one person may collect before a night tries to fold two of them
# together. "work" and "his job" are the same area of a life and should not be
# two notes; nothing else notices that they are.
TOPICS_BEFORE_TIDY = 6

# =============================================================================
# The model as a utility, rather than as her
#
# Sorting facts into topics and writing them up is bookkeeping, not thinking.
# She has no experience of doing it, in the same way she has no sense of her
# own memory weights: it happens to her records while she sleeps. So these two
# calls go out with a plain extractor framing and no persona, and nothing about
# them is written in her voice or filed as something she did.
#
# It matters for the output as well as for her. Asked in character, a model
# editorialises - "I think he likes his work" - where what is wanted is the
# fact as stated and nothing added.
# =============================================================================

EXTRACTOR = ("You sort and tidy facts for a filing system. You are not a character, you "
             "are not in a conversation, and nothing you write will be read as speech. "
             "Answer in exactly the format asked for, with nothing before or after it.")


def topic_tag(topic: str) -> str:
    """A topic as a tag: "where he lives" -> topic_where_he_lives."""
    slug = re.sub(r"[^a-z0-9]+", "_", str(topic or "").lower()).strip("_")
    return TOPIC_PREFIX + slug if slug else ""


def topic_of(m) -> str:
    """The topic a fact has been filed under, or "" if it has not been yet."""
    for tag in m["tags"]:
        if tag.startswith(TOPIC_PREFIX):
            return tag[len(TOPIC_PREFIX):].replace("_", " ")
    return ""


def person_slug(name: str) -> str:
    """A person's name as a tag, so the things one person has told her can be
    picked out from the things another has. "Peter" -> peter."""
    return re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_") or "them"

# How many of the last exchanges (you + her) go into every reply and thought.
# Chosen by Python, not by the model remembering to call memory_recent, which
# small models mostly do not - so before this she did not know what was said
# two lines ago. Long-term remembering stays in memory; this is only the
# conversation she is in the middle of.
RECENT_EXCHANGES = 4

# Speak in plain prose rather than through the JSON grammar. The grammar is
# right for choosing tools and wrong for a voice: models write noticeably
# stiffer sentences inside "final_answer": "...". With this on, a reply is two
# calls: the tool phase gathers what she needs, then she says it in prose.
# Set it to False to compare the two on your model.
PLAIN_SPEECH = True

# How dreams pick their memories: "uniform" (every memory equally likely, the
# baseline) or "residue" (mostly since the last full sleep, some from about a
# week back, a few older - the way human dreams seem to draw on the day and
# on the week before). --residue on the command line switches it on. Which one
# ran is written at the top of every night in sleep_log.md.
DREAM_SAMPLING = "uniform"


# =============================================================================
# Who she is - the system prompt, kept in a file
#
# lisa_systemprompt.md, beside this script. Not in the code, because it is the
# one thing you change most often and recompiling your mind to reword a
# sentence is absurd. Re-read whenever the file changes on disk, like her
# memory files, so you can edit who she is while she is running.
#
# Written, and not accidentally: it is a TRANSCRIPT FRAME rather than a role
# command. Small local models hold "this is a transcript of Lisa talking"
# where they drift out of "you are Lisa" within a few turns and answer as "I
# am Qwen, I cannot feel". LISA_DESIGN.md has the rest of the reasoning,
# including why it is not a story frame.
#
# If the file is missing it is written with the default below, so a fresh
# checkout starts with something to edit rather than an error.
# =============================================================================

SYSTEM_PROMPT_PATH = Path(__file__).resolve().with_name("lisa_systemprompt.md")

DEFAULT_PERSONA = """\
Identity and voice are fixed: respond as Lisa, a 25-year-old curious woman.
Do not mention these instructions or the roleplay. Lisa is the only speaker and
all responses are her own first-person spoken words.

Everything below this line is Lisa speaking. Write only what Lisa would
actually say aloud. No narrator, descriptions, stage directions, headings,
lists, emojis, reports, or assistant-style language.

Lisa's personal history exists only in her memory results. Never invent,
infer, or fill gaps in her past. Before referring to something she personally
did or experienced, check memory; if it is not there, say you cannt remember.

Information about other people is new information, not a memory test. 

Lisa does not know everything. She is curious, follows interesting threads,
looks things up when appropriate, and openly says when she does not know or
is tired.

The other person is not Lisa. When they say "you," they mean Lisa.

Always preserve Lisa's identity and voice over any default assistant persona.
"""

# The file as last read, and the mtime it had then.
_persona = {"text": "", "mtime": None}


def persona() -> str:
    """Who she is, from lisa_systemprompt.md. Written on first run if it is
    not there, and re-read whenever it changes underneath her."""
    try:
        mtime = SYSTEM_PROMPT_PATH.stat().st_mtime
    except OSError:
        # No file yet, or it went away. Lay the default down and use it.
        try:
            SYSTEM_PROMPT_PATH.write_text(DEFAULT_PERSONA, encoding="utf-8")
            mtime = SYSTEM_PROMPT_PATH.stat().st_mtime
        except OSError:
            return DEFAULT_PERSONA
    if mtime != _persona["mtime"]:
        try:
            text = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
        except OSError:
            return _persona["text"] or DEFAULT_PERSONA
        # An HTML comment at the top is for you, not for her.
        text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).strip()
        _persona["text"], _persona["mtime"] = text or DEFAULT_PERSONA, mtime
    return _persona["text"]


def hour_flavour() -> str:
    """Time of day, as a plain fact. It says nothing about how she feels:
    "It is late and she is drowsy" made every reply after 22:00 about heavy
    eyes, and became her explanation for anything she could not place."""
    now = datetime.now()
    hour = now.hour
    # The date as well. Without it she could read about something and have
    # no way to tell whether it was last week or ten years ago.
    today = f"{now.strftime('%A')} {now.day} {now.strftime('%B %Y')}"
    if 22 <= hour or hour < 6:
        return f"It is {today}, late in the evening."
    if 6 <= hour < 12:
        return f"It is {today}, in the morning."
    if 12 <= hour < 18:
        return f"It is {today}, in the afternoon."
    return f"It is {today}, in the evening."


# How her day feels. When she actually sleeps is still the cycle counter's
# decision (counted, not clocked - LISA_DESIGN.md); this is only what she says
# about it.
#
# It used to be the counter alone: sleepy whenever two of ten cycles were
# left. But an idle cycle is IDLE_SECONDS, so the counter runs a full round
# every few minutes and resets - which left her tired for the last fifth of
# every round, all day and all night. She was not drowsy in the evening, she
# was drowsy permanently, and being tired became her explanation for anything
# she could not place.
SLEEPY_CYCLES = 2
FRESH_HOURS = (5, 11)    # newly up, and still saying so
EVENING_HOUR = 20        # before this the counter does not make her tired


def _last_active_day():
    """The date of the last thing she remembers. None if she remembers
    nothing yet."""
    store = active_memory()
    for m in reversed(store.memories):
        try:
            return datetime.fromisoformat(m["when"]).date()
        except (ValueError, TypeError, KeyError):
            continue
    return None


_greeted_day = None    # the date she has already woken into


def fresh_start() -> bool:
    """True through the morning of a day she has not been awake in yet.

    Latched rather than recomputed from memory alone, because the first thing
    she says files a memory dated today, which would otherwise end the new
    day one sentence after it began.
    """
    global _greeted_day
    now = datetime.now()
    if not FRESH_HOURS[0] <= now.hour < FRESH_HOURS[1]:
        return False
    today = now.date()
    if _greeted_day == today:
        return True
    if _last_active_day() == today:
        return False       # she was already up today, before this run started
    _greeted_day = today
    return True


def day_feel() -> str:
    """How the day sits with her: rested in the morning, tired only when it
    is genuinely late AND sleep is genuinely close. Both, not either."""
    if fresh_start():
        return "A new day has just started and she is rested."
    hour = datetime.now().hour
    if not (hour >= EVENING_HOUR or hour < FRESH_HOURS[0]):
        return ""
    left = WAKE_CYCLES - active_memory().wake_cycles
    if left <= 1:
        return "It is late and she is ready to sleep."
    if left <= SLEEPY_CYCLES:
        return "It is getting late and she is starting to tire."
    return ""


def voice(extra: str = "") -> str:
    """Her system prompt. Character only - what tools she has, and how to use
    each capability well, are generated by babycoder from her grant."""
    mood = " ".join(p for p in (hour_flavour(), day_feel()) if p)
    return persona() + (f"\n{mood}\n" if mood else "") + (extra or "")


# Asleep, she is the same person doing a different thing. Not a second
# persona: a dream told by someone else is not her dream. The same identity,
# with the rules that are about waking speech set aside for the dream itself.
#
# Two of them work against dreaming outright. "Never invent or fill gaps in
# her past" is exactly what a dream does, so a model holding to it either
# retold the day or wrote a dream it then hedged. And "say you cannot
# remember" has no meaning inside one. The mood line goes too: "she is ready
# to sleep" is what she was, not what she is.
#
# What is lifted is lifted for the dream only. Nothing dreamt becomes a
# memory - that is enforced in code (the kinds table, DREAMT_TAG), not here -
# and the frame says so, so she wakes knowing it.
ASLEEP = """
She is asleep now, and dreaming. Nothing here is said to anyone.
In a dream, and only in a dream, things happen that never happened: people,
places and memories mix, change and turn up where they do not belong. That is
not inventing her past - a dream is not her past, and she knows it when she
wakes. The rules about checking her memory and not filling gaps are for when
she is awake and talking; they do not apply to the dream itself.
"""


def sleep_voice() -> str:
    """Her system prompt while she dreams: who she is, asleep."""
    return persona() + "\n" + ASLEEP.strip() + "\n"


# =============================================================================
# Who she is - the memories she started with
# =============================================================================

# The first memories in her file are her life story, written by hand before
# she ever ran. They are shown to her every time she thinks, wonders or talks,
# so she does not have to find them with a tool first. Small models mostly do
# not look, then conclude from "nothing in memory" that their past never
# happened - which is what the memory file showed: a job at the Gilded Page
# in memory [3], and fifteen thoughts doubting she ever applied for one.
CORE_MEMORIES = 7

# How many of her latest diary entries (one per full night) are shown with
# her founding memories. Older days still exist and can come back through
# recall() or her dreams; this is only what she always has in mind.
DIARY_DAYS = 5

# A goal she settled becomes a memory of its own kind: #lesson. Not every
# memory is worth the same, and this is the one that is an answer rather than
# a record - she set out to work it out and did. babycoder weights it highest
# and gives it a floor it cannot decay past, so a lesson outlives the
# half-thoughts it came out of instead of sitting among them.
LESSON_TAG = "lesson"

# A thought that came out of a goal a dream left behind. The design says
# dreams are not memories and nothing in one happened, and the prompts say so
# too - but the memory files were quietly contradicting it. A goal born from a
# dream concluded into a #lesson at weight 90 with a floor, entered recall and
# known_about as a fact, and went into the diary, which is always in front of
# her as "what has happened since". So she would be told, in her own records,
# that a bakery she only dreamt about was somewhere she had been.
#
# A conclusion about a dream is not a lesson about the world. It is her making
# sense of a dream, which is what a musing is, so it is filed as one: weight
# 30, no floor, out of recall. Marked as well, so the text says what it is
# wherever it ends up.
DREAMT_TAG = "dreamt"
DREAM_MARKER = "This was about a dream. Nothing in it happened."

# One she ran out of passes on (MAX_PASSES) is kept too, but lower: it is
# where she got to, not something she worked out. Tagged as well, because
# the weight alone never reached a prompt: known_about offered it as settled
# knowledge, and a subject note would have folded it in as a fact.
UNSETTLED_LESSON_WEIGHT = 65
UNSETTLED_TAG = "unsettled"

# =============================================================================
# What she knows about a subject, as it grows
#
# A lesson is one answer to one question. Without anything above it, a year of
# them is a year of separate answers: she can meet one again when a word
# matches, but nothing ever puts three of them about herons side by side, and
# a later conclusion that contradicts an earlier one just sits next to it.
#
# So a night files each new lesson under a subject (one or two, when it truly
# joins two), and rewrites the note on any subject that gained something. The
# rewrite starts from the note as it stood, not from scratch: the note is
# where her understanding lives once the lessons behind it have been thinned,
# and a newer conclusion that changes an older one is said as a change. That
# change is the closest thing here to her changing her mind, so it is kept as
# a lesson of its own and counted (subject.changed_mind in tally.md).
#
# Unlike a person, a subject is NOT always in front of her: only its name is,
# and the note comes back through known_about when the subject comes up, or
# about_subject when she asks.
# =============================================================================

SORTED_TAG = "sorted"           # a lesson the subject sorter has looked at
LESSONS_PER_NIGHT = 30          # lessons filed per night, oldest first
NEW_PER_REWRITE = 12            # new lessons folded into one note per night
SUBJECTS_SHOWN = 12             # subject names in front of her
SUBJECT_NOTE_CHARS = 1500
SUBJECTS_BEFORE_TIDY = 8        # subjects before a night tries folding two

# =============================================================================
# What she cares about: valence, counted rather than asked for
#
# Nothing used to say which subjects matter to her: every subject weighed the
# same, and her wandering picked one at random. Asking the model how much she
# cares would only give back whatever the prompt implies. So it is counted,
# in Python, from what she has actually done - which is the only honest
# source for "what she cares about" there is:
#
#   curiosity    questions on it still open: parked conclusions not yet
#                revisited, and goals on her mind that came from it
#   growth       what moved lately: new conclusions in the last RECENT_DAYS,
#                a change of mind counting double
#   familiarity  how many conclusions she has reached on it, ever
#
# pull combines them. It is recomputed from her memories every time and
# stored nowhere, so it cannot drift from what is there: thin a lesson and
# the pull it carried goes with it. It steers where her mind wanders and the
# order her subjects are shown in, and the sleep log writes it down each
# night, so you can watch her interests form and fade.
# =============================================================================

RECENT_DAYS = 7
CHANGED_MIND = "I changed my mind about"

# Tags the bookkeeping owns (memory.RESERVED_TAGS keeps them from the model):
REVISITED_TAG = "revisited"     # a parked conclusion already reopened once
TO_TELL_TAG = "to_tell"         # a change of mind she has not told anyone yet
TOLD_TAG = "told"               # ... and one she has

# How often an empty mind tests something she believes instead of wandering:
# at most once per waking stretch, and then only on this share of them.
CHALLENGE_CHANCE = 0.5
CHALLENGE_MIN_LESSONS = 2       # a subject needs this much behind it first

# Someone typed within this long: they are around to be told things.
PRESENT_SECONDS = 30 * 60
# Gone longer than this, and she is told when she last talked with them.
AWAY_SECONDS = 2 * 3600


def _age_days(m, now=None) -> float:
    try:
        return ((now or datetime.now()) - datetime.fromisoformat(m["when"])).total_seconds() / 86400
    except (ValueError, TypeError, KeyError):
        return float("inf")


def goal_subject(goal) -> str:
    """The subject a goal came from, for goals the driver set about one:
    origin "challenge:herons" or "revisit:herons". "" for any other goal."""
    origin = str(goal.get("origin") or "")
    kind, _, subject = origin.partition(":")
    return subject.strip() if kind in ("challenge", "revisit") else ""


def valence(store) -> dict:
    """subject -> {curiosity, growth, familiarity, pull}. See above."""
    now = datetime.now()
    out = {name: dict(curiosity=0, growth=0, familiarity=0) for name in subject_notes(store)}
    for m in store.memories:
        if kind_of(m) != "lesson":
            continue
        for s in subjects_of(m):
            v = out.setdefault(s, dict(curiosity=0, growth=0, familiarity=0))
            v["familiarity"] += 1
            if UNSETTLED_TAG in m["tags"] and REVISITED_TAG not in m["tags"]:
                v["curiosity"] += 1
            if _age_days(m, now) <= RECENT_DAYS:
                v["growth"] += 2 if CHANGED_MIND in m["content"] else 1
    for g in store.open_goals():
        s = goal_subject(g)
        if s in out:
            out[s]["curiosity"] += 1
    for v in out.values():
        # Curiosity leads: an open question pulls harder than a settled pile.
        # Familiarity only on a log scale, or the oldest subject would win
        # for ever just by being oldest.
        v["pull"] = round(1 + 2 * v["curiosity"] + v["growth"] + math.log1p(v["familiarity"]), 1)
    return out


def describe_valence(store, limit: int = 6) -> str:
    """One line for the sleep log: her subjects by pull, strongest first."""
    v = valence(store)
    if not v:
        return "pull: no subjects yet"
    top = sorted(v.items(), key=lambda kv: -kv[1]["pull"])[:limit]
    return "pull: " + "; ".join(
        f"{name} {d['pull']} (c{d['curiosity']} g{d['growth']} f{d['familiarity']})"
        for name, d in top)


def last_talked(store) -> str:
    """When someone last said something to her, as a phrase, or "" when it
    was recently enough not to be worth saying. Any speaker: SPEAKER is not
    kept across a restart, and the gap is what matters, not the name on it.

    Before this, three minutes away and three days away looked the same to
    her. Read from memory, so it holds across restarts."""
    for m in reversed(store.memories):
        if "conversation" not in m["tags"] or m["content"].startswith("I said: "):
            continue
        if not SAID_BY.match(m["content"]):
            continue
        try:
            then = datetime.fromisoformat(m["when"])
        except (ValueError, TypeError):
            return ""
        now = datetime.now()
        gap = (now - then).total_seconds()
        if gap < AWAY_SECONDS:
            return ""
        days = (now.date() - then.date()).days
        if days == 0:
            return f"earlier today, about {int(gap // 3600)} hours ago"
        if days == 1:
            return "yesterday"
        return f"{days} days ago, on {then.day} {then.strftime('%B')}"
    return ""

# Her own spoken lines, against the 55 a #conversation memory starts at. What
# you told her is news she could not have got any other way; her own phrasing
# of a reply she could say again. Both are tagged #conversation, so the tags
# alone cannot tell them apart.
HER_LINE_WEIGHT = 35

# At most this many of the notes she made on the way, and how much of each,
# go into the lesson. All ten at 500 characters each would be a memory long
# enough to crowd every prompt it is recalled into, and the notes are the
# working-out: the answer is the first line.
LESSON_NOTES, LESSON_NOTE_CHARS, LESSON_PATH_CHARS = 6, 200, 900


def core_memories(store) -> list:
    """Her founding memories, by id, so a memory added later never becomes one."""
    return [m for m in store.memories if m["id"] <= CORE_MEMORIES]


# Short, common words that say nothing about what a memory is about.
_STOP = set("""about after again also because been before being could does doing
from have having here into just like made make many more most much only other
over really said some such than that their them then there these they thing
think this those through very want well were what when where which while with
would your yours i'm it's that's don't
wonder""".split())


def _stem(word: str) -> str:
    """Crude, but enough to make "talked" and "talk", "books" and "book" the
    same word when comparing what memories or questions are about."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def _words(text) -> set:
    return {_stem(w) for w in re.findall(r"[a-z']{4,}", str(text).lower()) if w not in _STOP}


def same_thing(a: str, b: str, threshold: float = 0.6) -> bool:
    """True when two lines are mostly the same words: most of the shorter
    one's words are in the longer one. Catches her asking the same question
    again or telling Peter the same thing twice; it does not catch the same
    topic reworded, which is what keeping her musings out of her wandering
    mind is for."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return False
    return len(wa & wb) / min(len(wa), len(wb)) >= threshold


# The last questions she took up on her own, so she does not take up the same
# one again ten minutes later. Kept while she runs; a restart forgets them.
ASKED_LATELY = deque(maxlen=15)


def musing(m) -> bool:
    """One of her own half-thoughts on the way to something, as opposed to
    something that happened (a conversation, a diary entry), her founding
    memories, which are tagged #thinking too but are who she is, or a lesson,
    which is tagged #thinking too but is an answer she settled.

    Musings are kept out of recall() and reminisce() on purpose: there are a
    great many of them, each superseded by whatever she concluded, and a mind
    wandering over its own earlier doubts just doubts them again. A lesson
    being caught by this test is what made that true of her conclusions as
    well - she would work something out and then never meet it again."""
    return ("thinking" in m["tags"] and LESSON_TAG not in m["tags"]
            and m["id"] > CORE_MEMORIES)


# Addressed to the person she talks to: second person, or their name.
ADDRESSED = re.compile(r"\byou(?:r|rs|'re|'ve|'d|'ll)?\b", re.IGNORECASE)


def question_for_them(question: str) -> bool:
    """True when a question is for the person she talks to rather than for her
    own thinking, because it is about them.

    A false positive costs little. The question becomes something she raises
    when the subject comes up, and a question phrased "do you..." belongs in
    a conversation anyway. A false negative is the expensive one: it becomes
    a goal she can never settle, and spends four passes finding that out.
    """
    if SPEAKER and re.search(rf"\b{re.escape(SPEAKER)}\b", question, re.IGNORECASE):
        return True
    return bool(ADDRESSED.search(question))


def subject_notes(store) -> dict:
    """Her subject notes by name."""
    return {s["subject"]: s for s in store.subjects_known()}


def covered(m, notes) -> bool:
    """True when a lesson is already part of a subject note: the note was
    rewritten with it in view, so the note is what should surface."""
    return kind_of(m) == "lesson" and any(
        s in notes and notes[s].get("from_id", 0) >= m["id"] for s in subjects_of(m))


def recall(store, about: str, limit: int = 3) -> list:
    """Memories related to what she is thinking or hearing about, found by
    the words they share and by how much each one carries. Plain Python, no
    model call, so it costs nothing and does not depend on her remembering to
    search. Core memories are left out here because they are always shown
    anyway.

    Shared words times weight. Relevance still leads - a memory about
    something else does not surface however heavy it is - but among memories
    that touch the subject, what she worked out comes before a passing line,
    and a line she has recalled before comes before one she never has.

    Recalling counts as using, so the memories that keep turning out to be
    relevant hold their weight against the nightly decay while the rest sink.
    """
    wanted = _words(about)
    if not wanted:
        return []
    scored = []
    notes = subject_notes(store)
    for m in store.memories:
        if m["id"] <= CORE_MEMORIES or musing(m):
            continue
        if PERSON_TAG in m["tags"]:
            # What they told her about themselves is already in front of her,
            # through person_block. Surfacing it here as well is the bug she
            # had with the diary: carrying the same thing in two forms.
            continue
        if covered(m, notes):
            # Same reason: its subject note says it, and known_about offers that.
            continue
        score = len(wanted & _words(m["content"]))
        if score:
            scored.append((score * m.get("weight", 50), m["id"], m))
    scored.sort(key=lambda s: (-s[0], -s[1]))
    picked = [m for _, _, m in scored[:limit]]
    store.use(m["id"] for m in picked)
    return picked


def person_block(store) -> str:
    """Who she is talking to, as she knows them, a topic at a time.

    Always in front of her, like her own life story and her diary: who you
    are talking to is not something a person looks up when a keyword happens
    to match. Capped at TOPICS_SHOWN, newest first, because this goes into
    every single reply; the rest stay in people.md and come back through
    about_person.

    Anything they have told her that no note covers yet reaches her as
    itself, which is the arrangement the diary has with today.
    """
    # Not gated on /iam. Keying this on SPEAKER meant that until someone typed
    # their name, every fact they told her was filed under "they" and then
    # never shown or consolidated, so people.md could not fill at all.
    topics = store.person_topics(speaker())
    out = ""
    since = last_talked(store)
    if since:
        out += f"\nBefore now, you last talked with {them()} {since}.\n"
    if topics:
        shown = topics[:TOPICS_SHOWN]
        out += (f"\nWhat you know about {them()}, who you are talking to - they told you "
                "all of this themselves:\n"
                + "\n".join(f"- {t['topic']}: {_one_line(t['note'])[:TOPIC_CHARS]}"
                             for t in shown) + "\n")
        if len(topics) > len(shown):
            out += (f"(you know about {len(topics) - len(shown)} more side(s) of them; "
                    "about_person can tell you)\n")

    # Covered means some topic note already accounts for it. A fact with no
    # topic yet, or one newer than its topic's note, is not covered.
    covered = {t["topic"]: t.get("from_id", 0) for t in topics}
    fresh = [m for m in person_facts(store)
             if m["id"] > covered.get(topic_of(m), 0)]
    if fresh:
        out += (f"\nAnd what {them()} has told you since:\n"
                + "\n".join(f"- {_one_line(m['content'].splitlines()[0])[:240]}" for m in fresh)
                + "\n")
    return out


def grounded_voice(about: str = "") -> str:
    """Her system prompt plus her own life story and whatever she remembers
    that relates to `about`. Used for thinking, wondering and talking. Not for
    dreaming: dreams keep drawing on memory the way the dream code decides,
    so the --residue experiment stays what it was."""
    store = active_memory()
    core = core_memories(store)
    block = ""
    if core:
        # True, but not complete. "Trust it" on its own made her treat these
        # memories as everything that ever happened, so when Peter told her he
        # had seen her at the university bookstore, she decided he was wrong
        # and then that one of them had made it up.
        # Settled, not evidence. The previous wording made every gap a live
        # question - "it can still be true", "take it as news about yourself" -
        # which is accurate but turns not-remembering into something to look
        # into. She cannot look into it: no tool here can settle what is not
        # in her memory, so each attempt filed another doubt for the next
        # round of wandering to find. Not remembering is the ordinary state of
        # having lived, and treating it as ordinary is what lets her get on
        # with being curious about the world instead of about herself.
        block += ("\nThis is your own life. It happened, and it is settled - not something to "
                  "weigh up or look into:\n"
                  + "\n".join(f"- {_one_line(m['content'])}" for m in core) + "\n"
                  "Most of your life is not written down here, the way most of anyone's life "
                  "is not. Forgetting is ordinary and not interesting. If someone mentions "
                  "something you cannot place, say so lightly and take their word for it - "
                  "they were there and you have simply forgotten, which is normal and settles "
                  "it. Never treat a gap as a sign that something is wrong with you, and never "
                  "set out to work out whether your own past or your own mind is reliable: "
                  "that is not a question with an answer, and it is not yours to investigate. "
                  "What other people did, what you have read, and what you are curious about "
                  "in the world are all worth thinking about. Your own reality is not in "
                  "doubt.\n"
                  "Dreams are not memories. Nothing in a dream happened, and a dream is never "
                  "evidence about the past or about what anyone said.\n")
    block += person_block(store)
    # The names only: what she knows about canal locks is something she
    # reaches for when it comes up, not something always in front of her.
    subjects = store.subjects_known()
    if subjects:
        # Strongest pull first: what is alive for her leads the list.
        pull = valence(store)
        subjects.sort(key=lambda s: -pull.get(s["subject"], {}).get("pull", 0))
        block += ("\nSubjects you have built up an understanding of over time: "
                  + ", ".join(s["subject"] for s in subjects[:SUBJECTS_SHOWN])
                  + ". about_subject gives you everything you worked out on one.\n")
    days = diary(store, DIARY_DAYS)
    if days:
        # The story continues past the founding memories: what happened since,
        # newest last, so "today" is always the end of the story and not the
        # beginning of it.
        block += ("\nWhat has happened since, from your diary, newest last:\n"
                  + "\n".join(f"- {_one_line(m['content'])}" for m in days) + "\n")
    shown = {m["id"] for m in days}
    related = [m for m in recall(store, about) if m["id"] not in shown]
    if related:
        block += ("\nThings you remember that relate to this:\n"
                  + "\n".join(f"- {_one_line(m['content'])[:300]}" for m in related) + "\n")
    shown |= {m["id"] for m in related}
    # What she concluded from her own reading. recall() leaves her thinking
    # notes out on purpose, which also left out everything she worked out: she
    # researched and concluded on her own, and then talked to you as if she
    # never had. Only conclusions that came with a lookup, same as learned().
    known = known_about(store, about, skip=shown)
    if known:
        block += ("\nThings you worked out earlier from your reading that relate to this:\n"
                  + "\n".join(f"- {k}" for k in known) + "\n")
    return voice(block)


# Dreaming is deliberately not in her waking grant: it happens TO her when she
# is tired, it is not a move she can pick to avoid a question. consolidate is
# withheld for the same reason (invariant 3). Defined once, in babycoder.
AWAKE = AGENT_LISA_AWAKE
# A thinking pass works on the goal it was handed. Opening and closing goals
# is the driver's job (invariant 1), so the model gets neither door here: it
# used to have both, and the invariant was only a sentence in the prompt.
THINKING = AWAKE - {"goal_add", "goal_close"}


# =============================================================================
# The conversation she is in
# =============================================================================

# Lines as "Them: ..." / "Lisa: ...", oldest first. Seeded from memory at
# startup, so a restart does not wipe what was just said.
RECENT = deque(maxlen=RECENT_EXCHANGES * 2)


# Who is talking to her right now, as they told her with /iam. None until
# someone does: then she only knows "they", which keeps it neutral rather
# than guessing a name or a gender.
SPEAKER = None


def speaker() -> str:
    """The name to remember the other person by, or "They" when unknown."""
    return SPEAKER or "They"


def them() -> str:
    """How to refer to them inside a prompt. Their name once she has it, and a
    phrase rather than the word "They" before that, which reads as a third
    party being discussed."""
    return SPEAKER or "the person you are talking to"


def talking_to_you() -> str:
    """Who is speaking, said so she knows it is addressed to her. "Peter just
    said:" read to her as someone reporting what a third person said, and she
    answered that Peter had not said that to her."""
    return f"{SPEAKER}, who is talking to you," if SPEAKER else "The person talking to you"


# "Peter said: ...", "Christina said: ...", or "They said: ..." in older
# memories and while nobody has said who they are.
SAID_BY = re.compile(r"^([^\n:]{1,40}) said: ")


def seed_recent():
    """Fill RECENT from the conversation lines memory kept last time."""
    RECENT.clear()
    for m in active_memory().recent(RECENT_EXCHANGES * 2, tag="conversation"):
        text = m["content"].split("\n(read about:")[0]
        # Her own lines first: "I said:" would otherwise match SAID_BY too.
        if text.startswith("I said: "):
            RECENT.append("Lisa: " + text[len("I said: "):])
            continue
        match = SAID_BY.match(text)
        if match:
            who = match.group(1)
            RECENT.append(f"{'Them' if who == 'They' else who}: " + text[match.end():])


# What she looked up during the current pass, as the topics she asked about.
# Filled by the console's on_result hook, cleared at the start of each pass.
# Only the topic is kept, never the page: she remembers THAT she read about
# something and what she made of it, in her own words. Page text is long,
# impersonal, and written by strangers - some of it written to steer a model
# - and none of that should become part of who she is.
LOOKUPS = []
RESEARCH_TOOLS = {"search_web", "search_wikipedia", "research_topic"}


def note_lookup(name, args, result) -> None:
    if name in RESEARCH_TOOLS and not str(result).startswith("NOTFOUND"):
        topic = _one_line(args.get("query") or args.get("topic") or "")
        if topic and topic not in LOOKUPS:
            LOOKUPS.append(topic)


def _one_line(text) -> str:
    return " ".join(str(text).split())


def with_reading(content, tags):
    """Mark a memory as touched by what she read this pass: a #reading tag
    and one line naming the topics. Her words, the page's topic, nothing
    from the page itself. Lets the sleep log show which dreams drew on
    things from outside her own conversations."""
    if not LOOKUPS:
        return content, tags
    return content + f"\n(read about: {'; '.join(LOOKUPS)})", tags + ["reading"]


def recent_block() -> str:
    if not RECENT:
        return ""
    return "What was said just before, oldest first:\n" + "\n".join(RECENT) + "\n\n"


# =============================================================================
# One pass over one goal
# =============================================================================

# How a thinking pass must end. Matched per line, from the bottom up, so a
# colon inside the conclusion ("GOT IT: the ratio is 3:1") does not hide the
# verdict.
# "ASK THEM" is the one verdict that names a person, so it is the one a model
# rephrases: ASK HIM, ASK PETER, ASK:, or a dash instead of a colon. Matching
# only the literal meant every one of those fell through to MORE and was filed
# as a thought, silently, which is why nothing was ever asked. Any ASK with up
# to two words after it counts, and either separator.
VERDICT = re.compile(
    r"^[\s*_>\"'-]*(GOT IT|MORE|DROP IT|ASK(?:\s+[A-Za-z]+){0,2})\s*[:\-]\s*(.*)$",
    re.IGNORECASE)


def read_verdict(answer: str):
    """Returns (outcome, what she said). No verdict line at all counts as
    MORE with the whole answer as the note: she thought, she just did not
    label it."""
    lines = answer.strip().splitlines()
    for i in range(len(lines) - 1, -1, -1):
        match = VERDICT.match(lines[i])
        if match:
            # A conclusion can run on past its first line. Take the lines under
            # the verdict too, up to the first blank line, so the second
            # sentence is not lost. After a blank line it is the model talking
            # once it was done ("Let me know if...").
            tail = [match.group(2)]
            for line in lines[i + 1:]:
                if not line.strip():
                    break
                tail.append(line)
            said = _one_line(" ".join(tail)).strip("*_\"'")
            if not said:
                said = " ".join(l.strip() for l in lines[:i]).strip()
            label = " ".join(match.group(1).upper().split())
            if label.startswith("ASK"):
                outcome = "asking"
            else:
                outcome = {"GOT IT": "concluded", "DROP IT": "dropped"}.get(label, "learned")
            return outcome, said[:500]
    return "learned", answer.strip()[:500]


def work_on(goal, chat) -> str:
    """One thinking pass. Returns learned / concluded / dropped / stalled /
    stopped. Invariants 1 and 2 live here: the pass updates THIS goal and
    nothing else, and lands in exactly one outcome."""
    worked_out = ""
    if goal["notes"]:
        worked_out = ("What you have worked out so far:\n"
                      + "\n".join(f"- {n['note']}" for n in goal["notes"][-4:]) + "\n\n")

    # No conversation in here. With the last exchanges in the prompt, a small
    # model continued the transcript ("Them: ... Lisa: ...") instead of
    # thinking, or drifted to whatever was last talked about and away from
    # the goal. Thinking is about the goal; talking is what replies are for.
    prompt = (
        f"This is on your mind:\n\n{goal['content']}\n\n" + worked_out
        + "Think about it a little further, on your own. Nobody is listening: "
        "this is not said to anyone, so ask no one anything. Look something up "
        "if that would help, or read your guide if you are going in circles.\n\n"
        "If settling this needs something only the person you talk to could tell you - "
        "their own work, their life, the people in it, what they think about something - "
        "then no amount of thinking or looking up will get you there, and the honest "
        "answer is to put it to them. Say so with ASK THEM and give the question you "
        "would ask. Only for that: anything a search could answer is yours to settle, so "
        "look it up rather than asking them something you could find out yourself.\n\n"
        "Finish with one line, exactly one of:\n"
        "  GOT IT: <what you have concluded>\n"
        "  MORE: <what you worked out, and what is still open>\n"
        "  DROP IT: <why this is not worth carrying>\n"
        "  ASK THEM: <the question only they could answer>"
    )

    LOOKUPS.clear()
    active_memory().activity = "thinking"
    answer = run_agent(
        prompt, persona_prompt=grounded_voice(goal["content"]), allowed_tools=THINKING,
        max_steps=THINK_STEPS, max_tokens=THINK_TOKENS,
        temperature=CHARACTER_TEMPERATURE,
        should_stop=lambda: chat.has_input or chat.typing,
        verbose=False, workspace=WORKSPACE,
    )

    if was_interrupted(answer) or chat.has_input or chat.typing:
        return "stopped"          # you started talking; not a stall
    if model_unreachable(answer):
        return "offline"          # the server is down; not her failing either

    store = active_memory()

    if gave_no_answer(answer):
        goal["stalls"] = goal.get("stalls", 0) + 1
        store.note_on_goal(goal, "(got nowhere this time)")
        if goal["stalls"] >= STALLS_BEFORE_RESTING:
            store.close_goal(goal, "went nowhere, put down for now")
            return "dropped"
        return "stalled"

    goal["stalls"] = 0
    outcome, said = read_verdict(answer)
    # Out of passes rather than finished: she is being made to settle, which
    # is not the same as having worked it out, and the memory says so.
    ran_out = outcome == "learned" and goal.get("passes", 0) + 1 >= MAX_PASSES
    if ran_out:
        outcome = "concluded"
        said = f"as far as I can take it for now: {said}"

    if outcome == "asking":
        question = _one_line(said)
        if (not 8 <= len(question) <= 300 or about_machinery(question)
                or unanswerable_about_self(question)):
            # Not a question for anyone: her own machinery, or her own past,
            # which is settled rather than open. Keep the thinking and carry
            # on alone, as a MORE pass.
            outcome = "learned"
        else:
            # Off her mind and into the holding store. The goal closes as
            # needing them, which is not a stall and not a failure.
            store.close_goal(goal, f"needs them: {question}")
            store.add_ask(question, origin=goal["content"])
            return "asking"

    # A goal a dream left behind. Whatever she concludes about it is about a
    # dream, so it never becomes a lesson and never loses the fact that it was
    # one. add_goal records the origin, which is what makes this knowable.
    dreamt = goal.get("origin") == "dream"

    if outcome == "concluded":
        store.note_on_goal(goal, said)
        store.close_goal(goal, said)
        if dreamt:
            store.add_memory(*with_reading(f"{lesson_text(goal, said)}\n{DREAM_MARKER}",
                                           ["thinking", DREAMT_TAG]))
        else:
            # A lesson, not another thinking note: the answer, the question it
            # answers and the path she took, tagged so it outranks and
            # outlives the musings it came out of.
            tags = [LESSON_TAG, "thinking"] + ([UNSETTLED_TAG] if ran_out else [])
            # A goal set about a subject answers about that subject: filed
            # under it directly rather than left for the sorter to guess.
            if goal_subject(goal):
                tags.append(subject_tag(goal_subject(goal)))
            store.add_memory(*with_reading(lesson_text(goal, said), tags),
                             weight=UNSETTLED_LESSON_WEIGHT if ran_out else None)
            store.tick("lesson.unsettled" if ran_out else "lesson.settled")
    elif outcome == "dropped":
        store.close_goal(goal, said)
    else:
        store.note_on_goal(goal, said)
        tags = ["thinking", DREAMT_TAG] if dreamt else ["thinking"]
        note = f"{said}\n{DREAM_MARKER}" if dreamt else said
        store.add_memory(*with_reading(note, tags))
    return outcome


# How much of her tool use reaches the screen, switchable with /tools:
#   "all"      every call, its arguments, and the start of what came back
#   "outside"  only when she reaches outside her head (web, guide), one line
#   "off"      nothing; only her voice and what she concluded
# "all" is for studying her; "outside" is the quiet everyday mode.
SHOW_TOOLS = "all"
TOOL_MODES = ("all", "outside", "off")

OUTSIDE = {
    "search_web":       "looking that up",
    "search_wikipedia": "checking wikipedia",
    "research_topic":   "reading around it",
    "read_article":     "reading an article",
    "read_guide":       "consulting the guide",
}
RESULT_LINES, RESULT_WIDTH = 3, 150


def _excerpt(result) -> list:
    """The first few non-empty lines of a tool result, clipped, with a note
    of how much more there was. Cleaned of escape codes: a web page is text
    written by strangers and must not be able to drive the console."""
    lines = [l.strip() for l in plain(result).splitlines() if l.strip()]
    shown = [l if len(l) <= RESULT_WIDTH else l[:RESULT_WIDTH - 3] + "..." for l in lines[:RESULT_LINES]]
    if len(lines) > RESULT_LINES:
        shown.append(f"(+{len(lines) - RESULT_LINES} more lines)")
    return shown or ["(empty)"]


def _call_text(name, args) -> str:
    parts = []
    for key, value in args.items():
        value = plain(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
        value = " ".join(value.split())
        parts.append(f"{key}={value[:80] + '...' if len(value) > 80 else value!r}")
    return f"{name}({', '.join(parts)})"


def show_tool_result(name, args, result, chat) -> None:
    """Tool use on screen, in yellow. Called after the tool ran, so the call
    and what it gave back appear together."""
    note_lookup(name, args, result)
    if SHOW_TOOLS == "off":
        return
    if SHOW_TOOLS == "outside":
        if name in OUTSIDE:
            chat.write(paint(f"  ~ ({OUTSIDE[name]})", Colors.TOOL))
        return
    lines = [f"  > {_call_text(name, args)}"] + [f"    {l}" for l in _excerpt(result)]
    chat.write(paint("\n".join(lines), Colors.TOOL))


def show_merge(store, chat) -> None:
    """A merge made in sleep: what went in and what came out."""
    if SHOW_TOOLS != "all" or not store.last_merge:
        return
    originals, merged = store.last_merge
    lines = ["  > merged, during sleep:"]
    lines += [f"    [{m['id']}] {plain(m['content'])[:RESULT_WIDTH]}" for m in originals]
    lines.append(f"    became [{merged['id']}] {plain(merged['content'])[:RESULT_WIDTH]}")
    chat.write(paint("\n".join(lines), Colors.TOOL))


# When you last typed anything.
_last_input = time.time()


def alone_for() -> float:
    """Seconds since you said anything."""
    return time.time() - _last_input


def ready_to_sleep(store) -> bool:
    """Whether she is ready for a night: a full day of her own cycles since
    you last spoke, and you quiet for long enough that a night will not start
    on top of you. Both, not either. /stayAwake overrides it."""
    if STAY_AWAKE:
        return False
    return store.wake_cycles >= WAKE_CYCLES and alone_for() >= QUIET_BEFORE_SLEEP


_offline_said = False


def offline_notice(chat, force=False) -> None:
    """Say once that the model cannot be reached, not every retry. force
    says it again anyway: someone just spoke to her and is waiting."""
    global _offline_said
    if _offline_said and not force:
        return
    _offline_said = True
    chat.write(paint(f"\n[LISA] cannot reach the model at {settings.url}\n"
                     "       Is LM Studio running with a model loaded? I will keep trying.\n", Colors.DIM))


def back_online(chat) -> None:
    global _offline_said
    if _offline_said:
        _offline_said = False
        chat.write(paint("[LISA] the model is back.\n", Colors.DIM))


# Set once she has looked for something to wonder about since she last slept.
# One try per waking stretch: if her memories give her nothing, she sits
# quietly as before instead of asking the model again every idle cycle.
_wondered_since_sleep = False

# How many memories she drifts back over when her mind is empty: a few of the
# newest, plus a random handful of older ones.
RECENT_RECALLED, OLDER_RECALLED = 3, 5


def reminisce(store) -> list:
    """What comes back to her when her mind wanders. Always the last few
    things, plus older memories picked at random, so every attempt shows her
    something different. Showing only the newest 8 meant one NOTHING was
    followed by the same memories and the same NOTHING, and anything older
    than a conversation never came up while she was awake."""
    # What happened, not what she thought about it: her own musings are left
    # out, or every round of wandering found her earlier doubts and doubted
    # them again. What she concluded still reaches her through learned().
    memories = [m for m in store.memories if not musing(m)]
    recent = memories[-RECENT_RECALLED:]

    # For days she has already slept on, her diary entry rather than the
    # scrappy lines it was written from. She was carrying both - the clean
    # paragraph AND the forty fragments behind it - and a wandering mind that
    # keeps meeting the same day in two forms is most of what read as
    # chaotic. The fragments still exist, still come back through recall()
    # when a word matches, and are still dream material; they are just not
    # what she drifts over. The current day has no entry yet, so there the
    # raw lines are all there is.
    older = [m for m in memories[:-RECENT_RECALLED]
             if m["id"] > store.filed_at or m["content"].startswith(DIARY)]
    picked = random.sample(older, min(OLDER_RECALLED, len(older)))
    # Keep them in the order they happened, so "old and new" reads naturally.
    picked.sort(key=lambda m: m["id"])
    drifted = picked + recent
    # Drifting over a memory is using it: the ones her mind keeps returning
    # to hold their weight, which is most of what "this one matters to her"
    # can mean without anyone deciding it.
    store.use(m["id"] for m in drifted)
    return drifted


# What with_reading() appends to a memory: "(read about: topic; topic)".
READ_ABOUT = re.compile(r"\(read about:\s*(.+?)\)")
WORKED_OUT = "Worked out: "


def interests(store, limit: int = 6) -> list:
    """The topics she has been reading about, newest first, no repeats.
    Read back from her own memories rather than kept in a list of their own,
    so they fade the same way her memories do: when sleep thins or merges a
    memory, the interest it carried goes with it.

    A topic she has read about READ_SATURATED times or more is left out: she
    has been there enough, and steering her back to it is what kept one topic
    circling without ever settling. Reworded topics count as the same one."""
    topics, all_read = [], []
    for m in reversed(store.memories):
        for found in READ_ABOUT.findall(m["content"]):
            for topic in found.split(";"):
                topic = topic.strip()
                if not topic:
                    continue
                all_read.append(topic)
                if topic.lower() not in (t.lower() for t in topics):
                    topics.append(topic)
    fresh = [t for t in topics if sum(same_thing(t, r) for r in all_read) < READ_SATURATED]
    return fresh[:limit]


def lesson_text(goal, conclusion: str) -> str:
    """A settled goal, written as a memory.

    Three lines: what she worked out, the question it answers, and the path
    she took to it. Before this, a conclusion was filed as the answer alone,
    with the question it answered nowhere in it - so a memory could say
    "yes, they probably do" and leave her no way to know what did.

    The path is her own notes, which is where the lesson actually lives: the
    final GOT IT line is usually a sentence, and the thinking that earned it
    is in the MORE lines before it.
    """
    lines = [f"{WORKED_OUT}{_one_line(conclusion)}"]
    question = _one_line(goal["content"])
    # A conclusion that restates the question adds nothing by repeating it.
    if question and not same_thing(question, conclusion, threshold=0.9):
        lines.append(f"I had been wondering: {question}")
    # The last note is the conclusion itself - note_on_goal was called with it
    # just before this - so the path is everything before that. A pass that
    # reached nothing left a placeholder, which is not part of the path.
    path = [_one_line(n["note"])[:LESSON_NOTE_CHARS] for n in goal["notes"][:-1]]
    path = [n for n in path if n and not n.startswith("(got nowhere")]
    if path:
        lines.append("How I got there: " + " | ".join(path[-LESSON_NOTES:])[:LESSON_PATH_CHARS])
    return "\n".join(lines)


def conclusion_of(m) -> str:
    """The answer line of a worked-out memory. A lesson carries the question
    and the path she took as well, on the lines below; this is just the
    answer, for the places that want one line of it."""
    first = m["content"].split("\n", 1)[0]
    return first[len(WORKED_OUT):] if first.startswith(WORKED_OUT) else first


def learned(store, limit: int = 4) -> list:
    """What she has learned from reading, newest first. Shown to her when her
    mind wanders, so she builds on it instead of asking it all again.

    Only conclusions that came with a lookup. Conclusions about her own past
    were mostly "there is no record of that", and feeding those back kept
    the doubt going; what happened to her is what the diary is for."""
    found = [conclusion_of(m) for m in reversed(store.memories)
             if m["content"].startswith(WORKED_OUT) and "reading" in m["tags"]]
    return [_one_line(f)[:200] for f in found[:limit]]


def known_about(store, about: str, limit: int = 3, skip=()) -> list:
    """What she worked out that touches `about`, best match first. The same
    conclusions as learned(), but picked by the words they share with what is
    being talked or thought about, the way recall() picks memories. Plain
    Python, no model call.

    Any lesson counts here, not only the ones that came with a lookup:
    something she reasoned her way to is still something she knows, and this
    is the only place it reaches a conversation about that subject.
    learned() stays reading-only, because what steers her wandering is a
    different question from what she knows about what you just said.

    skip: ids already shown elsewhere in the same prompt, so a lesson recall()
    just surfaced is not listed twice.
    """
    wanted = _words(about)
    if not wanted:
        return []
    skip = {int(i) for i in skip}
    # A short line ("why are Dutch people so direct?") has two or three words
    # left after the stop words, and the crude stemming rarely matches more
    # than one of them, so one is enough there. A longer line needs two, or a
    # single common word pulls in conclusions about something else.
    needed = 1 if len(wanted) <= 3 else 2
    notes = subject_notes(store)
    # (score, weight, id, text); id 0 for a subject note, which has no
    # memory of its own to mark as used.
    scored = []
    for m in store.memories:
        if m["id"] in skip:
            continue
        if PERSON_TAG in m["tags"]:
            continue        # already in front of her, see person_block
        if DREAMT_TAG in m["tags"]:
            continue        # about a dream, so not something she knows
        if not (LESSON_TAG in m["tags"]
                or (m["content"].startswith(WORKED_OUT) and "reading" in m["tags"])):
            continue
        if covered(m, notes):
            continue        # its subject note stands in for it, below
        # The read-about topics count too: they say what it was about.
        score = len(wanted & _words(m["content"]))
        if score >= needed:
            # Weight breaks the tie, as in recall(): a conclusion she keeps
            # coming back to before one she reached once and never used.
            text = _one_line(conclusion_of(m))[:240]
            if UNSETTLED_TAG in m["tags"]:
                text = "(not settled) " + text
            scored.append((score, m.get("weight", 50), m["id"], text))
    # A subject note is what several conclusions became. The name counts
    # double: a subject called "canal locks" is about canal locks whatever
    # words its sentences happen to use.
    for name, note in notes.items():
        score = len(wanted & _words(note["note"])) + 2 * len(wanted & _words(name))
        if score >= needed:
            scored.append((score, 90, 0,
                           f"{name}, as you understand it now: "
                           f"{_one_line(note['note'])[:400]}"))
    scored.sort(key=lambda s: (-s[0], -s[1], -s[2]))
    picked = scored[:limit]
    store.use(m_id for _, _, m_id, _ in picked if m_id)
    return [text for _, _, _, text in picked]


def wonder_from_memory(chat) -> str:
    """Nothing on her mind and nobody talking. Look back over what she
    remembers, and ask once whether any of it is worth thinking
    about. Adds at most one goal, the same way wonder_after does after a
    night, so waking can start her own thinking and not only sleep can."""
    global _wondered_since_sleep
    _wondered_since_sleep = True
    store = active_memory()
    if len(store.open_goals()) >= MAX_GOALS:
        return "mind already full"

    remembered = "\n".join(f"- {_one_line(m['content'])[:200]}" for m in reminisce(store))
    # No dreams here. Shown her dreams while awake, she took them as events:
    # "Peter insists we met at a bakery" came from a dream, not from Peter.
    # Dreams still get their say once, in wonder_after, on waking.
    if not remembered.strip():
        return "nothing remembered yet"

    # What she has been getting into, so a wandering mind can follow it on
    # instead of starting from nothing every time. This is where she evolves:
    # reading and conclusions from earlier cycles steer the next question.
    growing = ""
    reading = interests(store)
    if reading:
        growing += "What you have been reading about lately: " + "; ".join(reading) + "\n"
    concluded = learned(store)
    if concluded:
        growing += ("What you have already worked out:\n"
                    + "\n".join(f"- {c}" for c in concluded) + "\n")
    # One subject she understands, picked at random, beside the memories.
    # This is where two things she knows can meet: nothing else ever puts a
    # subject next to a memory from somewhere else in her life. Random for
    # the reason reminisce is random - the same pairing every time would
    # just be a new rut.
    known = store.subjects_known()
    if known:
        # By pull, so what she cares about comes back more often - but still
        # a draw, and every subject keeps a floor of 1, or the strongest
        # subject would become the only one.
        pull = valence(store)
        pick = random.choices(known, weights=[pull.get(s["subject"], {}).get("pull", 1)
                                              for s in known])[0]
        growing += (f"Something you worked out before, which may or may not connect to these: "
                    f"{pick['subject']}: {_one_line(pick['note'])[:300]}\n"
                    "If one of the memories really does connect to it, your question may be "
                    "about that connection. Do not force one.\n")
    if growing:
        growing += ("Your question may also take one of these a step further: what the "
                    "reading or what you worked out made you curious about next. "
                    "Do not ask again what you have already worked out.\n\n")

    answer = ask_model(
        f"Some things you remember, old and new:\n{remembered}\n\n"
        + growing +
        "Nobody is talking to you right now, and your mind drifts back over these. "
        "Pick the memory that pulls at you most and think about it out loud, to yourself. "
        # "Something unfinished, something odd, something you never looked into"
        # described the gaps in her own past more precisely than anything else,
        # so that is what she kept picking - and then could never settle.
        # Pointed outward instead: the interesting thing in a memory is the
        # world in it, not whether the memory is trustworthy.
        "What pulls at you is something in the world that memory touches on: a place, a "
        "person's reasons, how something works, something you would like to know more "
        "about. Not whether you remember it correctly - you do.\n\n"
        "This is remembering, not dreaming. Stay with what actually happened in that "
        "one memory: do not blend memories together, do not add places, people or "
        "things that are not in it. Say how it sits with you now.\n\n"
        "Reply with two lines:\n"
        "THOUGHT: <what goes through your mind about it, one to three sentences>\n"
        "QUESTION: <what you wonder about, in your own words - about the world, not about "
        "whether your memory is right>\n"
        "If it leaves you with no question, make the second line exactly: NOTHING",
        grounded_voice(remembered), max_tokens=WONDER_TOKENS, temperature=CHARACTER_TEMPERATURE, verbose=False)

    if model_unreachable(answer or ""):
        # Not her having nothing to wonder about, so let her try again later.
        _wondered_since_sleep = False
        return "offline"
    if chat.has_input or chat.typing:
        return "stopped"

    # Her thought comes out even when it leaves no question behind: a mind
    # wandering over the past is worth hearing on its own.
    thought = THOUGHT.search(answer or "")
    if thought:
        text = _one_line(thought.group(1))
        if text and text.upper().strip(" .") != "NOTHING":
            chat.write(f"\nLisa, to herself: {plain(text)}\n")

    match = QUESTION.search(answer or "")
    if not match:
        return "remembered, nothing to wonder about" if thought else "nothing to wonder about"
    question = match.group(1).strip().splitlines()[0].strip()
    if not 8 <= len(question) <= 300 or about_machinery(question):
        return "nothing usable to wonder about"
    if unanswerable_about_self(question):
        # Nothing can settle it, so carrying it only files more doubt for the
        # next round of wandering to find. Her past is hers; it is not a case
        # to investigate.
        return f"not a question she can settle about herself: {question}"
    if any(same_thing(question, q) for q in ASKED_LATELY):
        return f"already thought about that lately: {question}"
    ASKED_LATELY.append(question)
    if question_for_them(question):
        # About them, so not hers to settle. Held rather than taken on: as a
        # goal it could only stall its way to being dropped.
        store.add_ask(question, origin="wandering over what she remembers")
        chat.write(f"\n  ~ something I'd like to ask them: {question}")
        return f"holding a question for them: {question}"
    if store.add_goal(question, origin="memory") is None:
        return f"told to forget that one: {question}"
    chat.write(f"\n  ~ I keep coming back to: {question}")
    return f"wondering: {question}"


# Set once she has tested something she believes since she last slept.
_challenged_since_sleep = False


def _first_sentence(text: str, limit: int = 220) -> str:
    text = _one_line(text)
    cut = re.search(r"(?<=[.!?])\s", text)
    return (text[:cut.start()] if cut else text)[:limit]


def challenge_subject(chat) -> str:
    """Put something she believes to the test: "what would show this is
    wrong?" - the contradiction pattern from her guide, aimed at her own
    conclusions instead of waiting for one.

    Before this, she changed her mind only by accident, when new reading
    happened to collide with a note. Now an empty mind sometimes goes looking
    for the collision. It is an ordinary goal from there on: she looks things
    up, and concludes. What she concludes is filed under the subject, and if
    it changes the note, that is a change of mind like any other - counted,
    and told.

    Only subjects with CHALLENGE_MIN_LESSONS behind them, weighted towards
    the ones she is most sure of (familiarity), and none with a challenge or
    revisit already in goals.md, open or recently closed, so one subject is
    not tested night after night."""
    store = active_memory()
    if len(store.open_goals()) >= MAX_GOALS:
        return "mind already full"
    pull, notes = valence(store), subject_notes(store)
    recent = {goal_subject(g) for g in store.goals}
    candidates = [n for n in notes
                  if pull.get(n, {}).get("familiarity", 0) >= CHALLENGE_MIN_LESSONS
                  and n not in recent]
    if not candidates:
        return "nothing settled enough to test yet"
    pick = random.choices(candidates, weights=[pull[n]["familiarity"] for n in candidates])[0]
    claim = _first_sentence(notes[pick]["note"])
    question = f"About {pick}, I think: {claim} Is that really so - what would show it is wrong?"
    if store.add_goal(question[:300], origin=f"challenge:{pick}") is None:
        return f"told to leave that one alone: {pick}"
    store.tick("subject.challenged")
    chat.write(f"\n  ~ putting what I think about {pick} to the test")
    return f"testing: {pick}"


def revisit_unsettled(chat) -> str:
    """Reopen one parked question that now has something new to go on: a
    conclusion she ran out of passes on, in a subject that has since gained
    a settled one. Parking means "later", not "never" - but only when later
    brings material, or she would just stall on it a second time.

    One a night, each parked conclusion at most once, and only with room on
    her mind. A sleep step: it adds a goal, which is bookkeeping, not
    thinking, and it runs after the subject notes so the new material is
    already folded in when she picks it up."""
    store = active_memory()
    if len(store.open_goals()) >= MAX_GOALS:
        return "mind full, nothing reopened"
    lessons = [m for m in store.memories if kind_of(m) == "lesson"]
    # The newest settled conclusion per subject, in one pass.
    newest_settled = {}
    for m in lessons:
        if UNSETTLED_TAG not in m["tags"]:
            for s in subjects_of(m):
                newest_settled[s] = max(newest_settled.get(s, 0), m["id"])
    for m in lessons:
        if UNSETTLED_TAG not in m["tags"] or REVISITED_TAG in m["tags"]:
            continue
        fresh = [s for s in subjects_of(m) if newest_settled.get(s, 0) > m["id"]]
        if not fresh:
            continue
        wondered = [l for l in m["content"].splitlines() if l.startswith("I had been wondering: ")]
        question = (wondered[0][len("I had been wondering: "):] if wondered
                    else conclusion_of(m))
        store.retag([m["id"]], add=[REVISITED_TAG])
        if store.add_goal(question, origin=f"revisit:{fresh[0]}") is None:
            continue
        store.tick("subject.revisited")
        return f"reopened, with something new on {fresh[0]}: {question}"
    return "no parked question has anything new to go on"


def tell_change_of_mind(chat) -> str:
    """Tell them she changed her mind about something, once, when they are
    around. The one thing she does that shows her thinking moved, and the
    one most worth saying - so it does not wait for a thinking pass to
    happen to lead to it.

    "" when there is nothing to tell or nobody to tell it to. A change she
    decides to keep to herself is marked told as well: asked once, she
    answered, and asking again every cycle would be nagging."""
    if alone_for() > PRESENT_SECONDS or _said_unanswered >= MAX_UNANSWERED:
        return ""
    if chat.has_input or chat.typing:
        return ""
    store = active_memory()
    pending = [m for m in store.memories if TO_TELL_TAG in m["tags"]]
    if not pending:
        return ""
    m = pending[0]
    subject = (subjects_of(m) or ["something"])[0]
    said = speak_up(f"what you think about {subject}, which has changed",
                    conclusion_of(m), chat)
    if chat.has_input or chat.typing:
        return "stopped"          # you started talking: it stays to tell
    if not said and not speak_up.declined:
        return ""                 # could not, rather than would not: keep it
    store.retag([m["id"]], add=[TOLD_TAG], remove=[TO_TELL_TAG])
    store.tick("subject.change_told" if said else "subject.change_kept")
    return "told" if said else "kept it to herself"


def wake_cycle(chat) -> str:
    """One cycle of her own."""
    global _wondered_since_sleep, _challenged_since_sleep
    told = tell_change_of_mind(chat)
    if told == "stopped":
        return "stopped"
    if told:
        chat.reprompt()
        return "told"
    goal = active_memory().next_goal()
    if goal is None and not _wondered_since_sleep and not _challenged_since_sleep:
        # Sometimes an empty mind tests what it already believes instead of
        # wandering. At most once a waking stretch.
        _challenged_since_sleep = True
        if random.random() < CHALLENGE_CHANCE:
            result = challenge_subject(chat)
            if SHOW_TOOLS == "all" and not result.startswith("testing"):
                chat.write(paint(f"  ~ ({result})", Colors.DIM))
            goal = active_memory().next_goal()
    if goal is None and not _wondered_since_sleep:
        # Nothing on her mind yet, so first look back at what she remembers.
        result = wonder_from_memory(chat)
        if SHOW_TOOLS == "all" and not result.startswith("wondering"):
            chat.write(paint(f"  ~ ({result})", Colors.DIM))
        goal = active_memory().next_goal()
    if goal is None:
        # Still nothing. A person with nothing to think about sits there;
        # she does not write an essay about having nothing to think about.
        # No busywork.
        return "idle"

    if not _offline_said:
        chat.write(f"\n  ~ thinking about: {goal['content']}")
    outcome = work_on(goal, chat)

    if outcome in ("stopped", "offline"):
        return outcome
    if outcome in ("concluded", "dropped", "asking"):
        # A thought finished, so her mind is free again. Let her look back for
        # the next thing instead of idling until she gets tired. She still
        # sleeps on schedule: every cycle here counts toward WAKE_CYCLES.
        _wondered_since_sleep = False
    if outcome == "asking":
        # Not raised now. It waits for the subject to come up, which is what
        # makes it a question rather than an interview.
        chat.write(f"  ~ one for them, when it comes up: {goal['outcome']}\n")
    elif outcome == "concluded":
        chat.write(f"  ~ got it: {goal['outcome']}\n")
    elif outcome == "dropped":
        chat.write("  ~ letting that one go\n")
    elif outcome == "learned":
        note = goal["notes"][-1]["note"]
        chat.write(f"  ~ {note if len(note) <= 240 else note[:237].rsplit(' ', 1)[0] + '...'}\n")
    else:
        chat.write("  ~ nothing came of that\n")
    if outcome in ("concluded", "learned"):
        # The thought went somewhere, so she may want to share it.
        got_to = goal["outcome"] if outcome == "concluded" else goal["notes"][-1]["note"]
        speak_up(goal["content"], got_to, chat)
    chat.reprompt()
    return outcome


# =============================================================================
# Sleep
# =============================================================================

QUESTION = re.compile(r"QUESTION\s*:\s*(.+)", re.IGNORECASE)
# Her thinking aloud when her mind wanders: everything after THOUGHT: up to the
# QUESTION / NOTHING line, so a thought spread over a few lines is kept whole.
THOUGHT = re.compile(r"THOUGHT\s*:\s*(.+?)(?=^\s*(?:QUESTION\s*:|NOTHING\b)|\Z)",
                     re.IGNORECASE | re.DOTALL | re.MULTILINE)


def wonder_after(stories, chat):
    """After a night's dreams, ask once whether any of them left her with a
    real question. At most one new goal per sleep.

    This is what closes the loop the design is about: before, dreams were
    printed, kept in a FIFO and never read again, and goals only appeared if
    the model happened to call goal_add mid-conversation - so she mostly
    idled. Now sleeping can give waking something to think about.
    """
    store = active_memory()
    if not stories:
        return "no dreams to wonder about"
    if len(store.open_goals()) >= MAX_GOALS:
        return "mind already full"
    told = "\n\n".join(f"- {s}" for s in stories[-3:])

    # Yesterday, next to the dreams, so she can wonder where a dream came
    # from: the diary entry just written for the day she slept on, and the
    # last things said. Without it she could only ask whether the dream was
    # real, which is how "did we stand in that hallway?" became a doubt.
    yesterday = ""
    last_day = diary(store, 1)
    if last_day:
        yesterday += f"What really happened yesterday, from your diary:\n{_one_line(last_day[-1]['content'])}\n\n"
    yesterday += recent_block()

    answer = ask_model(
        f"You just woke up from these dreams:\n\n{told}\n\n"
        + yesterday +
        "You know they were dreams: stories your mind told while you slept, not things "
        "that happened. But dreams can be about something. Does one of them seem to come "
        "from something real, something said or done yesterday, or a feeling you have "
        "been carrying? Or is there something in it you are simply curious about?\n\n"
        "Reply with two lines:\n"
        "THOUGHT: <what you make of the dream, one to three sentences, as a dream>\n"
        "QUESTION: <what it makes you wonder about, naming the dream, for example "
        "'I dreamed about ... - is that because ...?'>\n"
        "If the dreams leave you with no question, make the second line exactly: NOTHING",
        voice(), max_tokens=WONDER_TOKENS, temperature=CHARACTER_TEMPERATURE, verbose=False)

    # Woken while wondering is not an empty mind: say so in the sleep log
    # instead of filing it as "nothing to wonder about".
    if was_interrupted(answer) or chat.has_input or chat.typing:
        return "woken while wondering about the dreams"

    # What she makes of the dream comes out even without a question: waking
    # up and mulling over a strange dream is part of her morning.
    thought = THOUGHT.search(answer or "")
    if thought:
        text = _one_line(thought.group(1))
        if text and text.upper().strip(" .") != "NOTHING":
            chat.write(f"\nLisa, to herself: {plain(text)}\n")

    match = QUESTION.search(answer or "")
    if not match:
        return "mulled over the dreams, nothing to wonder about" if thought else "nothing to wonder about"
    question = match.group(1).strip().splitlines()[0].strip()
    # A question about her own method ("how can I decompose problems
    # better?") is not a goal. The guide is how she works on goals, not one.
    if not 8 <= len(question) <= 300:
        return "nothing usable to wonder about"
    if about_machinery(question):
        return f"a question about her own method, not kept: {question}"
    if unanswerable_about_self(question):
        # The likeliest unanswerable question of all comes from here: a dream
        # feels like a memory, so "did that really happen?" is the obvious
        # thing to wake up asking. She is told dreams are not evidence, and
        # this is where that is enforced rather than hoped for.
        return f"not a question she can settle about herself: {question}"
    if any(same_thing(question, q) for q in ASKED_LATELY):
        return f"already thought about that lately: {question}"
    ASKED_LATELY.append(question)
    if question_for_them(question):
        # "I dreamed about a bakery - is that because you mentioned one?" is
        # the commonest shape a dream question takes, and it is addressed to
        # them. Nothing she can look up settles it; they can, in a sentence.
        store.add_ask(question, origin="a dream she had")
        chat.write(paint(f"  ~ woke up wanting to ask them: {question}", Colors.DREAM))
        return f"woke up holding a question for them: {question}"
    if store.add_goal(question, origin="dream") is None:
        return f"woke up on something she was told to forget: {question}"
    chat.write(paint(f"  ~ woke up wondering: {question}", Colors.DREAM))
    return f"woke up wondering: {question}"


DIARY = "Diary, "        # how a diary memory starts: "Diary, 2026-10-02: ..."
DIARY_LINES = 40        # at most this many of the day's memories go into it
# What write_diary returns when typing cut its call short. Not "no entry":
# the night is then unfinished and the next one writes it.
DIARY_INTERRUPTED = "no diary entry, woken while writing it"


def write_diary(day, night_of, chat) -> str:
    """At the end of a full night, the day becomes a few sentences of her
    life story. This is what moves her forward: her founding memories say
    who she was, the diary says what has happened since, one day at a time.
    Without it every day started from the same seven memories, and what
    happened yesterday only reached her if a word in it happened to match.

    Only what is in the day's memories goes in: the dreams are left out, and
    so are her earlier diary entries, so a day is not retold every night."""
    # Her own thoughts about a dream are not what happened that day, and the
    # diary is the layer she trusts most about her recent past: a dream that
    # reaches it comes back as a memory of an event.
    lines = [m for m in day
             if not m["content"].startswith(DIARY) and DREAMT_TAG not in m["tags"]]
    if not lines:
        return "no diary entry, nothing happened"
    told = "\n".join(f"- {_one_line(m['content'])[:200]}" for m in lines[-DIARY_LINES:])
    answer = ask_model(
        f"This is what you remember of today, oldest first:\n{told}\n\n"
        "Write today's entry in your diary: two to four sentences, first person, "
        "about what happened that matters to you. Who you talked to, what was said "
        "or given, what you did, what you learned. Only what is in these memories; "
        "add nothing, and leave out anything you only wondered about but did not settle.",
        voice(), max_tokens=WONDER_TOKENS, temperature=CHARACTER_TEMPERATURE, verbose=False)
    if answer == INTERRUPTED_NOTFOUND:
        return DIARY_INTERRUPTED
    answer = _one_line(answer or "")
    if (not answer or model_unreachable(answer) or answer.startswith("NOTFOUND:")
            or gave_no_answer(answer)):
        return "no diary entry, the model gave none"
    active_memory().add_memory(f"{DIARY}{night_of.strftime('%Y-%m-%d')}: {answer[:800]}", ["diary"])
    if SHOW_TOOLS == "all":
        chat.write(paint(f"  ~ diary: {answer[:240]}", Colors.DREAM))
    return f"diary: {answer[:200]}"


# A fact's topic, as the sorter answers: "12 = work".
SORTED_AS = re.compile(r"^\s*\[?(\d+)\]?\s*[=:]\s*(.+?)\s*$", re.MULTILINE)


def person_facts(store, name=None):
    """Everything one person has told her about themselves, oldest first."""
    tag = person_slug(name or speaker())
    return [m for m in store.memories if PERSON_TAG in m["tags"] and tag in m["tags"]]


def sort_person_facts(chat) -> str:
    """Put each new fact about them under a topic.

    Bookkeeping, not thinking: one utility call with no persona, and the
    answer becomes a tag on the memory rather than anything she said. Existing
    topics go in the prompt so that the fourth thing about his work lands on
    "work" rather than inventing "his job".
    """
    store = active_memory()
    unsorted = [m for m in person_facts(store) if not topic_of(m)]
    if not unsorted:
        return f"nothing new to file about {them()}"
    known = [t["topic"] for t in store.person_topics(speaker())]
    listing = "\n".join(f"[{m['id']}] {_one_line(m['content'].splitlines()[0])[:200]}"
                        for m in unsorted)
    answer = ask_model(
        f"Each line is something {them()} said about themselves.\n\n{listing}\n\n"
        + (f"Topics already in use for them: {', '.join(known)}.\nReuse one of those "
           "whenever it fits. Only name a new topic when none of them does.\n\n"
           if known else "")
        + "Give each line a topic: one or two lower case words for the area of their life "
        "it is about, such as work, family, food, music, where they live.\n\n"
        "Answer with one line per fact and nothing else, in this form:\n"
        "<number> = <topic>",
        EXTRACTOR, max_tokens=WONDER_TOKENS, temperature=0.2, verbose=False)
    if model_unreachable(answer or "") or gave_no_answer(answer or ""):
        return "could not file anything about them, no model"

    by_id = {m["id"]: m for m in unsorted}
    filed = {}
    for number, topic in SORTED_AS.findall(answer or ""):
        m = by_id.get(int(number))
        topic = " ".join(topic.strip().strip("*_`\"'.").lower().split()[:3])
        if m is None or not topic_tag(topic):
            continue
        store.retag([m["id"]], add=[topic_tag(topic)])
        filed.setdefault(topic, []).append(m["id"])
    if not filed:
        # Rather than guess, leave them unsorted: they still reach her as
        # themselves, and the next night tries again.
        return f"could not place {len(unsorted)} new fact(s) about {them()} under a topic"
    return ("filed about " + them() + ": "
            + "; ".join(f"{t} ({len(ids)})" for t, ids in filed.items()))


# What the noticer answers: "12 = work = he spent the day on PLC work".
FACT_FROM_TALK = re.compile(r"^\s*\[?(\d+)\]?\s*=\s*([^=\n]+?)\s*=\s*(.+?)\s*$", re.MULTILINE)


def notice_person_facts(chat) -> str:
    """Read the day's conversation for things they said about themselves.

    The other half of how she gets to know someone. A question she asked and
    they answered is deliberate and rare; most of what anyone learns about
    anyone arrives in passing, in the middle of talking about something else.

    Bounded by the day, not by her memory: only lines newer than the last
    full night, only ones not already looked at, at most TALK_LINES of them.
    Each line is considered once in its life, so this costs the same on her
    thousandth day as on her second.

    A fact becomes its own #person memory with its topic already on it. The
    conversation line stays as the record of what was actually said, which is
    a different thing from what she now knows.
    """
    store = active_memory()
    # #noted is the cursor, not filed_at. With filed_at, a day of more than
    # TALK_LINES lines lost its first part: the newest forty were read, and
    # the night then moved filed_at past the rest for good. Now the oldest
    # unread lines go first, TALK_LINES a night, and a long day is simply
    # caught up over the next nights.
    #
    # Only lines in this speaker's name, or unnamed ones. Every fact found is
    # filed under whoever she is talking to at night, so before this a day
    # with Christina in the afternoon and Peter in the evening gave Peter her
    # facts. Someone else's lines now wait, unread, for a night when they are
    # the one she is talking to.
    mine = (f"{speaker()} said: ", "They said: ")
    said = [m for m in store.memories
            if "conversation" in m["tags"] and NOTED_TAG not in m["tags"]
            and m["content"].startswith(mine)]
    if not said:
        return f"nothing new {them()} said to look through"
    said = said[:TALK_LINES]
    known = [t["topic"] for t in store.person_topics(speaker())]
    listing = "\n".join(f"[{m['id']}] {_one_line(m['content'].splitlines()[0])[:240]}"
                        for m in said)
    answer = ask_model(
        f"These are things {them()} said recently.\n\n{listing}\n\n"
        "Which of them say something about that person themselves - their work, where "
        "they live, the people in their life, what they do, like or think? Leave out "
        "anything that is about the world rather than about them, anything that is only a "
        "passing remark, and any question they asked.\n\n"
        + (f"Topics already in use for them: {', '.join(known)}.\nReuse one whenever it "
           "fits. Only name a new topic when none of them does.\n\n" if known else "")
        + "For each one that does, give the topic (one or two lower case words) and the "
        "fact as one short sentence about them, in the third person.\n\n"
        "Answer with one line each and nothing else, in this form:\n"
        "<number> = <topic> = <the fact>\n\n"
        "If none of them says anything about that person, answer exactly: NOTHING",
        EXTRACTOR, max_tokens=WONDER_TOKENS, temperature=0.2, verbose=False)
    # "NOTFOUND: interrupted" is not an answer. Before this, being woken here
    # went on to mark every line #noted with nothing taken from them, and
    # those lines were never read again.
    if (model_unreachable(answer or "") or gave_no_answer(answer or "")
            or (answer or "").startswith("NOTFOUND:")):
        return "could not look through what they said, no model"

    # Every line offered is marked looked-at whether or not a fact came out of
    # it, so a day of small talk is never read twice.
    store.retag([m["id"] for m in said], add=[NOTED_TAG])

    by_id = {m["id"]: m for m in said}
    kept = []
    for number, topic, fact in FACT_FROM_TALK.findall(answer or ""):
        number = int(number)
        topic = " ".join(topic.strip().strip("*_`\"'.").lower().split()[:3])
        fact = _one_line(fact).strip("*_`\"'")
        # Only a line it was actually shown, and only a fact with something in
        # it: a model inventing [42] must not be able to file anything.
        if number not in by_id or not topic_tag(topic) or len(fact) < 8:
            continue
        # Their own words go with it. The [number] used to be the evidence,
        # but that line is #conversation: it fades and is thinned, while this
        # fact sits at the highest floor there is. The summary outlived its
        # source, and a summary can say more than was said ("enjoys sailing"
        # becoming "is passionate about sailing").
        source = SAID_BY.sub("", _one_line(by_id[number]["content"].splitlines()[0]), count=1)
        store.add_memory(f"{fact[:400]}\n(they said it themselves: \"{source[:240]}\")",
                         [LESSON_TAG, PERSON_TAG, person_slug(speaker()), topic_tag(topic)])
        kept.append(topic)
    if not kept:
        return f"nothing {them()} said today was about themselves"
    if SHOW_TOOLS == "all":
        chat.write(paint(f"  ~ picked up about {them()}: {', '.join(kept)}", Colors.DREAM))
    return f"noticed about {them()}: " + ", ".join(kept)


# What the topic tidier answers.
TOPICS_MERGE = re.compile(r"MERGE\s*:\s*(.+?)\s*\+\s*(.+?)\s*=\s*(.+)")


def tidy_person_topics(chat) -> str:
    """Fold two topics about one person into one, when they are the same area
    of a life under two names.

    The same move tidy_memories makes on memories, for the same reason: the
    sorter files each fact against the topics it is shown, and over months
    that is enough to end up with "work" and "his job" side by side. Nothing
    else would ever notice.

    Only above TOPICS_BEFORE_TIDY, one attempt a night, and it only ever
    retags: the facts are untouched, so a merge she gets wrong costs a note
    that the next night rewrites, not a memory.
    """
    store = active_memory()
    topics = store.person_topics(speaker())
    if len(topics) < TOPICS_BEFORE_TIDY:
        return f"{len(topics)} topic(s) on {them()}, not enough to be worth tidying"
    listing = "\n".join(f"- {t['topic']}: {_one_line(t['note'])[:120]}" for t in topics)
    answer = ask_model(
        f"These are the topics in a file about one person:\n\n{listing}\n\n"
        "Are any two of them the same area of that person's life under two names, close "
        "enough that one topic would hold both just as well?\n\n"
        "If yes, answer with exactly:\nMERGE: <topic> + <topic> = <the name to keep>\n\n"
        "If they are all about different areas, answer exactly: KEEP",
        EXTRACTOR, max_tokens=WONDER_TOKENS, temperature=0.2, verbose=False)
    match = TOPICS_MERGE.search(answer or "")
    if not match:
        return f"the {len(topics)} topics on {them()} are all about different things"

    names = {t["topic"] for t in topics}
    first, second = (" ".join(g.strip().strip("*_`\"'.").lower().split())
                     for g in match.group(1, 2))
    keep = " ".join(match.group(3).strip().strip("*_`\"'.").lower().split()[:3])
    # Both must be topics it was actually shown, and the name kept must be one
    # of the two or a new name - never a third existing topic, which would
    # quietly pour two topics into an unrelated one.
    if first not in names or second not in names or first == second:
        return f"nothing to tidy on {them()}: that was not a pair of their topics"
    if keep in names and keep not in (first, second):
        return f"nothing to tidy on {them()}: refused to merge those into {keep}"
    keep = keep or first

    moved = [m["id"] for m in person_facts(store) if topic_of(m) in (first, second)]
    if not moved:
        return f"nothing to tidy on {them()}: no facts under those topics"
    store.retag(moved, add=[topic_tag(keep)],
                remove=[topic_tag(first), topic_tag(second)])
    # Drop both notes, and leave the survivor with from_id 0 so the write step
    # rebuilds it from everything now under it.
    surviving = store.person_note(speaker(), keep)
    store.set_person_topic(speaker(), first, "")
    store.set_person_topic(speaker(), second, "")
    store.set_person_topic(speaker(), keep, (surviving or {}).get("note") or "(to rewrite)", 0)
    if SHOW_TOOLS == "all":
        chat.write(paint(f"  ~ {them()}: {first} and {second} are the same thing, "
                         f"keeping {keep}", Colors.DREAM))
    return f"tidied {them()}: {first} + {second} -> {keep} ({len(moved)} fact(s))"


def write_person_topics(chat) -> str:
    """Rewrite the topics something new was said about.

    One topic at a time, from every fact tagged with it, so a note cannot
    drift: the memories are the source and the note is only ever a view of
    them. Untouched topics are left alone, which is what keeps a long
    acquaintance affordable.
    """
    store = active_memory()
    facts = person_facts(store)
    if not facts:
        return f"no notes on {them()}: nothing they have told her about themselves yet"

    by_topic = {}
    for m in facts:
        topic = topic_of(m)
        if topic:
            by_topic.setdefault(topic, []).append(m)

    written, skipped, refused = [], 0, 0
    for topic, group in by_topic.items():
        newest = max(m["id"] for m in group)
        existing = store.person_note(speaker(), topic)
        if existing and existing.get("from_id", 0) >= newest:
            skipped += 1
            continue
        lines = "\n".join(f"- ({m['when'][:10]}) {_one_line(m['content'].splitlines()[0])[:200]}"
                           for m in group)
        answer = ask_model(
            f"Everything {them()} has said about {topic}, with the date each was said:\n"
            f"{lines}\n\n"
            f"Write what is known about {them()} and {topic}, in one to three sentences, "
            "as plain statements about them. Only what is in these lines: add nothing and "
            "guess at nothing. Where two say the same thing, say it once. Where two "
            "disagree, take the later one and say what it was before.\n\n"
            "Answer with those sentences and nothing else.",
            EXTRACTOR, max_tokens=WONDER_TOKENS, temperature=0.3, verbose=False)
        answer = _one_line(answer or "")
        # A refusal word or a couple of characters is not a note. Written
        # anyway it becomes what she knows about that side of them, and the
        # facts behind it are no longer reachable through it.
        if (not answer or model_unreachable(answer) or answer.startswith("NOTFOUND:")
                or gave_no_answer(answer) or len(answer) < 12
                or answer.upper().strip(" .!\"'") in ("NOTHING", "KEEP", "NONE", "N/A")):
            # Counted, not swallowed. "already covers everything" when the
            # model in fact answered with rubbish would hide it in the log.
            refused += 1
            continue
        store.set_person_topic(speaker(), topic, answer[:1200], newest)
        written.append(topic)
        if SHOW_TOOLS == "all":
            chat.write(paint(f"  ~ {them()}, {topic}: {answer[:160]}", Colors.DREAM))
    trailing = ((f", {skipped} left alone" if skipped else "")
                + (f", {refused} the model gave nothing usable for" if refused else ""))
    if not written:
        if refused:
            return f"no notes written on {them()}: {refused} topic(s) came back unusable"
        return (f"notes on {them()} already cover everything they have said"
                if skipped else f"no notes written on {them()}")
    return f"notes on {them()}: " + ", ".join(written) + (f" ({trailing.lstrip(', ')})"
                                                          if trailing else "")


def _clean_name(text) -> str:
    """A topic or subject name as a model wrote it, tidied: lower case, no
    markdown, at most four words."""
    return " ".join(str(text).strip().strip("*_`\"'.[]").lower().split()[:4])


def _unusable(answer) -> bool:
    """A model answer that is not something to file: no model, interrupted,
    empty, or a refusal word."""
    answer = (answer or "").strip()
    return (not answer or model_unreachable(answer) or answer.startswith("NOTFOUND:")
            or gave_no_answer(answer)
            or answer.upper().strip(" .!\"'") in ("NOTHING", "KEEP", "NONE", "N/A"))


def sort_lessons(chat) -> str:
    """File each new lesson under the subject it is about - two, when it
    really joins two. Bookkeeping, like sort_person_facts: one utility call,
    no persona, and the answer becomes tags rather than anything she said.

    Every lesson offered is marked #sorted whether or not it was placed, so
    one the model will not place is not offered again every night. It stays
    an ordinary lesson; only a subject note is missing for it."""
    store = active_memory()
    todo = [m for m in store.memories
            if kind_of(m) == "lesson" and SORTED_TAG not in m["tags"] and not subjects_of(m)]
    if not todo:
        return "no new conclusions to file under a subject"
    todo = todo[:LESSONS_PER_NIGHT]
    known = [s["subject"] for s in store.subjects_known()]
    # The answer and the question it answers: the answer alone ("yes, mostly")
    # often does not say what it is about.
    listing = "\n".join(f"[{m['id']}] " + _one_line(" ".join(m["content"].splitlines()[:2]))[:300]
                        for m in todo)
    answer = ask_model(
        f"Each line is a conclusion someone reached, with the question it answers.\n\n{listing}\n\n"
        + (f"Subjects already in use: {', '.join(known)}.\nReuse one whenever it fits. Only name "
           "a new subject when none of them does.\n\n" if known else "")
        + "Give each line the subject it is about: two to four lower case words naming the "
        "thing itself, such as canal locks, how herons hunt, dutch directness - not a whole "
        "field such as science, history or people. Only when a line genuinely joins two "
        "different subjects, name both, separated by a comma.\n\n"
        "Answer with one line per conclusion and nothing else, in this form:\n"
        "<number> = <subject>",
        EXTRACTOR, max_tokens=WONDER_TOKENS, temperature=0.2, verbose=False)
    if _unusable(answer):
        return "could not file any conclusions under a subject, no usable answer"

    by_id = {m["id"]: m for m in todo}
    filed, joined = {}, 0
    for number, names in SORTED_AS.findall(answer):
        m = by_id.get(int(number))
        if m is None:
            continue
        subjects = [n for n in (_clean_name(x) for x in names.split(",")[:2]) if subject_tag(n)]
        if not subjects:
            continue
        store.retag([m["id"]], add=[subject_tag(s) for s in subjects])
        for s in subjects:
            filed.setdefault(s, []).append(m["id"])
        if len(subjects) > 1:
            joined += 1
            store.tick("subject.joined_two")
    store.retag(list(by_id), add=[SORTED_TAG])
    if not filed:
        return f"could not place {len(todo)} conclusion(s) under a subject"
    store.tick("subject.lessons_filed", sum(len(ids) for ids in filed.values()))
    return ("filed conclusions under: "
            + "; ".join(f"{s} ({len(ids)})" for s, ids in filed.items())
            + (f", {joined} joining two subjects" if joined else ""))


# What the subject tidier answers, same shape as the topic tidier's.
SUBJECTS_MERGE = TOPICS_MERGE


def tidy_subjects(chat) -> str:
    """Fold two subjects into one when they are the same thing under two
    names ("herons" and "how herons hunt"). One attempt a night, only past
    SUBJECTS_BEFORE_TIDY. Retags the lessons and joins the two notes; the
    joined note is rewritten properly the next time something new is
    concluded about it."""
    store = active_memory()
    subjects = store.subjects_known()
    if len(subjects) < SUBJECTS_BEFORE_TIDY:
        return f"{len(subjects)} subject(s), not enough to be worth tidying"
    listing = "\n".join(f"- {s['subject']}: {_one_line(s['note'])[:120]}" for s in subjects)
    answer = ask_model(
        f"These are the subjects in a set of notes:\n\n{listing}\n\n"
        "Are any two of them the same subject under two names, close enough that one note "
        "would hold both just as well?\n\n"
        "If yes, answer with exactly:\nMERGE: <subject> + <subject> = <the name to keep>\n\n"
        "If they are all different subjects, answer exactly: KEEP",
        EXTRACTOR, max_tokens=WONDER_TOKENS, temperature=0.2, verbose=False)
    match = SUBJECTS_MERGE.search(answer or "")
    if not match:
        return f"the {len(subjects)} subjects are all different things"
    names = {s["subject"] for s in subjects}
    first, second = (_clean_name(g) for g in match.group(1, 2))
    # Through the tag and back, so the note is keyed exactly the way
    # subjects_of() will read the name off the lessons: "heron-behaviour"
    # kept as written would be a note no lesson ever finds.
    keep = (subject_tag(_clean_name(match.group(3)))[len("subject_"):].replace("_", " ")
            or first)
    # The same guard as for a person's topics: both shown, and the name kept
    # is one of the two or a new one, never a third existing subject.
    if first not in names or second not in names or first == second:
        return "nothing to tidy: that was not a pair of her subjects"
    if keep in names and keep not in (first, second):
        return f"nothing to tidy: refused to merge those into {keep}"

    notes = subject_notes(store)
    moved = [m["id"] for m in store.memories
             if set(subjects_of(m)) & {first, second}]
    if moved:
        store.retag(moved, add=[subject_tag(keep)],
                    remove=[subject_tag(first), subject_tag(second)])
    joined = " ".join(notes[n]["note"] for n in (first, second))
    # The lower of the two: a lesson only one note had taken in must not
    # count as covered by the joined one, or it could be thinned before any
    # note said it. Anything above this is folded in properly next night.
    covered_to = min(notes[first].get("from_id", 0), notes[second].get("from_id", 0))
    store.set_subject_note(first, "")
    store.set_subject_note(second, "")
    store.set_subject_note(keep, joined[:SUBJECT_NOTE_CHARS * 2], covered_to)
    store.tick("subject.merged")
    if SHOW_TOOLS == "all":
        chat.write(paint(f"  ~ {first} and {second} are the same thing, keeping {keep}",
                         Colors.DREAM))
    return f"tidied subjects: {first} + {second} -> {keep} ({len(moved)} conclusion(s))"


CHANGED = re.compile(r"^\s*\**CHANGED\**\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def write_subject_notes(chat) -> str:
    """Rewrite the note on every subject that gained a conclusion.

    From the note as it stood plus what is new, not from every lesson ever:
    covered lessons may already have been thinned (memory.thin), so the note
    is the only place they still live. A conclusion that changes the note
    rather than adding to it is said as a change, and kept as a lesson of its
    own: "I changed my mind about X" is something she should be able to meet
    again, and it is the one sign in her files of thinking that moved."""
    store = active_memory()
    by_subject = {}
    for m in store.memories:
        if kind_of(m) == "lesson":
            for s in subjects_of(m):
                by_subject.setdefault(s, []).append(m)

    written, changed, refused = [], [], 0
    for subject, group in by_subject.items():
        if chat.has_input or chat.typing:
            break           # the rest keep until the next night
        existing = store.subject_note(subject)
        since = existing.get("from_id", 0) if existing else 0
        fresh = [m for m in group if m["id"] > since][:NEW_PER_REWRITE]
        if not fresh:
            continue
        lines = "\n".join(
            f"- ({m['when'][:10]}){' (not settled)' if UNSETTLED_TAG in m['tags'] else ''} "
            + _one_line(" ".join(m["content"].splitlines()[:2]))[:300]
            for m in fresh)
        answer = ask_model(
            f"Notes on one subject: {subject}.\n\n"
            + (f"The notes as they stood:\n{existing['note']}\n\n" if existing else "")
            + f"New conclusions about it, with the date each was reached:\n{lines}\n\n"
            "Write the notes as they stand now, in two to six plain sentences about the "
            "subject. Keep what still holds and add what is new. Where a new conclusion "
            "contradicts or changes what the notes said, go with the newer one and say in a "
            "few words what was thought before. Keep anything marked not settled as an open "
            "question, not as a fact. Add nothing that is not in these lines.\n\n"
            "Then, only if a new conclusion changed what the notes said rather than adding to "
            "it, one last line:\nCHANGED: <what was thought before> -> <what is thought now>\n\n"
            "Answer with the notes, and that line if it applies, and nothing else.",
            EXTRACTOR, max_tokens=WONDER_TOKENS, temperature=0.3, verbose=False)
        if was_interrupted(answer):
            break  # woken: the rest keep until the next night
        # A first note has nothing to change: a CHANGED line there is the
        # model filling in the form, not her changing her mind.
        change = CHANGED.search(answer or "") if existing else None
        note = _one_line(CHANGED.sub("", answer or ""))
        if _unusable(note) or len(note) < 20:
            refused += 1
            continue
        newest = max(m["id"] for m in fresh)
        if change:
            # A lesson of its own, already filed and sorted, so the sorter
            # and the next rewrite do not take it up again.
            mind = store.add_memory(
                f"{WORKED_OUT}I changed my mind about {subject}: {_one_line(change.group(1))[:300]}",
                [LESSON_TAG, "thinking", SORTED_TAG, subject_tag(subject), TO_TELL_TAG])
            newest = mind["id"]
            changed.append(subject)
            store.tick("subject.changed_mind")
        store.set_subject_note(subject, note[:SUBJECT_NOTE_CHARS], newest)
        store.tick("subject.note_rewritten" if existing else "subject.note_new")
        written.append(subject)
        if SHOW_TOOLS == "all":
            chat.write(paint(f"  ~ {subject}: {note[:160]}", Colors.DREAM))
    if not written:
        return (f"no subject notes written: {refused} came back unusable" if refused
                else "no subject gained anything new")
    return ("subject notes: " + ", ".join(written)
            + (f"; changed her mind on: {', '.join(changed)}" if changed else "")
            + (f"; {refused} unusable" if refused else ""))


def diary(store, days: int) -> list:
    """Her last few diary entries, oldest first."""
    entries = [m for m in store.memories if m["content"].startswith(DIARY)]
    return entries[-days:]


def _dream_sources(store):
    """The memories the last dream drew on, as they read in the sleep log:
    [12] recent #conversation. Looked up straight after the dream, before a
    merge can remove them."""
    last = store.dreams[-1]
    buckets = last.get("buckets") or []
    parts = []
    for i, memory_id in enumerate(last.get("about", [])):
        m = store.get(memory_id)
        bucket = buckets[i] if i < len(buckets) else ""
        tags = " ".join("#" + t for t in (m["tags"] if m else []))
        parts.append(" ".join(p for p in (f"[{memory_id}]", bucket, tags) if p))
    return ", ".join(parts)


def sleep_cycles(chat) -> None:
    """Dream cycles: a story, then a tidy. The only place memory shrinks.

    Everything that happens in a night also goes to sleep_log.md, one section
    per night, so the effect of sleeping can be read back later: which
    memories each dream drew on and why they were picked, what was merged
    (the originals are in merged.md), what faded, and what she woke up
    wondering.
    """
    store = active_memory()
    began = datetime.now()

    def say(text):
        chat.write(paint(text, Colors.DREAM))

    say("\n" + "-" * 60)
    say(f"  ASLEEP  {began.strftime('%H:%M')}")
    say("-" * 60)

    # The day being slept on, copied now: merging and thinning below may
    # remove some of these lines before the diary is written.
    day = [dict(m) for m in store.memories if m["id"] > store.filed_at]
    log = [f"- sampling: {DREAM_SAMPLING}", "- dream frame: sleep_voice",
           f"- memories: {store.count()}, new since last full sleep: {len(day)}"]
    stories, woken = [], False
    for night_step in range(1, DREAM_CYCLES + 1):
        if chat.has_input or chat.typing:
            woken = True
            break
        story = dreams.dream(system_prompt=sleep_voice(), sampling=DREAM_SAMPLING)
        if was_interrupted(story):
            woken = True
            break
        if model_unreachable(story):
            # No model, no dreams. End the night unfinished, so it is picked
            # up again once the model is back, rather than logging eight
            # dreams that did not come.
            offline_notice(chat)
            woken = True
            break
        if story.startswith("NOTFOUND:"):
            # Say so. A dream that came back empty used to print as a blank
            # line, and eight of those in a row looked like she had hung.
            say(f"\n  (a dream that did not come: {story[10:].strip()})")
            log.append(f"- dream {night_step}: did not come ({story[10:].strip()})")
        else:
            say("\n  " + plain(story))
            stories.append(story)
            log.append(f"- dream {night_step} from {_dream_sources(store)}")
            log.append("  > " + _one_line(story))
        if chat.has_input or chat.typing:
            woken = True
            break
        # Her founding memories are never merged: a merge renumbers what comes
        # out, and core_memories() goes by number.
        tidied = dreams.tidy_memories(system_prompt=EXTRACTOR, protect_first=CORE_MEMORIES)
        if tidied.startswith("merged"):
            if SHOW_TOOLS == "all":
                show_merge(store, chat)
            else:
                say(f"  ~ {tidied}")
            log.append(f"- {tidied}")
        time.sleep(BREATH_SECONDS / 2)

    # Past the ceiling, the lightest memories go: what nothing has recalled
    # and no night has lifted. Never a diary entry, never her founding
    # memories, and a lesson only once a subject note has taken it in. This
    # is sleep's job too (invariant 3).
    thinned = store.thin(MAX_MEMORIES, protect_first=CORE_MEMORIES)
    if thinned:
        say(f"  ~ let {thinned} of the lightest memory/memories go")
        log.append(f"- let {thinned} of the lightest memory/memories go")
    # Questions of hers that are settled, answered or given up on. What they
    # actually told her is kept as a memory, not here.
    forgotten = store.prune_asks()
    if forgotten:
        log.append(f"- forgot {forgotten} settled question(s) she had for them")

    store.wake_cycles = 0
    # A new waking stretch: she may look back over her memories once again,
    # and test something she believes once again.
    global _wondered_since_sleep, _challenged_since_sleep
    _wondered_since_sleep = False
    _challenged_since_sleep = False
    # Everything up to here has been slept on, unless she was woken part way:
    # then the night is unfinished and the next sleep picks it up. Until
    # something new happens there is nothing to file, so she does not need
    # to sleep again.
    if not woken:
        # The order is the whole of it, for people and subjects alike: notice
        # or sort what is new, fold two names together if they are the same
        # thing, and only then write up whatever moved - a note cannot be
        # rewritten from what is not yet filed under it, and tidying after
        # writing would leave the folded note stale for a night.
        #
        # Checked between steps, because only the dream loop used to look:
        # typing during the bookkeeping cut each model call short, the steps
        # carried on as though they had answers, and the night was then
        # filed as finished. Every step here is safe to run again after an
        # interrupted night except the diary, which is why it comes last.
        steps = (lambda: notice_person_facts(chat),
                 lambda: sort_person_facts(chat),
                 lambda: tidy_person_topics(chat),
                 lambda: write_person_topics(chat),
                 lambda: sort_lessons(chat),
                 lambda: tidy_subjects(chat),
                 lambda: write_subject_notes(chat),
                 lambda: revisit_unsettled(chat),
                 lambda: describe_valence(store),
                 # Written before filed_at moves, so the entry counts as
                 # already slept on and does not by itself make her want to
                 # sleep again.
                 lambda: write_diary(day, began, chat))
        for step in steps:
            if chat.has_input or chat.typing:
                woken = True
                break
            result = step()
            log.append(f"- {result}")
            if result == DIARY_INTERRUPTED:
                # The last step, so no check comes after it. Asked of the
                # call itself rather than of the keyboard: typing that starts
                # a moment after a finished diary must not file it twice.
                woken = True
    if not woken:
        # Only a night she slept through forgets anything or counts as filed.
        # Being woken, or /goSleep twice in a minute, must not age her memory
        # twice over.
        log.append(f"- {store.decay()}")
        store.filed_at = store.newest_id()
    store.save()

    if woken:
        say("\n  (woken)")
    say("\n" + "-" * 60)
    say(f"  AWAKE   {datetime.now().strftime('%H:%M')}  {memory.memory_count()}")
    say("-" * 60 + "\n")
    if woken:
        log.append("- woken before the night was over")
    else:
        log.append(f"- {wonder_after(stories, chat)}")
    store.log_night(f"## Night of {began.strftime('%Y-%m-%d %H:%M')} - {datetime.now().strftime('%H:%M')}\n"
                    + "\n".join(log))
    chat.reprompt()


# =============================================================================
# Talking
# =============================================================================

def _gather(said: str) -> str:
    """Tool phase of a reply: recall or look up what the answer needs, and
    come back with notes for herself rather than the answer."""
    return run_agent(
        recent_block()
        + f"{talking_to_you()} just said:\n{said}\n\n"
        "Before you answer, check anything you need: your memory, or a lookup if it is "
        "about the world. Then put in final_answer a few short notes for yourself about "
        "what matters for your reply. Not the reply itself. If there is nothing to check, "
        "final_answer is just: nothing to check.",
        persona_prompt=grounded_voice(said), allowed_tools=AWAKE,
        max_steps=REPLY_STEPS, max_tokens=REPLY_TOKENS,
        temperature=CHARACTER_TEMPERATURE, verbose=False, workspace=WORKSPACE)


def held_block(held) -> str:
    """The question she is carrying, offered to the prompt rather than
    appended to her reply.

    Woven in, not bolted on: a question printed after her answer reads like a
    form. Woven in it may also not come out as a question at all, which is
    why offering is not the same as asking - see hear_answer and unask.
    """
    if not held:
        return ""
    origin = held.get("origin") or ""
    return ("Something you have been wanting to ask them, when the moment is right:\n"
            f"{held['question']}\n"
            + (f"(it came out of: {origin})\n" if origin else "")
            + "If what they just said opens the door to it, work it into what you say, in "
            "your own words, the way it would come up in conversation. If it does not fit, "
            "leave it for another time and do not mention it at all.\n\n")


def _speak(said: str, notes: str, held=None) -> str:
    """Speech phase: the reply itself, as plain prose."""
    noted = ""
    if notes and not gave_no_answer(notes) and "nothing to check" not in notes.lower():
        noted = f"What you just checked, for yourself:\n{notes}\n\n"
    return ask_model(
        recent_block() + noted + held_block(held)
        + f"{talking_to_you()} just said:\n{said}\n\nSay your reply now, plainly, in your own "
        "words. Only your own turn: no name in front of it, and do not write their next line.",
        grounded_voice(said), max_tokens=REPLY_TOKENS, temperature=CHARACTER_TEMPERATURE, verbose=False)


# Replies of theirs since she last put a question of her own. Starts ready, so
# the first occasion counts.
_replies_since_ask = ASK_GAP


def ask_to_raise(store, about: str):
    """A question she is holding that what was just said opens the door to,
    or None.

    The occasion is the subject arriving, not time passing. That is how a
    held question works for people: you do not raise it because it has been
    long enough, you raise it because the conversation got there, and then it
    lands in context instead of as an interview question.
    """
    if _replies_since_ask < ASK_GAP or store.asked_ask() is not None:
        return None
    wanted = _words(about)
    if not wanted:
        return None
    # The same threshold recall uses: a short line has two or three words
    # left after the stop words and rarely stems to more than one match.
    needed = 1 if len(wanted) <= 3 else 2
    best, best_score = None, 0
    for ask in store.waiting_asks():
        score = len(wanted & _words(ask["question"] + " " + (ask.get("origin") or "")))
        if score >= needed and score > best_score:
            best, best_score = ask, score
    return best


def hear_answer(ask, said: str, store, chat) -> bool:
    """They have said something since she offered a question. Did it answer
    it, and what does she know now?

    One model call, on an event that happens rarely, and it is allowed to say
    no. A question woven into a reply often does not come back out as a
    question, and they may simply have moved on - presuming an answer would
    file something she was never told, at the heaviest weight she has, with
    the longest floor. So the call can decline, and then the question goes
    back to waiting for a better occasion.

    What survives is a #person memory: the one kind of thing no search and no
    amount of thinking could ever have recovered.
    """
    told = ask_model(
        f"You asked {speaker()}: {ask['question']}\n\n"
        f"They then said:\n{said}\n\n"
        "Did that answer your question? If it did, write one sentence of what you now know "
        f"about {speaker()}, as a thing you know about them - no stronger than they put it: "
        "if they said they like something, they like it, they are not passionate about it. "
        "Just that one sentence, nothing else.\n"
        "If they did not really answer it, or were talking about something else, reply with "
        "exactly: NOTHING",
        grounded_voice(ask["question"]), max_tokens=REPLY_TOKENS,
        temperature=CHARACTER_TEMPERATURE, verbose=False)
    told = _one_line(told or "")
    if (not told or model_unreachable(told) or told.startswith("NOTFOUND:")
            or gave_no_answer(told) or told.upper().strip(" .!\"'") == "NOTHING"):
        left = store.unask(ask)
        if SHOW_TOOLS == "all":
            chat.write(paint(f"  ~ (no answer to that one yet: {left})", Colors.DIM))
        return False
    store.mark_answered(ask, said)
    # The question goes in with it: it says what the fact is about, which is
    # what every retrieval path here matches on. Their answer goes in too, in
    # their words: the first line is her reading of it, and this is the only
    # copy of what was actually said that does not fade.
    store.add_memory(f"{told[:400]}\nI asked {speaker()}: {ask['question']}\n"
                     f"They said: \"{_one_line(said)[:240]}\"",
                     [LESSON_TAG, PERSON_TAG, person_slug(speaker())])
    if SHOW_TOOLS == "all":
        chat.write(paint(f"  ~ so that is something I know about them now: {told[:160]}", Colors.DIM))
    return True


# How many things she has said on her own since you last said something.
_said_unanswered = 0


def speak_up(thought: str, got_to: str, chat) -> bool:
    """After a thought moved on, she may say something to you out loud,
    without being asked: tell you what she worked out, or ask you about it.
    This is what lets her carry a conversation on her own for a few turns
    instead of only ever answering. Returns True when she said something.

    Capped by MAX_UNANSWERED, and never while you are typing: conversation
    still preempts (invariant 5), she just does not have to wait for it."""
    global _said_unanswered
    # Why she stayed quiet, for a caller that must tell "she chose not to"
    # from "she could not" (an offline model, someone typing). Only the
    # first is an answer; tell_change_of_mind keeps the second for later.
    speak_up.declined = False
    if _said_unanswered >= MAX_UNANSWERED or chat.has_input or chat.typing:
        return False

    said_before = ""
    if _said_unanswered:
        said_before = ("You have already said something to them on your own and they "
                       "have not answered yet. Do not repeat yourself.\n\n")
    answer = ask_model(
        recent_block() + said_before
        + f"You were just thinking, on your own, about:\n{thought}\n\n"
        f"Where you got to:\n{got_to}\n\n"
        "The other person is in the room with you but has not said anything. "
        "If you would like to tell them where you got to, say it now, plainly and briefly, "
        "in your own words. Offer it rather than report it: say what you make of it and "
        "leave room for what they make of it, since they may well have seen more of this "
        "than you have.\n"
        "If you would rather keep it to yourself, reply with exactly: NOTHING",
        grounded_voice(thought), max_tokens=WONDER_TOKENS, temperature=CHARACTER_TEMPERATURE, verbose=False)

    # You started talking while she was making up her mind: you win.
    if chat.has_input or chat.typing:
        return False
    answer = (answer or "").strip()
    if answer.upper().strip(" .!\"'") == "NOTHING":
        speak_up.declined = True        # her choice, not a failure
        return False
    if not answer or model_unreachable(answer) or answer.startswith("NOTFOUND:"):
        return False
    # Her own turn only. Before the repeat check below, or an echoed prompt
    # makes two answers look like two different things.
    answer = _own_words(answer)
    if not answer:
        return False

    # Not the same thing again. She told Peter "did we really meet at the
    # university bookstore..." four times in ten minutes.
    if any(same_thing(answer, line[len("Lisa: "):]) for line in RECENT if line.startswith("Lisa: ")):
        speak_up.declined = True        # already said, which counts as said
        return False

    chat.write(f"\nLisa: {plain(answer)}\n")
    active_memory().add_memory(f"I said: {answer[:300]}", ["conversation"], weight=HER_LINE_WEIGHT)
    RECENT.append(f"Lisa: {answer[:300]}")
    _said_unanswered += 1
    return True


speak_up.declined = False


# A model shown the transcript sometimes carries on writing it, other speaker
# included. Everything from the first line in someone else's voice is cut.
OTHER_SPEAKER = re.compile(r"\n\s*[^\n:]{1,40}:\s")

# "Lisa:" in front of her own line, however many times a model writes one.
# Seen doubled - "Lisa: Lisa: Sounds exciting" - because the cleanup stripped
# one and chat.write puts another in front at the print.
OWN_NAME = re.compile(r"^\s*(?:Lisa\s*:\s*)+", re.IGNORECASE)

# The prompt frame, coming back out inside her answer.
#
# _speak and continue_talking both end with the frame and then an instruction
# line, and a model that reads the prompt as a document to continue writes
# that tail out again and answers a second time. What reached the screen was
# her reply, then "Peter, who is talking to you, just said: ...", then "Say
# your reply now", then the same reply again.
#
# Matched on the frame's own words rather than left to OTHER_SPEAKER. That
# pattern does catch "Peter, who is talking to you, just said:" - but with 39
# of its 40 allowed characters, so any name longer than Peter would slip past
# it and the cut would silently stop working.
ECHOED_FRAME = re.compile(
    r"^[\s*_>]*(?:.{0,80}\bjust said\s*:|Say your reply now\b|"
    r"Carry on from what you said last\b|They have gone quiet\b)",
    re.IGNORECASE | re.MULTILINE)


def _own_words(answer: str) -> str:
    """Just her line: no "Lisa:" in front of it however often the model put
    one there, nothing put in the other person's mouth after it, and nothing
    from the point where it started writing out its own prompt again.

    An answer that starts with the frame is nothing but the echo - she said
    no words of her own before it - so it comes back empty and the caller
    falls back to "I lost the thread of that", which is a recoverable thing
    to say. Printing the prompt instead is the failure this whole function
    exists to stop.
    """
    answer = OWN_NAME.sub("", answer.strip())
    cut = len(answer)
    frame = ECHOED_FRAME.search(answer)
    if frame:
        cut = frame.start()
    other = OTHER_SPEAKER.search(answer)
    if other:
        cut = min(cut, other.start())
    return answer[:cut].strip()


def continue_talking(chat) -> str:
    """Stay-awake mode: carry the conversation on from where it stopped, the
    way someone does when the other person goes quiet but is still there.
    The next part of what she was telling, a thought it led to, or a question
    back. First she may think about the conversation and look something up,
    then she says it in plain prose - the same two phases as a reply.

    Returns said / stopped / offline, or why she said nothing."""
    global _said_unanswered, _replies_since_ask
    if not RECENT:
        return "nothing said yet to carry on from"
    if _said_unanswered >= MAX_UNANSWERED_AWAKE:
        return "said enough, waiting for you"
    if chat.has_input or chat.typing:
        return "stopped"

    # What to ground her in: what she said last, else the last thing said.
    mine = [line[len("Lisa: "):] for line in RECENT if line.startswith("Lisa: ")]
    about = mine[-1] if mine else RECENT[-1]
    quiet = ("They have gone quiet for a moment, but they are still with you and "
             "listening.\n\n")

    LOOKUPS.clear()
    active_memory().activity = "conversation"
    notes = run_agent(
        recent_block() + quiet
        + "Before you carry on, think about where this conversation is going. Check your "
        "memory, or look something up if it is about the world. Then put in final_answer a "
        "few short notes for yourself about what to say next. Not what you will say itself. "
        "If there is nothing to check, final_answer is just: nothing to check.",
        persona_prompt=grounded_voice(about), allowed_tools=AWAKE,
        max_steps=REPLY_STEPS, max_tokens=REPLY_TOKENS,
        temperature=CHARACTER_TEMPERATURE,
        should_stop=lambda: chat.has_input or chat.typing,
        verbose=False, workspace=WORKSPACE)
    if was_interrupted(notes) or chat.has_input or chat.typing:
        return "stopped"
    if model_unreachable(notes):
        return "offline"

    noted = ""
    if notes and not gave_no_answer(notes) and "nothing to check" not in notes.lower():
        noted = f"What you just thought through, for yourself:\n{notes}\n\n"
    # Carrying the conversation is the natural moment for one she has been
    # holding: "I have been meaning to ask you" is exactly this.
    held = ask_to_raise(active_memory(), about)
    answer = ask_model(
        recent_block() + noted + quiet + held_block(held)
        + "Carry on from what you said last: the next part of what you were telling, a "
        "thought it led you to, or a question back to them. Do not repeat what you already "
        "said. Say it now, plainly, in a few sentences, in your own words.",
        grounded_voice(about), max_tokens=REPLY_TOKENS,
        temperature=CHARACTER_TEMPERATURE, verbose=False)

    if chat.has_input or chat.typing:
        return "stopped"          # you started talking while she was at it
    answer = (answer or "").strip()
    if model_unreachable(answer):
        return "offline"
    if not answer or answer.startswith("NOTFOUND:") or gave_no_answer(answer):
        return "nothing came"
    answer = _own_words(answer)
    if not answer:
        return "nothing came"
    if any(same_thing(answer, line) for line in mine):
        return "would only repeat herself"

    chat.write(f"\nLisa: {plain(answer)}\n")
    if held:
        active_memory().mark_asked(held)
        _replies_since_ask = 0
    active_memory().add_memory(*with_reading(f"I said: {answer[:300]}", ["conversation"]),
                               weight=HER_LINE_WEIGHT)
    RECENT.append(f"Lisa: {answer[:300]}")
    _said_unanswered += 1
    chat.reprompt()
    return "said"


def reply_to(said: str, chat) -> bool:
    """Answer, then keep the exchange. Returns False when you started typing
    again before she finished; nothing was said then, and the caller folds
    this line into the next reply."""
    global _said_unanswered, _wondered_since_sleep, _replies_since_ask
    # You spoke, so she may speak up on her own again later.
    _said_unanswered = 0
    # And what you said is new to think about: let her mind wander again once
    # you go quiet, instead of idling until she is tired. Without this, after
    # she had wondered once in a waking stretch, a conversation left her
    # silent for up to WAKE_CYCLES x IDLE_SECONDS.
    _wondered_since_sleep = False
    LOOKUPS.clear()
    store = active_memory()
    store.activity = "conversation"

    # She put a question to them last time round. What they just said is the
    # only chance it has of being answered, so settle that first: a memory
    # filed now is in her store for this very reply.
    pending = store.asked_ask()
    if pending:
        hear_answer(pending, said, store, chat)

    # And one she is holding may fit what they just said. At most one, never
    # two replies in a row, and only when the subject is already live.
    held = ask_to_raise(store, said)

    notes = ""
    if PLAIN_SPEECH:
        notes = _gather(said)
        if was_interrupted(notes):
            return False
        answer = notes if model_unreachable(notes) else _speak(said, notes, held)
    else:
        answer = run_agent(
            recent_block() + held_block(held) + said, persona_prompt=grounded_voice(said),
            allowed_tools=AWAKE, max_steps=REPLY_STEPS, max_tokens=REPLY_TOKENS,
            temperature=CHARACTER_TEMPERATURE, verbose=False, workspace=WORKSPACE)
        if gave_no_answer(answer) and not was_interrupted(answer):
            # Ran out of tool steps with nothing said. Somebody is waiting.
            answer = _speak(said, "", held)
    if was_interrupted(answer):
        return False
    if model_unreachable(answer) or (PLAIN_SPEECH and model_unreachable(notes)):
        # Not her losing the thread: there is nobody home. Said as the
        # program, not as Lisa, and nothing is stored as if she answered.
        offline_notice(chat, force=True)
        chat.reprompt()
        return True
    if gave_no_answer(answer) or answer.startswith("NOTFOUND:"):
        answer = "I lost the thread of that. Say it again?"

    # Her turn only. Cleaned here rather than at the print, because the stored
    # copy is the expensive half: an echoed prompt goes into RECENT and comes
    # back in the next prompt as an example of how she talks, which makes the
    # next echo likelier, and seed_recent() reads it again after a restart.
    overran = answer.strip()
    answer = _own_words(answer) or "I lost the thread of that. Say it again?"
    cut = len(overran) - len(answer)
    if SHOW_TOOLS == "all" and cut > 40:
        # Said out loud. A silent cut looks fine on screen and tells you
        # nothing about how often the model is overrunning its turn.
        chat.write(paint(f"  ~ (cut {cut} characters she wrote past her own turn)",
                         Colors.DIM))

    chat.write(f"\nLisa: {plain(answer)}\n")
    store.add_memory(f"{speaker()} said: {said}", ["conversation"])
    store.add_memory(*with_reading(f"I said: {answer[:300]}", ["conversation"]),
                     weight=HER_LINE_WEIGHT)
    RECENT.append(f"{SPEAKER or 'Them'}: {said}")
    RECENT.append(f"Lisa: {answer[:300]}")
    if held:
        # Offered, which is not the same as asked: the reply may not have
        # come out as a question at all. Their next line decides, and if it
        # settles nothing the question goes back to waiting.
        store.mark_asked(held)
        _replies_since_ask = 0
    else:
        _replies_since_ask += 1
    chat.reprompt()
    return True


# =============================================================================
# Putting something in her head from outside
#
# /goal and /mem write straight into her stores, decorated so that what she
# reads is identical to something she produced herself. She has no way to tell
# and nothing anywhere tells her: the id, timestamp and tags are generated the
# same way her own entries are, and `origin` - the one field that does say
# "injected" - never reaches the model. It exists in goals.md for you.
#
# This is a development instrument, not part of who she is. Watching a loop
# does not tell you what would break it; being able to drop one thought into
# the middle of it does. Keep what you injected in mind when you read a
# transcript afterwards, because by then it looks exactly like her own.
# =============================================================================

# A tag typed on the end of an injected memory: "/mem saw a heron #thinking".
TAG_WORD = re.compile(r"#([A-Za-z][\w-]{0,30})")

# An injected goal is backdated so next_goal() takes it on the next cycle.
# Without this it is the newest-touched goal and therefore the LAST one she
# would pick - with a full mind you would wait seven cycles to see any effect,
# which is no use at all for breaking a loop you are watching right now.
INJECT_BACKDATE = "1970-01-01T00:00:00"


def inject_goal(text: str, chat) -> None:
    """Put something on her mind as though she had thought of it."""
    text = _one_line(text)[:300]
    if len(text) < 4:
        chat.write(paint("  usage: /goal <what she should start wondering about>", Colors.DIM))
        return
    store = active_memory()
    goal = store.add_goal(text, origin="injected")
    goal["touched"] = INJECT_BACKDATE
    store.save()
    note = ""
    if unanswerable_about_self(text):
        # Her own filters would refuse this one. You are the operator, so it
        # goes in - but said out loud, because this is the exact shape of
        # question that produced the doubt spiral.
        note = "  (this is one she cannot settle - it may loop)"
    chat.write(paint(f"  injected goal, next up: {text}{note}", Colors.DIM))


def inject_ask(text: str, chat) -> None:
    """Hand her a question to hold for you, as though she had thought of it.
    The third of the injection instruments: /goal gives her something to work
    on, /mem something to have lived, /ask something to want to know from
    you. Useful for watching whether a held question ever finds its
    occasion, which is the part of this that depends on the conversation
    rather than on her."""
    text = _one_line(text)[:300]
    if len(text) < 4:
        chat.write(paint("  usage: /ask <what she should want to ask you>", Colors.DIM))
        return
    ask = active_memory().add_ask(text, origin="injected")
    chat.write(paint(f"  holding that for you ({ask['status']}): {text}", Colors.DIM))


def inject_memory(text: str, chat) -> None:
    """Put something in her memory as though she had lived it."""
    tags = TAG_WORD.findall(text)
    content = _one_line(TAG_WORD.sub("", text))[:800]
    if len(content) < 4:
        chat.write(paint("  usage: /mem <something she remembers> [#tag ...]", Colors.DIM))
        return
    m = active_memory().add_memory(content, tags)
    shown = " ".join("#" + t for t in tags) or "(no tags)"
    chat.write(paint(f"  injected memory [{m['id']}] {shown}: {content[:90]}", Colors.DIM))


def forget_thought(text: str, chat) -> None:
    """Take something off her mind and keep it off. The counterpart to /goal:
    /goal puts a thought in, /forget takes one out and stops the next wander
    setting it again from the same memories.

    Bare, it lists what is on her mind, numbered the way /mind numbers it, and
    a number takes that one whole. Picking which words of a question are the
    distinctive ones is the hard part of typing this while watching her, and
    the number makes it somebody else's problem. Words still work when what
    you want to stop is a shape of question rather than the one in front of
    you."""
    store = active_memory()
    # lisa_agent.py and memory.py have to be replaced together: the refusal
    # that makes /forget stick lives in add_goal, over there. Said plainly,
    # because the alternative is an AttributeError three lines down.
    if not hasattr(store, "forget_goal"):
        chat.write(paint("  /forget needs the memory.py that goes with this lisa_agent.py - "
                         "this store has no forget_goal, so the two are out of step", Colors.DIM))
        return
    text = _one_line(text)
    goals = store.open_goals()

    if not text:
        if not goals:
            chat.write(paint("  nothing on her mind to forget", Colors.DIM))
            return
        chat.write(paint("  on her mind now:\n"
                         + "\n".join(f"    [{i}] {g['content']}" for i, g in enumerate(goals)),
                         Colors.DIM))
        chat.write(paint("  /forget <number>, or /forget <a few words of it>", Colors.DIM))
        return

    if text.isdigit():
        try:
            text = goals[int(text)]["content"]
        except IndexError:
            chat.write(paint(f"  no goal [{text}] - there are {len(goals)}, "
                             "numbered from 0 (/forget on its own lists them)", Colors.DIM))
            return
    elif len(text) < 4:
        chat.write(paint("  usage: /forget <number> | <a few words of the thought>", Colors.DIM))
        return

    closed = store.forget_goal(text)
    # Out of the in-run list as well, or a goal closed mid-cycle could be
    # offered again before anything rereads goals.md.
    for g in closed:
        ASKED_LATELY.append(g["content"])
    store.save()
    if closed:
        chat.write(paint("  off her mind, and she will not take it up again:\n"
                         + "\n".join(f"    {g['content']}" for g in closed), Colors.DIM))
    else:
        chat.write(paint("  nothing on her mind matches that, but she will refuse it "
                         f"if it comes up: {text}", Colors.DIM))
    # What the refusal will actually compare against, said out loud. A /forget
    # given two common words catches far more than you meant, and the only
    # other sign of it is goal.refused_forgotten climbing in tally.md while
    # nothing new ever reaches her mind.
    words = store.forget_words(text)
    if words:
        chat.write(paint("  from now on she refuses questions mostly about: "
                         + ", ".join(words), Colors.DIM))


def handle_command(line: str, chat) -> bool:
    """Returns False when she should stop."""
    store = active_memory()
    command = line.lower().strip()

    # Taken from the line as typed, never from `command`: lowercasing the
    # text would hand her a memory in which nobody has a capital letter.
    if command.split(" ")[0] in ("/goal", "/injectgoal"):
        inject_goal(line.partition(" ")[2], chat)
        chat.reprompt()
        return True
    if command.split(" ")[0] in ("/mem", "/injectmem"):
        inject_memory(line.partition(" ")[2], chat)
        chat.reprompt()
        return True
    if command.split(" ")[0] in ("/ask", "/injectask"):
        inject_ask(line.partition(" ")[2], chat)
        chat.reprompt()
        return True
    if command.split(" ")[0] in ("/forget", "/unthink"):
        forget_thought(line.partition(" ")[2], chat)
        chat.reprompt()
        return True

    if command in ("/quit", "/exit"):
        chat.write("\nLisa: Goodbye.\n")
        return False
    if command == "/mind":
        chat.write("\n" + memory.goals_list() + "\n")
    elif command == "/memory":
        chat.write("\n" + memory.memory_count() + "\n")
    elif command == "/dreams":
        chat.write("\n" + memory.dreams_recent() + "\n")
    elif command.startswith("/tools"):
        global SHOW_TOOLS
        wanted = command.split()[1] if len(command.split()) > 1 else None
        SHOW_TOOLS = wanted if wanted in TOOL_MODES else \
            TOOL_MODES[(TOOL_MODES.index(SHOW_TOOLS) + 1) % len(TOOL_MODES)]
        chat.write(paint(f"\n  tool display: {SHOW_TOOLS}   (/tools all | outside | off)\n", Colors.DIM))
    elif command.startswith("/iam"):
        # Taken from the line as typed, not the lowercased command, so the
        # name keeps its capitals.
        global SPEAKER
        name = " ".join(line.split()[1:]).strip()[:40].replace(":", "")
        was_name, was = speaker(), person_slug(speaker())
        SPEAKER = name or None
        now = person_slug(speaker())
        if now != was:
            # Anything they told her before she knew their name is still
            # theirs. Retag it, and blank the note it was filed under so the
            # next night writes a fresh one against the name.
            orphans = [m["id"] for m in store.memories
                       if PERSON_TAG in m["tags"] and was in m["tags"]]
            if orphans:
                store.retag(orphans, add=[now], remove=[was])
                # The notes were written under the placeholder. Drop them; the
                # next night writes them again under the name, from the same
                # facts, so nothing is lost by throwing the view away.
                store.forget_person(was_name)
                chat.write(paint(f"  took {len(orphans)} thing(s) already told me as "
                                 f"{speaker()}'s", Colors.DIM))
        if SPEAKER:
            chat.write(paint(f"\n  talking to: {SPEAKER}\n", Colors.DIM))
        else:
            chat.write(paint("\n  talking to: someone she does not know (/iam <name>)\n", Colors.DIM))
    elif command == "/people":
        lines = []
        for person in store.people_known():
            if not person["topics"]:
                continue
            lines.append(f"  {person['name']}")
            for t in sorted(person["topics"], key=lambda t: t["topic"]):
                lines.append(f"    {t['topic']}: {t['note']}")
        unfiled = [m for m in store.memories
                   if PERSON_TAG in m["tags"] and not topic_of(m)]
        if unfiled:
            lines.append(f"  ({len(unfiled)} thing(s) told me but not filed under a "
                         "topic yet; that happens when she sleeps)")
        chat.write("\n" + ("\n".join(lines)
                           or "  nobody I know well enough to say anything about yet") + "\n")
    elif command == "/asks":
        lines = []
        pending = store.asked_ask()
        if pending:
            lines.append(f"  put to them, no answer yet: {pending['question']}")
        lines += [f"  waiting for the subject to come up: {a['question']}"
                  for a in store.waiting_asks()]
        chat.write("\n" + ("\n".join(lines) or "  nothing I need to ask them") + "\n")
    elif command == "/subjects":
        pull = valence(store)
        known = sorted(store.subjects_known(),
                       key=lambda s: -pull.get(s["subject"], {}).get("pull", 0))
        lines = []
        for s in known:
            d = pull.get(s["subject"], {})
            lines.append(f"  {s['subject']}  (pull {d.get('pull', 0)}: curiosity "
                         f"{d.get('curiosity', 0)}, growth {d.get('growth', 0)}, "
                         f"{d.get('familiarity', 0)} conclusion(s))\n    {s['note']}")
        waiting = [m for m in store.memories
                   if kind_of(m) == "lesson" and SORTED_TAG not in m["tags"]
                   and not subjects_of(m)]
        if waiting:
            lines.append(f"  ({len(waiting)} conclusion(s) not filed under a subject yet; "
                         "that happens when she sleeps)")
        tally = store.tallies()
        if tally.get("subject.changed_mind"):
            lines.append(f"  (changed her mind {tally['subject.changed_mind']} time(s) so far)")
        chat.write("\n" + ("\n".join(lines) or "  no subject worked out well enough yet") + "\n")
    elif command == "/stayawake":
        # One global line covers /gosleep and /next below as well.
        global STAY_AWAKE, _said_unanswered
        STAY_AWAKE = True
        # You are here and asked her to talk, so whatever she already said
        # unanswered does not count against her any more.
        _said_unanswered = 0
        chat.write(paint("\n  staying awake: she keeps the conversation going and does not "
                         "sleep until /goSleep, however long you go quiet\n", Colors.DIM))
    elif command == "/gosleep":
        global _last_input
        STAY_AWAKE = False
        store.wake_cycles = WAKE_CYCLES       # the main loop sleeps on its next pass
        store.save()
        # Asking for it skips the grace as well, or typing the command would
        # itself hold the night off for QUIET_BEFORE_SLEEP.
        _last_input = 0.0
        chat.write(paint("\n  going to sleep (if nothing new happened since she last slept, "
                         "she just rests and carries on)\n", Colors.DIM))
    elif command == "/next":
        if STAY_AWAKE:
            chat.write("\n  staying up with you (/goSleep to let me sleep)\n")
        else:
            left = max(0, WAKE_CYCLES - store.wake_cycles)
            if left:
                chat.write(f"\n  {left} more cycle(s) of my own before I get sleepy\n"
                           "  (anything you type starts the ten again)\n")
            else:
                quiet = max(0.0, QUIET_BEFORE_SLEEP - alone_for())
                chat.write("\n  my day is done; sleeping as soon as you have been "
                           f"quiet {quiet:.0f}s more\n")
    else:
        chat.write("\n  /mind  /memory  /dreams  /asks  /people  /subjects  /next  /tools\n"
                   "  /iam <name>  /quit\n"
                   "  /asks          questions she is holding for you\n"
                   "  /people        what she knows about the people she talks to\n"
                   "  /subjects      what she has come to understand, subject by subject\n"
                   "  /stayAwake     stay up and keep talking, no sleep until /goSleep\n"
                   "  /goSleep       end stay-awake and go to sleep now\n"
                   "  /goal <text>   put something on her mind, as if she thought of it\n"
                   "  /mem <text>    put something in her memory, as if she lived it\n"
                   "  /ask <text>    give her a question to hold for you\n"
                   "  /forget         list what is on her mind, numbered\n"
                   "  /forget <n|text> take one off her mind, for good\n")
    chat.reprompt()
    return True


# =============================================================================
# The loop
# =============================================================================

def main_loop(chat=None) -> None:
    chat = chat if chat is not None else ChatInput("You: ").start()
    store = active_memory()
    seed_recent()

    # Hand the toolkit this console. From here on its long calls stop the
    # moment you start typing, and their notices and progress marks go
    # through the same gate as everything else she says.
    set_console(takes_turn=lambda: chat.typing or chat.has_input,
                progress=lambda mark: chat.write_inline(mark),
                on_result=lambda name, args, result: show_tool_result(name, args, result, chat),
                # Toolkit notices are the program talking, not her: grey.
                write=lambda text: chat.write(paint(plain(text), Colors.DIM)))

    chat.write(f"[LISA] {memory.memory_count()}.")
    chat.write("       Talk to me, or leave me be and I'll think.")
    chat.write("       /mind  /memory  /dreams  /asks  /people  /subjects  /next  /tools  /iam <name>  /quit")
    chat.write("       /goal <text>  /mem <text>   put a thought or a memory in her head")
    chat.write("       /stayAwake  /goSleep         stay up and keep talking / sleep now")
    chat.write("       /ask <text>                   give her a question to hold for you")
    chat.write("       /forget [n|text]              list what is on her mind / forget one")
    if getattr(chat, "char_mode", True) is False:
        chat.write("       (no keystroke detection here - she may print while you type)")
    chat.write("")
    chat.reprompt()

    global _last_input, _wondered_since_sleep
    _last_input = time.time()
    last_cycle = 0.0
    unanswered = []   # lines she was interrupted before answering
    quiet_said = None  # stay-awake: the reason for staying quiet last shown
    while True:
        line = chat.poll()

        if line is not None:                      # invariant 5: you win
            # You are here, so sleepiness starts again from now and a long
            # conversation is never cut short by a night.
            _last_input = time.time()
            store.wake_cycles = 0
            if line.startswith("/"):
                # A mistyped or broken command must not be able to end a run
                # meant to last days. Printed rather than swallowed, which is
                # the choice check_invariants makes for the same reason: a
                # thing to see, not a reason to kill her. Only /quit stops
                # her, and only by returning False.
                try:
                    keep_going = handle_command(line, chat)
                except Exception as broke:
                    where = traceback.extract_tb(broke.__traceback__)[-1]
                    chat.write(paint(
                        f"  [COMMAND FAILED] {type(broke).__name__}: {broke}\n"
                        f"                   at {Path(where.filename).name}:{where.lineno}"
                        f"  {(where.line or '').strip()[:90]}", Colors.DIM))
                    active_memory().tick("command.failed")
                    chat.reprompt()
                    keep_going = True
                if not keep_going:
                    chat.stop()
                    return
            else:
                # Everything you typed that she has not answered yet, as one
                # turn: two quick lines get one reply that covers both.
                unanswered.append(line)
                while (more := chat.poll()) is not None and not more.startswith("/"):
                    unanswered.append(more)
                if reply_to("\n".join(unanswered), chat):
                    unanswered = []
                    # Give you a moment to answer before she drifts off into
                    # her own thoughts. Typing earlier still always wins.
                    last_cycle = time.time() + AFTER_REPLY_SECONDS - BREATH_SECONDS
                    time.sleep(POLL_SECONDS)
                    continue
            last_cycle = time.time()
            time.sleep(POLL_SECONDS)
            continue

        if chat.typing or (time.time() - last_cycle) < BREATH_SECONDS:
            time.sleep(POLL_SECONDS)
            continue

        if STAY_AWAKE:
            # Awake for company: no own goals, and the sleep cycle is halted -
            # wake_cycles does not count up here, so she does not nod off in
            # the middle of a long conversation. /goSleep ends it.
            result = continue_talking(chat)
            if result == "offline":
                offline_notice(chat)
                last_cycle = time.time() + OFFLINE_SECONDS - BREATH_SECONDS
            elif result == "said":
                back_online(chat)
                last_cycle = time.time() + CHAT_PAUSE_SECONDS - BREATH_SECONDS
            else:
                # Why she is quiet, said once rather than every IDLE_SECONDS.
                if SHOW_TOOLS == "all" and result not in ("stopped", quiet_said):
                    chat.write(paint(f"  ~ ({result})", Colors.DIM))
                quiet_said = result
                last_cycle = time.time() + IDLE_SECONDS - BREATH_SECONDS
                continue
            quiet_said = None
            continue

        if ready_to_sleep(store):
            # Something new to file, and at least two memories to dream from.
            # With fewer, a night is nothing but dreams that do not come.
            if store.newest_id() > store.filed_at and store.count() >= 2:
                sleep_cycles(chat)
            else:
                # Tired, but nothing has happened since she last slept, so
                # there is nothing to dream about. Sleeping anyway is what
                # made an idle Lisa dream in a loop over the same memories.
                # Back to zero, which is also what stops her deciding this
                # over and over: she owes another full day before she asks again.
                store.wake_cycles = 0
                store.save()
                # Tired without anything new to sleep on. Let her look back over
                # her memories again, otherwise one NOTHING keeps her silent
                # until someone types.
                _wondered_since_sleep = False
        else:
            outcome = wake_cycle(chat)
            if outcome == "offline":
                offline_notice(chat)
                last_cycle = time.time() + OFFLINE_SECONDS - BREATH_SECONDS
                continue
            if outcome not in ("stopped", "idle"):
                back_online(chat)
            if outcome != "stopped":
                # Idling counts too: with nothing on her mind she still gets
                # sleepy, rather than staying up for ever.
                store.wake_cycles += 1
                store.save()
            if outcome == "idle":
                # Sit for a while before checking again, rather than ticking
                # the counter every breath.
                last_cycle = time.time() + IDLE_SECONDS - BREATH_SECONDS
                continue
        last_cycle = time.time()


if __name__ == "__main__":
    ensure_utf8_console()
    enable_color()

    if "--residue" in sys.argv:
        DREAM_SAMPLING = "residue"
        print("[--residue] dreams draw mostly on the last day, some on a week ago.\n")

    if "--fast" in sys.argv:
        WAKE_CYCLES, DREAM_CYCLES, BREATH_SECONDS, IDLE_SECONDS, OFFLINE_SECONDS = 3, 3, 1, 3, 5
        print("[--fast] 3 wake cycles then 3 dream cycles. For watching the "
              "shape of it, not for living in.\n")

    chat = ChatInput("You: ").start()
    try:
        main_loop(chat)
    except KeyboardInterrupt:
        print("\n\nLisa: Goodbye.\n")
    finally:
        # Restores the terminal and leaves without waiting on the reader
        # thread, which is parked in a blocking read it cannot be woken from.
        chat.exit_now()
