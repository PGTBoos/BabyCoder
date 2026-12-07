"""
babycoder.agents

THE CAST: several named minds in one process, and the room they talk in.

The layer between memory.py and a driver. memory.py keeps one mind's files;
this says which mind is speaking, what it costs to speak, and where what was
said is written down. Nothing in Lisa's path changes: she never builds a Cast,
so none of this runs for her.

It deliberately does NOT talk to the model. It owns identity, folders, energy
and the room; the driver owns the turn and the model call. That way the whole
layer can be tested with no server running, which is most of what there is to
get wrong in it.

WHAT WAS ALREADY THERE, and is reused rather than rebuilt:

  Workspace(name)   gives an agent its own folders: sandbox_<name>,
                    .agent_state_<name>/memory, and <name>_thinking_guide.md
                    if one has been written for it.
  using(workspace)  binds them for a block. active_memory() keys on
                    ws().memory_path, so inside using(rosa.workspace) every
                    existing memory tool reads and writes Rosa's files with
                    no argument passed and no tool changed.
  run_agent(...)    already takes a workspace, and agent_room.py already
                    hands each role its own per turn.

So an agent is not a new kind of thing. It is a Workspace, a character, and
a purse.

WHAT IS NEW HERE:

  cast.md   the layer's own state: who is in the room, what each agent has
            spent, and how far through the room each has listened. Separate
            from each agent's state.md because that file belongs to memory.py
            and Lisa writes it too.
  room.md   append-only, what was said and by whom. Never rewritten, so the
            whole conversation stays readable afterwards. This is the only
            channel between agents, which is the point: an agent learns what
            another said by reading a file, exactly as it learns what the
            person said, so there is no second kind of knowing to maintain.

ENERGY, AND WHY IT IS SHAPED THIS WAY

Two agents that each reply because the other spoke do not stop. A flat budget
rations everything equally, but the thing that runs away is specifically
STARTING something, so that is what is charged for:

  replying when spoken to          cheap
  opening with someone who did
  not speak to you                dear, and dearer the more recently you
                                  last opened with that same one
  saying what was just said        charged double

The climb is what ends an exchange without a hard cap on its length: the first
few rounds are nearly free and the tenth is expensive, so a conversation that
is going somewhere pays the base rate and one that is grinding dies on its own.
Same instinct as ASK_PATIENCE: satiety rather than a wall.

The person never pays. A budget that can make her unresponsive to you is one
you would turn off within a week.

The number is kept away from the agents on purpose, like a memory's weight:
told it has three left, a model narrates being tired, and its own machinery
becomes its subject matter. The driver spends it; behaviour changes; nobody
is told why.
"""

import os
import re
from datetime import datetime

from .core import SCRIPT_DIR, ws
# _mostly_same rather than a second opinion about what "the same thing" means:
# it is the test /forget already uses, and two definitions of it would drift.
# forget_match is the public way to the same word set, which is what decides
# whether a line is long enough to be judged at all.
from .tools.memory import _mostly_same, active_memory, forget_match

# What an agent may spend between one sleep and the next. In model calls, since
# that is the real cost: a thought, a reply, a lookup are one each.
ENERGY_PER_WAKE = 40

# What things cost. Replying to the person is free; see the module docstring.
COST_PERSON = 0
COST_REPLY = 1
COST_THINK = 1
COST_RESEARCH = 2
COST_OPEN = 4

# Added to COST_OPEN for each recent opening with the SAME agent, so the
# fourth time you start something with Jim this evening costs four times what
# the first did.
OPEN_CLIMB = 3
# How many of an agent's own wake cycles an opening stays "recent" for. Counted
# in its cycles rather than in minutes, like everything else that paces it.
OPENS_WINDOW = 25
# Opens remembered per agent at all, so cast.md cannot grow without end.
OPENS_KEPT = 24

# Agent-to-agent lines allowed since the person last said anything, before
# the room is counted as tired and they go back to their own business.
#
# An explicit ceiling, for the reason agent_room.py gives for max_rounds: it
# beats a silent infinite loop. Needed on top of the climbing cost because a
# reply is cheap by design, and cheap times forty is still an evening of two
# agents talking across each other. Eight is four each.
EXCHANGE_PATIENCE = 8
# Added to a reply's cost for every this-many lines the exchange has already
# run. Satiety before the ceiling: the tenth reply in a row costs more than
# the first, so most exchanges run down before they are stopped.
REPLY_CLIMB_EVERY = 3

# What repeating yourself costs, as a multiplier.
REPEAT_SURCHARGE = 2
# How many of the room's last lines a new one is checked against.
REPEAT_LOOKBACK = 3
# Content words a line needs before it can be judged a repetition at all.
#
# Without this, "Odd how?" is charged as repeating the line it answers: its
# content words are {odd}, that word is in the line above, and the overlap is
# therefore 1.0 of a set of one. Every short reply would pay double, which is
# backwards - a two-word question is the opposite of grinding. Four is where a
# line has enough in it for "mostly the same words" to mean anything.
REPEAT_MIN_WORDS = 4

# Every agent-sourced memory carries this tag, from the first night.
#
# A full kind in memory.KINDS was left for later on purpose, but the tag costs
# nothing now and keeps the option open, which matters because of the shape of
# the bug it guards: an agent concludes something, it becomes another's memory,
# that one concludes from it, and it returns as a thing a person said. Then its
# own idea is sitting in its memory indistinguishable from a fact about the
# world. It is the same loop KINDS already breaks one level down, where a
# thought about a dream is barred from being dreamt about again.
#
# With the tag in the data from the start, adding the row later reclassifies
# everything already filed. Without it, the first weeks are unrecoverable.
TOLD_TAG = "told"

ROOM_HEADER = re.compile(r"^## (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) (\S+)\s*$")


def _now():
    return datetime.now().isoformat(timespec="seconds")


class Agent:
    """One named mind: its folders, its character, and what it has spent.

    Holds no memory of its own. The store is reached through active_memory()
    inside speaking(), so every existing tool works unchanged and there is
    only ever one store per folder.
    """

    def __init__(self, name, persona="", grant=None, read_roots=None, workspace=None):
        if not str(name).strip() or not str(name).replace("_", "").isalnum():
            raise ValueError(f"an agent's name has to be a plain word, not {name!r}: "
                             "it names folders and files on disk")
        self.name = str(name).strip()
        # Workspace, not a folder of its own: it already decides where an
        # agent's sandbox, state, memory and guide live, and read_roots
        # already express "may read that one's folder but not write it".
        self.workspace = workspace or _workspace_for(self.name, read_roots)
        self.persona = persona or _character_of(self.name)
        self.grant = grant
        self.in_room = False
        self.spent = 0
        # (partner name, the wake cycle it happened in), newest last.
        self.opens = []
        # How far through room.md this agent has listened: the index of the
        # next entry it has not heard. Persisted, so a restart does not make
        # it hear a whole evening again as though it had just been said.
        self.heard = 0
        # Turns taken in this run, for deciding who has waited longest.
        # Deliberately NOT persisted: it is a fairness counter within a run,
        # and carried across restarts it would let an agent added later hog
        # every turn until it caught up.
        self.turns = 0
        # Turns since this agent last slept, which is what sends it to sleep.
        # Counted in its own turns rather than in hours, like everything else
        # that paces it.
        self.turns_since_sleep = 0

    def __repr__(self):
        return f"<agent {self.name}{' in the room' if self.in_room else ''}>"

    def speaking(self):
        """Bind this agent's folders for a block.

            with rosa.speaking():
                remember("something")      # lands in Rosa's memories.md

        Every memory tool, and run_agent, already resolve through the current
        workspace, so nothing inside needs to know whose turn it is.
        """
        from .core import using
        return using(self.workspace)

    @property
    def store(self):
        """This agent's memory. Only valid where its workspace is bound, so
        reach for it inside speaking() rather than holding on to it."""
        with self.speaking():
            return active_memory()

    def wake_cycles(self):
        """How many cycles this agent has lived. Read from its own state.md,
        which the driver maintains, so nothing here has to count it twice."""
        return int(getattr(self.store, "wake_cycles", 0) or 0)

    # -- energy ---------------------------------------------------------------

    def left(self):
        return max(0, ENERGY_PER_WAKE - self.spent)

    def recent_opens(self, partner):
        """How many times this agent has lately started something with that
        one. Lately is counted in its own wake cycles."""
        since = self.wake_cycles() - OPENS_WINDOW
        return sum(1 for who, when in self.opens if who == partner and when >= since)

    def cost_to_open(self, partner):
        """What starting something with `partner` would cost right now."""
        return COST_OPEN + OPEN_CLIMB * self.recent_opens(partner)

    def can_afford(self, cost):
        return cost <= self.left()

    def spend(self, cost, what="", partner=None):
        """Take `cost` out of the purse. Returns True when it was paid.

        Tallied in the agent's own tally.md, so a budget that is too tight
        shows up as energy.exhausted climbing rather than as the agent being
        mysteriously quiet.
        """
        cost = max(0, int(cost))
        if cost > self.left():
            with self.speaking():
                active_memory().tick("energy.exhausted")
            return False
        self.spent += cost
        if cost:
            with self.speaking():
                mem = active_memory()
                mem.tick("energy.spent", cost)
                if what:
                    mem.tick(f"energy.spent.{what}")
        if partner:
            self.opens = (self.opens + [(partner, self.wake_cycles())])[-OPENS_KEPT:]
        return True

    def cycles_since_sleep(self):
        """Turns this agent has taken since it last slept."""
        return self.turns_since_sleep

    def slept(self):
        """A new day's allowance. Openings are not cleared: they age out on
        their own through OPENS_WINDOW, so leaving someone alone for a while
        is what makes starting something with them cheap again, rather than
        merely sleeping on it."""
        self.spent = 0
        self.turns_since_sleep = 0

    def took_turn(self):
        """One turn has passed for this agent. Advances its own wake_cycles in
        its state.md, which is where everything that paces it reads from -
        OPENS_WINDOW among them, so an opening ages out as the agent lives
        rather than as the clock runs."""
        self.turns += 1
        self.turns_since_sleep += 1
        with self.speaking():
            mem = active_memory()
            mem.wake_cycles += 1
            # save() rather than reaching for the private state writer: it is
            # the public way, and the five small markdown files it writes cost
            # nothing on a local run. Without saving here, a restart would read
            # a cycle count last written at the previous sleep, and every
            # remembered opening would look older than it is.
            mem.save()
        return self.turns

    # -- what another agent said ----------------------------------------------

    def hear(self, speaker, text):
        """File something another agent said, as one of this agent's memories.

        Filed the way a person's line is filed, because that is what makes the
        other agent a person it knows rather than a channel it reads: the
        existing #person pipeline then builds its own picture of them in
        people.md, from its own side of the conversation. Two agents that have
        talked for a week will have notes on each other that do not match, and
        that mismatch is the evidence they are two agents and not one wearing
        two names.

        TOLD_TAG marks it as hearsay for as long as it exists. See the comment
        on TOLD_TAG for the loop that guards against.
        """
        with self.speaking():
            return active_memory().add_memory(
                f"{speaker} said: {text}", ["conversation", "person", TOLD_TAG])


def _workspace_for(name, read_roots=None):
    from .core import Workspace
    return Workspace(name, read_roots)


def _character_of(name, folder=None):
    """An agent's character, from <name>_character.md beside the scripts.

    A file rather than a string in code, for the same reason her memories are
    files: who someone is should be editable without touching the program, and
    readable without running it. Missing is not an error - an agent with no
    character file is simply one nobody has written yet, and the driver can
    say so once rather than refusing to start.
    """
    path = os.path.join(folder or SCRIPT_DIR, f"{name}_character.md")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


class Room:
    """What was said, and by whom. Append-only markdown.

    Never rewritten, so the conversation stays readable however long it runs -
    the same choice merged.md and sleep_log.md make, and for the same reason:
    it is for you, not for them. What reaches an agent is not this file but
    the lines it has not heard yet, filed into its own memory by Agent.hear.
    """

    def __init__(self, path=None):
        self.path = path or os.path.join(SCRIPT_DIR, "room.md")

    def say(self, speaker, text):
        """Write one line into the room. Returns it as (when, speaker, text)."""
        text = " ".join(str(text).split())
        if not text:
            return None
        when = _now().replace("T", " ")
        new_file = not os.path.exists(self.path)
        with open(self.path, "a", encoding="utf-8") as f:
            if new_file:
                f.write("# The room\n\n"
                        "<!-- What was said, and by whom. Append only: nothing in here is ever "
                        "rewritten, so the whole conversation stays readable. Who is in the room, "
                        "and what each of them has spent, is in cast.md. An agent does not read "
                        "this file as its memory - it files what it has not heard yet into its "
                        "own memories.md, the same way it files what a person said. -->\n\n")
            # A body line that looks like a header would split the entry when
            # it is read back. Indent it one space, as memories.md does.
            body = re.sub(r"^## ", " ## ", text, flags=re.MULTILINE)
            f.write(f"## {when} {speaker}\n{body}\n\n")
        return (when, speaker, text)

    def entries(self):
        """Everything said, oldest first, as (when, speaker, text)."""
        out, current = [], None
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
        except OSError:
            return []
        # invariant: `current` is the entry every following body line belongs
        # to, so a line before the first header is dropped rather than guessed at
        for line in lines:
            header = ROOM_HEADER.match(line)
            if header:
                current = [header.group(1), header.group(2), []]
                out.append(current)
            elif current is not None:
                current[2].append(line)
        return [(when, who, "\n".join(body).strip()) for when, who, body in out]

    def since(self, heard, listener=None):
        """What has been said after the `heard`-th entry, as
        (index, when, speaker, text), skipping anything `listener` said itself.

        An index rather than a timestamp: two lines written in the same second
        are ordered by their position in the file and by nothing else, and a
        listener that compared times would hear one of them twice or neither.
        """
        fresh = []
        # invariant: entries are numbered by their position in the file, which
        # never changes because the file is only ever appended to
        for i, (when, who, text) in enumerate(self.entries()):
            if i < heard or (listener is not None and who == listener):
                continue
            fresh.append((i, when, who, text))
        return fresh

    def count(self):
        return len(self.entries())

    def repeats_recent(self, text, lookback=REPEAT_LOOKBACK):
        """True when `text` mostly says what the room has just been saying.

        The circling surcharge rests on this. Mechanical and free: the same
        word-overlap test /forget uses, with no model asked whether a
        conversation is going round in circles - which is a question a small
        model answers with whatever it said last time.

        A line with too little in it is never a repetition, however well it
        overlaps. See REPEAT_MIN_WORDS: short answers would otherwise all pay
        double, which would charge most for the briefest thing anyone says.
        """
        if len(forget_match(text)) < REPEAT_MIN_WORDS:
            return False
        # invariant: only the last `lookback` entries are examined, so the
        # check costs the same whether the room holds ten lines or ten thousand
        for _, _, said in self.entries()[-max(1, lookback):]:
            if _mostly_same(text, said):
                return True
        return False


class Cast:
    """The named agents in this process, and the layer's own state.

        cast = Cast("Rosa", "Jim", "Nico")
        cast["Rosa"].in_room = True

    Persisted to cast.md: who is in the room, and what each has spent. Kept
    out of each agent's state.md because that file belongs to memory.py, and
    Lisa writes it too.
    """

    def __init__(self, *names, folder=None, grant=None, read_roots=None):
        self.folder = folder or SCRIPT_DIR
        self.path = os.path.join(self.folder, "cast.md")
        self.room = Room(os.path.join(self.folder, "room.md"))
        self.agents = {}
        # How many agent-to-agent lines have been said since the person last
        # spoke. Not persisted: a restart is a natural break in a conversation,
        # and what each agent SPENT is persisted, so the brake is not lost.
        self.exchange = 0
        # invariant: a name already in self.agents is refused rather than
        # replaced, so two agents can never share one folder on disk
        for name in names:
            agent = Agent(name, grant=grant, read_roots=read_roots)
            if agent.name in self.agents:
                raise ValueError(f"two agents called {agent.name!r}: names are folders on disk")
            self.agents[agent.name] = agent
        self.load()

    def __getitem__(self, name):
        return self.agents[str(name)]

    def __contains__(self, name):
        return str(name) in self.agents

    def __iter__(self):
        return iter(self.agents.values())

    def __len__(self):
        return len(self.agents)

    def __repr__(self):
        return f"<cast of {len(self.agents)}: {', '.join(self.agents)}>"

    def names(self):
        return list(self.agents)

    def get(self, name):
        """The agent of that name, whatever case it was typed in, or None.
        Typed at a console, so Rosa and rosa are the same person."""
        wanted = str(name or "").strip().lower()
        return next((a for a in self.agents.values() if a.name.lower() == wanted), None)

    def room_is_tired(self):
        """True when they have been talking to each other long enough.

        What stops the ping-pong. Two agents that each reply because the other
        spoke do not stop on their own, and a prompt asking them to only speak
        when they have something to add is not a brake: a small model always
        has something to add. The person saying anything resets it, so you can
        always start them off again.
        """
        return self.exchange >= EXCHANGE_PATIENCE

    def in_room(self):
        """Everyone currently in the room, in the order they were named."""
        return [a for a in self.agents.values() if a.in_room]

    def others_in_room(self, agent):
        return [a for a in self.in_room() if a is not agent]

    def join(self, name):
        """Put an agent in the room. Returns it, or None if there is no such
        agent - a name typed at a console is as likely to be a typo as not."""
        agent = self.get(name)
        if agent is None:
            return None
        agent.in_room = True
        self.save()
        return agent

    def leave(self, name):
        """Take an agent out of the room. It carries on living: it keeps its
        memory, its goals and its energy, and simply hears nothing said in
        there until it is back."""
        agent = self.get(name)
        if agent is None:
            return None
        agent.in_room = False
        self.save()
        return agent

    # -- cast.md --------------------------------------------------------------

    def load(self):
        """Read back room membership and what each agent has spent.

        An agent in the file but not in this run's names is ignored rather
        than resurrected: who exists is decided by the command line, and a
        name left in cast.md from a previous evening should not quietly bring
        a mind back.
        """
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
        except OSError:
            return
        current = None
        # invariant: `current` is the agent each following field line belongs
        # to; fields before any "## name" heading are dropped
        for line in lines:
            if line.startswith("## "):
                current = self.get(line[3:].strip())
                continue
            if current is None or not line.startswith("- "):
                continue
            key, _, value = line[2:].partition(":")
            key, value = key.strip(), value.strip()
            if key == "in_room":
                current.in_room = value.lower() in ("yes", "true", "1")
            elif key == "spent":
                # The first number on the line, not the whole line: it is
                # written "5 of 40" so the file says something to a person
                # reading it, and int("5 of 40") raises. Parsed this way, a
                # hand-written bare "5" works too.
                found = re.match(r"\s*(\d+)", value)
                if found:
                    current.spent = int(found.group(1))
            elif key == "opens":
                current.opens = _read_opens(value)[-OPENS_KEPT:]
            elif key == "heard":
                found = re.match(r"\s*(\d+)", value)
                if found:
                    current.heard = int(found.group(1))

    def save(self):
        """Write room membership and spending to cast.md, atomically.

        Written then renamed, like every other file here, so a run that is
        interrupted mid-save cannot leave half a cast behind. 'heard' is in
        here rather than in room.md because it is one agent's bookmark in a
        file several of them read, and room.md is never rewritten."""
        out = ["# The cast\n",
               "<!-- Who is in the room, and what each of them has spent since last sleeping. "
               "The layer's own bookkeeping: each agent's own memory is in its "
               ".agent_state_<name>/memory folder, and what was said is in room.md. "
               "'opens' is who that agent has lately started something with, and in which of "
               "its wake cycles, which is what makes starting another one with the same agent "
               "cost more. Editing this by hand is fine; it is read at startup. -->\n"]
        # invariant: one section per agent, in the order they were named on
        # the command line, so the file reads the same way twice
        for agent in self.agents.values():
            out.append(f"## {agent.name}")
            out.append(f"- in_room: {'yes' if agent.in_room else 'no'}")
            out.append(f"- spent: {agent.spent} of {ENERGY_PER_WAKE}")
            out.append(f"- heard: {agent.heard} of the room")
            out.append("- opens: " + ", ".join(f"{who}@{when}" for who, when in agent.opens))
            out.append("")
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
        os.replace(tmp, self.path)

    # -- speaking -------------------------------------------------------------

    def say(self, agent, text, to=None, opening=False):
        """One agent says something in the room, if it can afford to.

        Returns (said, cost, why). `said` is the room entry or None. A refusal
        is not a failure: it is the budget doing its job, and the driver should
        move on to the next agent rather than retry.

        Costs, in order of what actually runs away:
          to the person            free
          replying to an agent     COST_REPLY
          opening with an agent    cost_to_open, which climbs per recent
                                   opening with that same one
          repeating the room       times REPEAT_SURCHARGE
        """
        agent = self.get(agent.name if isinstance(agent, Agent) else agent)
        if agent is None:
            return None, 0, "no such agent"
        text = " ".join(str(text).split())
        if not text:
            return None, 0, "nothing to say"

        partner = to.name if isinstance(to, Agent) else (to or None)
        if partner is None:
            cost, why = COST_PERSON, "to the person"
        elif opening:
            cost, why = agent.cost_to_open(partner), f"opening with {partner}"
            if agent.recent_opens(partner):
                why += f", {agent.recent_opens(partner)} lately"
        else:
            climb = self.exchange // REPLY_CLIMB_EVERY
            cost, why = COST_REPLY + climb, f"replying to {partner}"
            if climb:
                why += f", {self.exchange} lines into this"

        if cost and self.room.repeats_recent(text):
            cost *= REPEAT_SURCHARGE
            why += ", and says what was just said"
            agent_store_tick(agent, "speech.repeated")

        if not agent.spend(cost, "speech", partner=partner if opening else None):
            return None, cost, f"{why}, but only {agent.left()} left of {ENERGY_PER_WAKE}"
        # Talking to the person starts the count again: an exchange is tiring
        # because it is between the two of them with nobody else in it, and
        # you saying something is exactly what makes that no longer true.
        self.exchange = 0 if partner is None else self.exchange + 1
        said = self.room.say(agent.name, text)
        self.save()
        return said, cost, why

    def slept(self, agent=None):
        """A new allowance, for one agent or for all of them."""
        # invariant: a name that matches nobody is skipped, not raised: this
        # runs at the end of a night, where nothing should be able to fail
        for one in ([self.get(agent.name if isinstance(agent, Agent) else agent)]
                    if agent is not None else list(self.agents.values())):
            if one is not None:
                one.slept()
        self.save()


def agent_store_tick(agent, event, n=1):
    """Count something in an agent's own tally.md."""
    with agent.speaking():
        return active_memory().tick(event, n)


def _read_opens(value):
    """Parse "Jim@12, Nico@14" back into [(name, cycle)]. Anything that does
    not look like that is skipped rather than raised: cast.md is meant to be
    editable by hand, and a typo in it should cost one remembered opening, not
    the run."""
    out = []
    # invariant: every piece either parses into (name, cycle) or is dropped,
    # so a hand-edited line can never produce a half-read entry
    for piece in str(value).split(","):
        who, _, when = piece.strip().rpartition("@")
        if not who or not when.strip().isdigit():
            continue
        out.append((who.strip(), int(when.strip())))
    return out
