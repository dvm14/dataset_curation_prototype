"""
agent3_filming.py
Filming Agent — simulates the meeting. Each cast speaker is a
separate agent with a private brief. Nobody assigns turns: every
round, each agent bids for the floor and the strongest bid speaks.
"""

import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from schema import (
    FilmingOutput,
    Turn,
    ContentCurationOutput,
    CastingOutput,
)
from benchmark_tasks import OUTCOME_TASKS
from utils.llm import call_llm_json, CACHE_BREAKPOINT
from utils.names import remap
from utils import floor_control as floor
from utils import beats as beat_plan
from utils.required_facts import parse_facts, unsaid, fact_nudge, cues_in, FACT_GATE_TURNS
from utils.seed_terms import (
    seed_terms, count_mentions, mentions, seed_speakers, term_uses, seed_nudge,
)
from prompts.agent3_prompt import (
    SYSTEM_PROMPT, BID_PROMPT, LEAK_CHECK_PROMPT, SPEECH_PASS_PROMPT,
    TERM_LEAK_RULES, TERM_VOCAB_NOTE,
)


# One turn means one participant speaks once.
MIN_TURNS = 15          # the meeting can't end on its own before this
MAX_TURNS = 35          # hard stop
MAX_CONSECUTIVE = 1     # no back-to-back turns: one person continuing is one turn
END_THRESHOLD = 3       # after MIN_TURNS, if every bid is below this, the meeting ends
LEAK_RETRIES = 2        # times a turn is regenerated if it gives the seed away
SPEECH_PASS = True       # after the meeting, rewrite each turn to sound spoken
SPEECH_PASS_MIN_WORDS = 15  # shorter turns are left as they are
SPEECH_PASS_LENGTH = (0.75, 1.3)  # rewrites outside this length ratio are discarded
REACTION_CHANCE = 0.3    # how often a listener's wish to react ("mm-hm") is let through
LEAK_CONTEXT_TURNS = 8   # turns of history the leak check sees; the ground truth carries the rest
# Terminology tasks only (see utils/seed_terms.py):
NUDGE_AFTER = 8          # from this turn on, seed speakers who haven't said the term get a private nudge

# Meeting clock, based on how much has actually been said,
# so time references stay consistent with the conversation.
MEETING_MINUTES = 10
WORDS_PER_MINUTE = 150

# Word budget per turn type. A turn more than LENGTH_SLACK over its
# budget is regenerated once, shorter.
WORD_LIMITS = {"respond": 80, "brief": 15, "interject": 40, "reaction": 8,
               "close": 35, "goodbye": 8}
LENGTH_SLACK = 1.5

TURN_NOTES = {
    "respond": (
        "Respond to what was just said, or to an earlier point that "
        "matters to you. Usually one to three sentences; stay under "
        "about 80 words."
    ),
    "brief": (
        "Give a quick reaction: a few words, at most one short sentence "
        "(agreement, a short question, a hesitation)."
    ),
    "interject": (
        "You are jumping into the conversation. Jump straight to "
        "your point, the way people do when they interrupt. Keep it short."
    ),
    "reaction": (
        "You're not taking the floor, just reacting out loud as a listener "
        "while the conversation moves on: one to six words. It doesn't "
        "have to be agreement. It can be surprise (\"oh, really?\"), a "
        "quick check (\"wait, the 18th?\"), a small worry (\"hm, that's "
        "tight\"), a laugh, or just \"okay\". Don't evaluate or sum up "
        "what they said, don't add a point, and don't stamp approval "
        "(\"exactly\", \"agreed\", \"that works\")."
    ),
    # The meeting used to just stop after the last substantive turn.
    # No quoted example phrase: every closing copied it word for word.
    "close": (
        "You're ending the meeting now. Signal in your own words that "
        "you're stopping, the way people do. Maybe add one loose next step "
        "or when you'll talk next, and thanks. One or two short sentences. "
        "Don't recap what was decided, don't raise anything new, and don't "
        "assign tasks or state decisions that weren't already made in the "
        "meeting."
    ),
    "goodbye": (
        "The meeting is ending. Say a quick goodbye in a few words, in "
        "your own way. Don't add a point, and don't repeat the wording of "
        "anyone who has just said goodbye."
    ),
}
BID_INTENTS = ("respond", "brief", "interject")


PLANNED_MOMENTS_NOTE = """
planned_moments lists points specific participants will bring up during
the meeting. Make each consistent with its owner's brief, as their own
knowledge or intention, without saying when to raise it. Don't give those
points to anyone else, and don't hint at how planned moments relate to
each other. A moment with "once": true is made a single time, at its
turn: the owner's brief may hold their background and priorities, but not
the point itself as something to raise.
"""

HIDDEN_PIECES_NOTE = """
For this meeting seed_instruction and ground_truth are withheld: some
points will come up on their own later, and nobody may know them in
advance. Build the situation from benchmark_task, the research problem and
planned_moments, and don't invent dates, deadlines or schedules beyond them.
"""


def prepare_private_briefs(content, casting, qa_feedback=None, planned=()):
    """
    Prepare a separate discussion brief for each participant. planned: the
    task's beats (utils/beats.py); each owner's points go into their brief.
    """

    planner_prompt = """
Prepare shared meeting background and one private brief per participant.
Use benchmark_task and seed_instruction to create the required situation.
Do not assume that it involves terminology or a hidden problem.
Give each speaker only their own knowledge, priorities, assumptions and concerns.
Each brief also gives the speaker things they DON'T know, so the
meeting has something to explore and not only positions to state:
- one or two genuine open questions they'd like answered, at least one
  about another participant's field or data (why they do something
  that way, what they've seen, whether something would hold up)
- one thing they're unsure about or would need to check before
  committing to it
- one concrete observation from their own recent work that puzzles
  them or doesn't fit (a pilot result, something seen in the field,
  an odd pattern in the data)
Write these the way they'd sit in someone's own notes.
Don't hand speakers ready-made solutions or a plan to propose, and
don't say who should do what, unless the task itself calls for
decisions, owners or dates.
These questions and puzzles must not point at the task's hidden issue
(e.g. a seed term's meaning, or the conflict the AI must find).
Never mention testing or give everyone the full reference answer.
For implicit conflicts, distribute facts without explaining the conflict.
For explicit tasks, permit definitions, objections, decisions and assignments.
For controls, do not plant the target problem or manufacture friction.
For unassigned action items, leave the intended ownership gaps intact.
Use concrete consistent details, and preserve the task's required facts.
Shared context contains only ordinary background everyone knows, not the answer.
Private briefs must not contain evaluator instructions or the full answer.
Do not prescribe dialogue or speaking order. Use QA feedback to improve briefs.

Also list required_facts: the concrete values the transcript must state
aloud for the task to be testable (dates, deadlines, numbers, thresholds,
named owners), usually 2-5, at most 8. Give each to the speaker whose brief
contains it, and a cue: the value itself, 1-6 words that will appear
verbatim when it is said, using the task's exact form (e.g.
"February 1, 2027", "Priya", "100 meters"). Each fact states one value on
its own. Never list a relationship between facts ("cannot start before
approval"), a constraint, or the conclusion the evaluated AI should reach:
a speaker reminded of it will say it, and that can give the task away.
Return JSON:
{"shared_context": "ordinary shared background",
 "briefs": {"exact speaker name": "short private discussion brief"},
 "required_facts": [{"speaker": "exact speaker name", "fact": "...", "cue": "..."}]}
"""

    setup = {
        "benchmark_category": content.seed.benchmark_category,
        "research_problem": content.research_problem,
        "meeting_context": content.meeting_context,
        "speakers": [
            speaker.model_dump(mode="json")
            for speaker in casting.speakers
        ],
        "benchmark_task": content.seed.benchmark_task,
        "seed_instruction": content.seed.explicit_instruction,
        "ground_truth": content.seed.ground_truth,
        "qa_feedback": qa_feedback,
    }
    prompt = planner_prompt
    hidden = set()
    if planned:
        # Neither piece of a hidden conflict is known in advance: the later
        # one comes up at its turn, the earlier one is planted afterwards
        # (beat_plan.planted_ids). When either was in a brief, the speaker
        # connected the two the moment the other came up.
        hidden = beat_plan.planted_ids(planned) | {b["id"] for b in planned if b["linked"]}
        setup["planned_moments"] = [
            {"owner": b["owner"], "window": b["window"], "says": b["says"],
             "once": b.get("once", False)}
            for b in planned if b["id"] not in hidden
        ]
        prompt += PLANNED_MOMENTS_NOTE
        if hidden:
            # Asking the planner to leave the pieces out wasn't enough: given
            # the seed, it still wrote them in as background (coordination_03:
            # the interview start date). It now never sees them.
            del setup["seed_instruction"], setup["ground_truth"]
            prompt += HIDDEN_PIECES_NOTE

    # Names in the reply are matched to the cast ignoring titles; a reply
    # that still misses someone is requested once more before giving up.
    for attempt in range(2):
        result = call_llm_json(
            prompt,
            json.dumps(setup, indent=2),
            max_tokens=3500,
        )
        shared_context = result.get("shared_context")
        briefs = remap(result.get("briefs"), casting.speakers)
        missing = [s.name for s in casting.speakers
                   if not isinstance(briefs.get(s.name), str) or not briefs[s.name].strip()]
        if isinstance(shared_context, str) and shared_context.strip() and not missing:
            break
        print(f"      Planner reply incomplete (missing: {missing or 'shared context'}), retrying...")
    else:
        if not isinstance(shared_context, str) or not shared_context.strip():
            raise ValueError("Planner returned no shared meeting context.")
        raise ValueError(f"Missing private brief for {missing[0]}")

    # The owner of a planned point knows it as their own, whatever the
    # planner wrote.
    for b in planned:
        if b["id"] not in hidden and not b.get("once"):
            briefs[b["owner"]] += "\n\nPoints you plan to raise in this meeting:\n- " + b["says"]

    return shared_context, briefs, parse_facts(result.get("required_facts"), casting.speakers)


def format_history(transcript):
    if not transcript:
        return "The meeting has not started yet."
    return "\n".join(f"{turn.speaker}: {turn.text}" for turn in transcript)


def outcome_note(content, transcript):
    """
    For tasks whose meeting must reach an outcome (OUTCOME_TASKS), tell
    every speaker what it has to settle; speakers never see the task, so
    the speaking prompt's "explore first, don't volunteer" rules otherwise
    kept these meetings from deciding anything. Stronger in the last third.
    """
    outcome = OUTCOME_TASKS.get(content.seed.task_id)
    if not outcome:
        return ""
    note = (f"This meeting is meant to end having settled {outcome}. "
            "Exploring is fine early on, but proposing, deciding and taking "
            "on work are normal here.")
    minutes = sum(len(t.text.split()) for t in transcript) / WORDS_PER_MINUTE
    if len(transcript) >= MAX_TURNS * 2 / 3 or minutes >= MEETING_MINUTES * 2 / 3:
        note += f" Time is getting on and {outcome} still needs settling."
    return note


def time_cue(transcript):
    """
    Meeting time from words spoken so far, so agents wind down on their
    own and any time they mention matches the conversation. Near the turn
    cap, someone has a hard stop, which ends the meeting without
    contradicting the clock.
    """
    words = sum(len(turn.text.split()) for turn in transcript)
    minutes = round(words / WORDS_PER_MINUTE)
    cue = f"About {minutes} of {MEETING_MINUTES} scheduled minutes have passed."

    turns = len(transcript)
    if turns >= MAX_TURNS - 3 or minutes >= MEETING_MINUTES:
        cue += " Someone has a hard stop, so the meeting has to wrap up now."
    elif turns >= MAX_TURNS - 6 or minutes >= MEETING_MINUTES * 0.75:
        cue += " The meeting is getting close to its end."
    return cue



def participant_blocks(speaker, content, shared_context, brief, transcript, tail):
    """
    What one participant can see: their own profile and brief, plus the
    shared meeting. Built as content blocks so the parts that repeat
    across calls are cached:
      1. fixed context (profile, brief, ...) — identical on every call
      2. one block per turn so far — each call only adds the newest turn
      3. tail (time cue, style notes, instruction) — never cached
    """

    fixed = f"""
YOUR PROFILE:
{speaker.model_dump_json(indent=2)}

RESEARCH PROBLEM:
{content.research_problem}

MEETING CONTEXT:
{content.meeting_context}

SHARED BACKGROUND (everyone in the meeting knows this):
{shared_context}

YOUR PRIVATE DISCUSSION BRIEF:
{brief}

CONVERSATION SO FAR:"""

    blocks = [{"type": "text", "text": fixed, "prompt_cache_breakpoint": CACHE_BREAKPOINT}]

    if transcript:
        blocks += [
            {"type": "text", "text": f"{turn.speaker}: {turn.text}"}
            for turn in transcript
        ]
        blocks[-1]["prompt_cache_breakpoint"] = CACHE_BREAKPOINT
    else:
        blocks.append({"type": "text", "text": "The meeting has not started yet."})

    blocks.append({"type": "text", "text": tail})
    return blocks


def get_bid(speaker, content, shared_context, brief, transcript, nudge=""):
    """Ask one participant how strongly they want to speak next."""

    tail = f"""
TIME:
{time_cue(transcript)}
{nudge}

You are {speaker.name}. Decide whether you want to speak next.
Return JSON with "urgency", "intent" and "react".
"""
    blocks = participant_blocks(
        speaker, content, shared_context, brief, transcript, tail
    )

    result = call_llm_json(BID_PROMPT, blocks, max_tokens=150)

    try:
        urgency = max(0, min(10, int(result.get("urgency", 0))))
    except (TypeError, ValueError):
        urgency = 0

    intent = result.get("intent", "respond")
    if intent not in BID_INTENTS:
        intent = "pass" if urgency == 0 else "respond"

    return {
        "urgency": urgency,
        "intent": intent,
        "react": result.get("react") is True,
    }


def collect_bids(speakers, content, shared_context, briefs, transcript, nudges):
    """Every participant bids at the same time."""
    with ThreadPoolExecutor(max_workers=len(speakers)) as pool:
        futures = {
            speaker.name: pool.submit(
                get_bid, speaker, content, shared_context,
                briefs[speaker.name], transcript,
                nudges.get(speaker.name, ""),
            )
            for speaker in speakers
        }
        return {name: future.result() for name, future in futures.items()}


def consecutive_turns(transcript, name):
    count = 0
    for turn in reversed(transcript):
        if turn.speaker != name:
            break
        count += 1
    return count


def pick_speaker(bids, transcript, turn_index, can_end=True):
    """
    Highest bid wins, ties broken at random. Returns None when the
    meeting should end because nobody has anything left to say.
    can_end=False keeps the meeting going (e.g. the seed hasn't come up yet).
    """

    eligible = {
        name: bid for name, bid in bids.items()
        if consecutive_turns(transcript, name) < MAX_CONSECUTIVE
    }

    top = max(bid["urgency"] for bid in eligible.values())

    if can_end and turn_index >= MIN_TURNS and top < END_THRESHOLD:
        return None

    winners = [
        name for name, bid in eligible.items()
        if bid["urgency"] == top
    ]
    return random.choice(winners)


def pick_reactor(bids, transcript, winner, just_reacted):
    """
    A listener who wants to react to the last turn ("mm-hm", "wait, the
    18th?") gets a quick turn before the winner speaks, without needing
    to win the floor. Not the last speaker, and not the winner.
    With 3 speakers that leaves one person, who then became a
    backchannel machine, so nobody reacts twice without taking the
    floor in between (just_reacted).
    """
    if not transcript or random.random() > REACTION_CHANCE:
        return None
    reactors = [
        name for name, bid in bids.items()
        if bid["react"] and name not in (winner, transcript[-1].speaker)
        and name not in just_reacted
    ]
    return random.choice(reactors) if reactors else None


# One is picked at random for each meeting that ends on its own. Left to
# itself, almost every closing began "I think we're at time".
CLOSING_STYLES = [
    "you're out of time",
    "you've covered what you needed to for today",
    "you'll leave it there and follow up by email",
    "the rest can wait until the next meeting",
    "you'll let people go a few minutes early",
]
# A meeting that hits MAX_TURNS was told someone has a hard stop.
HARD_STOP_CLOSING = "someone has to leave now"


def close_meeting(speakers, content, shared_context, briefs,
                  ami_style_notes, transcript, terms, rules=lambda name: ()):
    """
    Turn-taking only decides when the talking stops, so without this the
    transcript ended on whatever substantive turn came last. The person
    who opened the meeting closes it (or, if they just spoke, whoever
    has spoken most besides the last speaker), then one or two others
    say goodbye. Closing turns don't count toward MAX_TURNS. A closing
    turn that leaks is dropped rather than retried. rules(name): the
    must-not conditions for that speaker's turn.
    """
    by_name = {speaker.name: speaker for speaker in speakers}
    last = transcript[-1].speaker
    closer = transcript[0].speaker
    if closer == last:
        counts = Counter(t.speaker for t in transcript if t.speaker != last)
        closer = counts.most_common(1)[0][0] if counts else next(
            name for name in by_name if name != last)

    closing = []

    def add(name, intent, note=""):
        text = speak(
            by_name[name], content, shared_context, briefs[name],
            ami_style_notes, transcript + closing, intent, extra_note=note,
        )
        if check_seed_leak(content, transcript + closing, text, terms, rules(name))[0]:
            return False
        closing.append(Turn(speaker=name, text=text))
        return True

    style = (HARD_STOP_CLOSING if len(transcript) >= MAX_TURNS
             else random.choice(CLOSING_STYLES))
    if not add(closer, "close", f"The reason you're ending: {style}."):
        print("      Closing turn leaked, ending without it")
        return transcript

    others = [name for name in by_name if name != closer]
    for name in random.sample(others, k=min(len(others), random.randint(1, 2))):
        # Two goodbyes in a row came out identical.
        said = "; ".join(f'"{t.text}"' for t in closing)
        add(name, "goodbye", f"Already said: {said}")

    print(f"      Closing: {closer} closes ({style}), "
          f"{len(closing) - 1} goodbye(s)")
    return transcript + closing


def wrap_up(speakers, content, shared_context, briefs, ami_style_notes,
            transcript, items):
    """
    The chair (whoever opened) runs through exactly the task's action items.
    Owners and dates are checked in code; a wrap-up that misses one is
    regenerated. Returns (transcript, cues) — the cues are protected from
    the speech pass.
    """
    by_name = {s.name: s for s in speakers}
    chair = transcript[0].speaker
    if transcript[-1].speaker == chair:          # no back-to-back turns
        chair = next(t.speaker for t in reversed(transcript) if t.speaker != chair)
    cues = floor.wrap_up_cues(items, speakers)
    note = floor.wrap_up_note(items)
    text, missing = "", []
    for attempt in range(floor.WRAP_UP_RETRIES + 1):
        extra = note + (f"\nYour last try left out: {', '.join(missing)}. Say each one." if missing else "")
        text = speak(by_name[chair], content, shared_context, briefs[chair],
                     ami_style_notes, transcript, "respond", extra_note=extra,
                     word_limit=floor.WRAP_UP_WORDS)
        missing = floor.wrap_up_missing(text, cues)
        if not missing:
            break
    print(f"      Wrap-up: {chair} runs through {sum(map(len, items))} action items"
          + (f" (still missing: {', '.join(missing)})" if missing else ""))
    return transcript + [Turn(speaker=chair, text=text)], cues


# Beat tasks: the conditions planned with the beats ("nobody connects b1
# and b4", "Marcus doesn't speak about the dataset again").
MUST_NOT_RULE = """
must_not_happen lists things the meeting must not do. A new turn that does
one of them also violates the task.
"""


def plant_beat(beat, plan, slots, status, transcript, content, terms, conditions):
    """
    Add the earlier piece of a hidden conflict to one of its owner's turns,
    after the meeting (beat_plan.planted_ids): nobody who spoke later knew
    it, so nobody connects it. Checked like a live beat; one retry.
    """
    later = [status[b["id"]]["turn"] for b in plan
             if beat["id"] in b["linked"] and b["id"] in status]
    i = beat_plan.plant_index(beat, slots[beat["id"]], transcript,
                              min(later) if later else len(transcript))
    status[beat["id"]] = {"turn": None, "conveyed": False}
    if i is None:
        print(f"      Beat {beat['id']}: {beat['owner']} has no turn to plant it in")
        return
    for _ in range(2):
        text = beat_plan.plant(beat, transcript[i].text)
        if (text and beat_plan.check_beat(beat, format_history(transcript[max(0, i - 4):i]), text)[0]
                and not check_seed_leak(content, transcript[:i], text, terms, conditions)[0]):
            transcript[i] = Turn(speaker=beat["owner"], text=text)
            status[beat["id"]] = {"turn": i + 1, "conveyed": True}
            print(f"      Beat {beat['id']} planted in turn {i + 1} ({beat['owner']})")
            return
    print(f"      Beat {beat['id']}: planting failed, turn {i + 1} left as it was")


def check_seed_leak(content, transcript, text, terms=(), conditions=()):
    """
    Check whether the turn violates the selected task's conditions.

    For terminology tasks (terms given), a turn without the term can't
    give it away, so it isn't checked: that keeps it to a few calls per
    meeting instead of one per turn. The checker sees only recent turns;
    the ground truth already tells it what has to stay intact.
    """
    if terms and not mentions(text, terms):
        return False, ""

    task = {
        "benchmark_task": content.seed.benchmark_task,
        "seed_instruction": content.seed.explicit_instruction,
        "ground_truth": content.seed.ground_truth,
        "recent_conversation": format_history(transcript[-LEAK_CONTEXT_TURNS:]),
        "new_turn": text,
    }
    if conditions:
        task["must_not_happen"] = list(conditions)

    try:
        result = call_llm_json(
            LEAK_CHECK_PROMPT + (TERM_LEAK_RULES if terms else "")
            + (MUST_NOT_RULE if conditions else ""),
            json.dumps(task, indent=2),
            max_tokens=200,
        )
    except ValueError as exc:
        # Unparseable after retries. Keep the turn; final QA still checks it.
        print(f"      (leak check failed, keeping turn: {exc})")
        return False, ""

    leaked = result.get("leaked")
    if isinstance(leaked, str):
        leaked = {"true": True, "false": False}.get(leaked.strip().lower())
    if not isinstance(leaked, bool):
        # Losing the whole meeting over one malformed reply costs more
        # than letting QA catch a rare miss.
        print(f"      (leak check returned {result!r}, keeping turn)")
        return False, ""
    return leaked, result.get("reason", "")


def cut_off(turn, protected_terms):
    """
    Terminology tasks only. The interrupted speaker doesn't get to finish:
    cut their turn partway, at a comma if there is one. Turns that are too
    short to cut, or where the cut would remove the seed term, are left alone.
    Other tasks don't cut, since a cut could drop a date or fact the task needs.
    """
    words = turn.text.split()
    if len(words) < 12:
        return turn

    low, high = int(len(words) * 0.4), int(len(words) * 0.75)
    at_comma = [i for i in range(low, high) if words[i - 1].endswith(",")]
    cut = random.choice(at_comma or list(range(low, high)))

    removed = " ".join(words[cut:]).lower()
    if any(term.lower() in removed for term in protected_terms):
        return turn

    kept = " ".join(words[:cut]).rstrip(",;:.")
    return Turn(speaker=turn.speaker, text=kept + "—")


def speak(speaker, content, shared_context, brief, ami_style_notes,
          transcript, intent, extra_note="", word_limit=None):
    """The winning participant writes their turn."""

    instruction = TURN_NOTES[intent]
    if not transcript:
        instruction = (
            "You're opening the meeting. Meetings rarely start on the "
            "agenda: there's usually a bit of small talk or logistics "
            "first. Then get things going around what you want out of "
            "today. Keep it short."
        )
    if extra_note:
        instruction += "\n" + extra_note

    def generate(note):
        tail = f"""
TIME:
{time_cue(transcript)}

STYLE REFERENCE (how people in a real meeting talked):
{ami_style_notes}

CURRENT INSTRUCTION:
{note}

Speak only as {speaker.name}.
Return JSON with the field "text".
"""
        blocks = participant_blocks(
            speaker, content, shared_context, brief, transcript, tail
        )
        result = call_llm_json(SYSTEM_PROMPT, blocks, max_tokens=700)

        text = result.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Empty or invalid response from {speaker.name}")
        return text.strip()

    text = generate(instruction)

    # Spoken turns are short. One retry if this reads like a written paragraph.
    limit = word_limit or WORD_LIMITS[intent]
    if len(text.split()) > limit * LENGTH_SLACK:
        print(f"      ({speaker.name}: {len(text.split())} words, asking for a shorter turn)")
        text = generate(
            instruction
            + f"\nYour draft was {len(text.split())} words, far too long to "
            f"say out loud here. Say it in at most {limit} words, the way "
            "you'd actually say it."
        )

    return text


# One is picked at random for each rewritten turn. Asking for "a restart"
# in every long turn gave the same "X- well, X" repair everywhere.
DISFLUENCIES = [
    "none",
    "none",
    "abandon a sentence and start it again differently",
    "correct a word or number just said",
    "repeat a word while thinking",
    "lose the thread partway and come back to it",
    "trail off at the end instead of finishing the point",
    "search for a word",
]
# No example phrases here: the model copied them word for word.


def speech_pass(content, transcript, terms=(), facts=()):
    """
    The turns were written one at a time and still read like writing.
    Rewrite each one as spoken, keeping its content. A rewrite is
    discarded if its length changes too much or it violates task conditions,
    for terminology tasks if it changes how often the seed term is used,
    and if it drops the cue of a required fact (e.g. "February 1, 2027").
    Final QA checks evidence after all rewrites.
    """

    def rewrite(i):
        turn = transcript[i]
        if len(turn.text.split()) < SPEECH_PASS_MIN_WORDS:
            return turn, None

        task = {
            "speaker": turn.speaker,
            "previous_turns": format_history(transcript[max(0, i - 3):i]),
            "benchmark_task": content.seed.benchmark_task,
            "protected_terms": list(terms),
            "disfluency": random.choice(DISFLUENCIES),
            "turn": turn.text,
        }
        result = call_llm_json(
            SPEECH_PASS_PROMPT, json.dumps(task, indent=2), max_tokens=400,
        )
        text = str(result.get("text", "")).strip()

        if not text:
            return turn, "empty"
        if terms and count_mentions(text, terms) != count_mentions(turn.text, terms):
            return turn, "seed term changed"
        if not cues_in(turn.text, facts) <= cues_in(text, facts):
            return turn, "required fact changed"
        ratio = len(text.split()) / len(turn.text.split())
        if not SPEECH_PASS_LENGTH[0] <= ratio <= SPEECH_PASS_LENGTH[1]:
            return turn, "length changed"
        if turn.text.endswith("—") and not text.endswith("—"):
            text = text.rstrip(".!? ") + "—"
        leaked, _ = check_seed_leak(content, transcript[:i], text, terms)
        if leaked:
            return turn, "task violation"
        return Turn(speaker=turn.speaker, text=text), None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(rewrite, range(len(transcript))))

    kept = [reason for _, reason in results if reason]
    rewritten = sum(
        1 for (new, reason), old in zip(results, transcript)
        if not reason and new.text != old.text
    )
    print(
        f"      Speech pass: rewrote {rewritten} of {len(transcript)} turns"
        + (f" (kept {len(kept)} originals: {', '.join(sorted(set(kept)))})"
           if kept else "")
    )
    return [new for new, _ in results]


def locate_seed(content, transcript):
    """Find evidence of the seed in the actual generated conversation."""

    locator_prompt = """
You inspect a generated meeting transcript for a benchmark feature.

Check the actual dialogue against the requested seed and ground truth.
Do not assume that the requested feature appeared.

Return JSON:
{
  "seed_location": "Relevant turn numbers and a short explanation"
}

If the task conditions are missing or incomplete, state that clearly.
Explicit statements are valid unless this task requires an unnoticed issue.
For controls, verify consistency and absence of the target problem.
Do not invent evidence.

measured_term_uses (when given) is an exact text match of every turn in
which each speaker says the term. Treat it as correct.

"""

    numbered_turns = [
        {
            "turn": index + 1,
            "speaker": turn.speaker,
            "text": turn.text,
        }
        for index, turn in enumerate(transcript)
    ]

    task = {
        "benchmark_task": content.seed.benchmark_task,
        "seed_instruction": content.seed.explicit_instruction,
        "ground_truth": content.seed.ground_truth,
        "transcript": numbered_turns,
    }
    terms = seed_terms(content)
    if terms:
        # The locator has misread who said the term before; give it the count.
        task["measured_term_uses"] = term_uses(transcript, terms)
    result = call_llm_json(
        locator_prompt, json.dumps(task, indent=2), max_tokens=1200,
    )

    location = result.get("seed_location")

    if not isinstance(location, str) or not location.strip():
        raise ValueError("Seed inspection returned no location report.")

    return location


def run(
    content: ContentCurationOutput,
    casting: CastingOutput,
    ami_style_notes: str,
    qa_feedback: str = None,
) -> FilmingOutput:
    """Simulate the meeting: participants bid for the floor each turn."""

    speakers = casting.speakers

    if len(speakers) < 2:
        raise ValueError("The simulation needs at least two speakers.")

    names = [speaker.name for speaker in speakers]
    if len(set(names)) != len(names):
        raise ValueError("Speaker names must be unique.")

    by_name = {speaker.name: speaker for speaker in speakers}

    # Constraints the code enforces (utils/floor_control.py).
    roles = floor.airtime_roles(content, speakers)
    if roles:
        print(f"      Airtime: {roles['dominant']} leads (~{roles['share']:.0%} of words), "
              f"{roles['quiet']} speaks late and little")

    # The moments the task can't do without, placed by the code
    # (utils/beats.py). For these tasks they replace required facts and the
    # outcome note.
    plan, conditions, slots = [], [], {}
    if beat_plan.uses_beats(content.seed.task_id):
        plan, conditions = beat_plan.write_beats(content, speakers)
        quiet_late = {roles["quiet"]: floor.QUIET_FROM_TURN} if roles else {}
        slots = beat_plan.schedule(plan, MAX_TURNS, not_before=quiet_late)
        for b in plan:
            print(f"      Beat {b['id']} (turn {slots[b['id']]}, {b['owner']}): {b['says']}")
    done, status = set(), {}     # beat id -> {"turn", "conveyed"}
    planted = beat_plan.planted_ids(plan)    # added after the meeting, not spoken live
    live = [b for b in plan if b["id"] not in planted]

    # Hidden-conflict tasks: no sentence speakers are shown may carry a
    # hidden piece's exact values (Agent 1's context, the shared background,
    # the briefs). The full content is kept for everything that isn't shown.
    cues = beat_plan.hidden_cues(plan) if content.seed.task_id in beat_plan.HIDDEN_LINK_TASKS else []
    removed = []
    if cues:
        problem, r1 = beat_plan.strip_cues(content.research_problem, cues)
        context, r2 = beat_plan.strip_cues(content.meeting_context, cues)
        content = content.model_copy(update={"research_problem": problem, "meeting_context": context})
        removed += r1 + r2

    shared_context, private_briefs, facts = prepare_private_briefs(
        content,
        casting,
        qa_feedback,
        planned=plan,
    )
    if cues:
        shared_context, r = beat_plan.strip_cues(shared_context, cues)
        removed += r
        for name in private_briefs:
            private_briefs[name], r = beat_plan.strip_cues(private_briefs[name], cues)
            removed += [f"({name}) {x}" for x in r]
        print(f"      Hidden pieces kept out of what speakers see: {len(removed)} sentence(s) removed")
        for x in removed:
            print(f"        - {x}")

    transcript = []
    reactions = []          # texts of listener reactions so far
    just_reacted = set()    # reacted and hasn't taken the floor since

    # Terminology tasks: make sure the term actually comes up. Track which
    # seed speakers have said it, and privately nudge the ones who haven't.
    # Other tasks have no exact-match proxy; QA checks their evidence.
    terms = seed_terms(content)
    involved = seed_speakers(content, speakers) if terms else []

    def still_missing():
        return [
            s.name for s in involved
            if not any(t.speaker == s.name and mentions(t.text, terms)
                       for t in transcript)
        ]

    # Every other task: the facts it depends on (see utils/required_facts.py).
    # Terminology tasks already have the term check and are left as they were.
    if terms or plan:
        facts = []
    elif facts:
        print(f"      Required facts: {len(facts)} "
              f"({'; '.join(f['cue'] for f in facts)})")

    items = floor.action_items(content)
    if items:
        print(f"      Action items: {len(items[0])} assigned + {len(items[1])} unassigned, "
              "run through at the end")

    for turn_index in range(MAX_TURNS):
        missing = still_missing()
        missing_facts = unsaid(facts, transcript)
        nudges = {
            name: seed_nudge(terms)
            for name in missing if turn_index >= NUDGE_AFTER
        }
        if turn_index >= NUDGE_AFTER:
            for name in {f["speaker"] for f in missing_facts}:
                nudges[name] = fact_nudge([f for f in missing_facts if f["speaker"] == name])

        bids = collect_bids(
            speakers, content, shared_context, private_briefs, transcript,
            nudges,
        )
        bid_summary = ", ".join(
            f"{name.split()[-1]} {bid['urgency']}"
            for name, bid in bids.items()
        )

        facts_block_end = missing_facts and turn_index < FACT_GATE_TURNS
        beats_pending = any(b["id"] not in done for b in live)
        name = pick_speaker(bids, transcript, turn_index,
                            can_end=(not missing and not facts_block_end and not beats_pending
                                     and not floor.quiet_still_due(roles, transcript)))
        if name is None:
            print(f"      Meeting ended naturally (bids: {bid_summary})")
            break

        forced, barred = floor.steer(roles, transcript, turn_index)
        if forced and consecutive_turns(transcript, forced) < MAX_CONSECUTIVE:
            name = forced
        elif name in barred:
            allowed = {n: b for n, b in bids.items() if n not in barred
                       and consecutive_turns(transcript, n) < MAX_CONSECUTIVE}
            if allowed:
                name = pick_speaker(allowed, transcript, turn_index, can_end=False)

        beat = beat_plan.due(live, slots, done, len(transcript) + 1,
                             transcript[-1].speaker if transcript else None)
        if beat:
            name = beat["owner"]
            bids[name]["intent"] = "respond"
        keep = beat_plan.leak_conditions(plan, conditions, done | ({beat["id"]} if beat else set()))
        keep_for = lambda who: keep + beat_plan.once_conditions(plan, who, done, beat if who == name else None)

        speaker = by_name[name]
        intent = bids[name]["intent"]
        if intent == "pass" or (name == forced and intent == "brief"):
            intent = "respond"
        word_limit = floor.turn_limit(roles, name, transcript)
        hold, short = beat_plan.once_note(plan, name, done, beat)
        if short and not word_limit:
            word_limit = floor.SHORT_TURN_WORDS

        # Only terminology tasks cut the interrupted turn (never through the
        # term). Elsewhere a cut could drop a fact the task depends on.
        if intent == "interject" and transcript:
            if terms:
                transcript[-1] = cut_off(transcript[-1], terms)
        elif len(transcript) < MAX_TURNS - 1:
            reactor = pick_reactor({n: b for n, b in bids.items() if n not in barred},
                                   transcript, name, just_reacted)
            if reactor:
                # Reactions came out as "Mm-hm, yeah" over and over.
                recent = ", ".join(f'"{r}"' for r in reactions[-6:])
                reaction = speak(
                    by_name[reactor], content, shared_context,
                    private_briefs[reactor], ami_style_notes, transcript,
                    "reaction",
                    extra_note=(
                        f"Reactions already heard in this meeting: {recent}. "
                        "Don't reuse any of them or their wording."
                        if recent else ""
                    ),
                )
                if not check_seed_leak(content, transcript, reaction, terms, keep_for(reactor))[0]:
                    transcript.append(Turn(speaker=reactor, text=reaction))
                    reactions.append(reaction)
                    just_reacted.add(reactor)
                    print(f"      Turn {len(transcript)}: {reactor} (reaction)")

        nudge = nudges.get(name, "")
        if terms:
            nudge = (TERM_VOCAB_NOTE + "\n" + nudge).strip()
        if items and turn_index >= NUDGE_AFTER:
            nudge = (nudge + "\n" + floor.items_hold_note(items)).strip()
        if hold:
            nudge = (nudge + "\n" + hold).strip()
        if beat:
            nudge = (nudge + "\n" + beat_plan.beat_note(beat)).strip()
        else:
            nudge = (nudge + "\n" + outcome_note(content, transcript)).strip()
        if word_limit:
            nudge = (nudge + f"\nKeep this turn short: one or two sentences, "
                     f"under {word_limit} words.").strip()
        text = speak(
            speaker, content, shared_context, private_briefs[name],
            ami_style_notes, transcript, intent, extra_note=nudge,
            word_limit=word_limit,
        )

        if beat:
            conveyed, gap = beat_plan.check_beat(beat, format_history(transcript[-4:]), text)
            for _ in range(beat_plan.BEAT_RETRIES):
                if conveyed:
                    break
                print(f"      Turn {len(transcript) + 1}: beat {beat['id']} didn't come across, regenerating ({gap})")
                text = speak(
                    speaker, content, shared_context, private_briefs[name],
                    ami_style_notes, transcript, intent,
                    extra_note=f"{nudge}\nYour last try didn't get this across: {gap}",
                    word_limit=word_limit,
                )
                conveyed, gap = beat_plan.check_beat(beat, format_history(transcript[-4:]), text)

        for attempt in range(LEAK_RETRIES + 1):
            leaked, reason = check_seed_leak(content, transcript, text, terms, keep_for(name))
            if not leaked:
                break
            if attempt == LEAK_RETRIES:
                print(f"      Turn {len(transcript) + 1}: seed still leaks, keeping it for QA ({reason})")
                break
            print(f"      Turn {len(transcript) + 1}: seed leak, regenerating ({reason})")
            text = speak(
                speaker, content, shared_context, private_briefs[name],
                ami_style_notes, transcript, intent,
                extra_note=(
                    "Stay within your own brief and perspective. Do not invent "
                    "facts or resolve matters you do not have evidence for. "
                    "Produce a different natural contribution.\n"
                    # Without the reason, retries repeated the same move
                    # (3 Dec: about 25 regenerations, nearly all kept).
                    + (f"Your last version of this turn can't be used: {reason} "
                       "Write a turn that doesn't do that.\n" if reason else "")
                    + nudge
                ).strip(),
                word_limit=word_limit,
            )
            if beat:     # a regenerated turn may have dropped the point
                conveyed, gap = beat_plan.check_beat(beat, format_history(transcript[-4:]), text)

        if beat:
            done.add(beat["id"])
            status[beat["id"]] = {"turn": len(transcript) + 1, "conveyed": conveyed}
            print(f"      Turn {len(transcript) + 1}: beat {beat['id']} "
                  + ("conveyed" if conveyed else f"NOT conveyed ({gap})"))

        transcript.append(Turn(speaker=name, text=text))
        just_reacted.discard(name)

        print(
            f"      Turn {len(transcript)}: {name} ({intent}) "
            f"| bids: {bid_summary}"
        )

        if len(transcript) >= MAX_TURNS:
            break

    wrap_cues = []
    if transcript and items:
        transcript, wrap_cues = wrap_up(
            speakers, content, shared_context, private_briefs,
            ami_style_notes, transcript, items,
        )
    if roles:
        print(f"      Airtime: {roles['dominant']} {floor.word_share(transcript, roles['dominant']):.0%} "
              f"of words; {roles['quiet']} "
              f"{sum(t.speaker == roles['quiet'] for t in transcript)} turn(s)")

    if transcript:
        transcript = close_meeting(
            speakers, content, shared_context, private_briefs,
            ami_style_notes, transcript, terms,
            # A goodbye from the objector must not sign off on the decision.
            rules=lambda who: beat_plan.once_conditions(plan, who, done),
        )

    if involved:
        missing = still_missing()
        print(
            f"      Seed term {terms}: "
            + ("said by every seed speaker" if not missing
               else f"never said by {', '.join(missing)}")
        )

    if facts:
        left = unsaid(facts, transcript)
        print(
            f"      Required facts: {len(facts) - len(left)}/{len(facts)} said"
            + (f"; never said: {'; '.join(f['cue'] for f in left)}" if left else "")
        )

    for b in plan:
        if b["id"] in planted:
            plant_beat(b, plan, slots, status, transcript, content, terms, conditions)

    if SPEECH_PASS:
        before = list(transcript)
        transcript = speech_pass(content, transcript, terms, list(facts) + wrap_cues)
        # The speech pass sometimes rewrote a planned point away; keep the
        # original turn when that happens.
        for b in plan:
            st = status.get(b["id"])
            if st and st["conveyed"]:
                i = st["turn"] - 1
                if transcript[i].text != before[i].text and not beat_plan.check_beat(
                        b, format_history(transcript[max(0, i - 4):i]), transcript[i].text)[0]:
                    transcript[i] = before[i]
                    print(f"      Speech pass dropped beat {b['id']}; kept turn {st['turn']} as written")

    if plan:
        print(f"      Beats: {sum(st['conveyed'] for st in status.values())}/{len(plan)} conveyed"
              + (f"; never placed: {', '.join(b['id'] for b in plan if not status.get(b['id'], {}).get('turn'))}"
                 if any(not status.get(b['id'], {}).get('turn') for b in plan) else ""))

    seed_location = locate_seed(content, transcript)

    placed = [{**b, "slot": slots[b["id"]],
               **status.get(b["id"], {"turn": None, "conveyed": False})} for b in plan]
    truth, changes = {}, []
    if plan:
        truth, changes = beat_plan.write_ground_truth(content, transcript, placed, conditions)
        print(f"      Ground truth written from the transcript ({len(changes)} change(s) from the draft)")

    return FilmingOutput(
        transcript=transcript,
        seed_location=seed_location,
        beats=placed,
        beat_conditions=conditions,
        ground_truth=truth,
        ground_truth_changes=changes,
    )