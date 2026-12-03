"""
Offline end-to-end test of the task-based pipeline: every LLM call is
replaced by a fake that recognises which prompt it was sent, so the whole
flow (Agent 1 -> QA -> save) runs without an API key or cost.

    python -m pytest tests/test_task_pipeline.py -q
    python tests/test_task_pipeline.py        # also prints call counts

It checks wiring and the code-side rules, not output quality.
"""
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENAI_API_KEY", "offline-test")  # client is built at import

import main  # noqa: E402
import agents.agent1_content_curation as agent1  # noqa: E402
import agents.agent2_casting as agent2  # noqa: E402
import agents.agent3_filming as agent3  # noqa: E402
import agents.agent4_qa as agent4  # noqa: E402
import utils.style_extractor as style_extractor  # noqa: E402
import utils.floor_control as floor_control  # noqa: E402
import utils.beats as beats  # noqa: E402
from prompts import agent1_prompt, agent2_prompt, agent3_prompt, agent4_prompt  # noqa: E402

TERM = "resilience"


class FakeLLM:
    """Answers each prompt type with minimal valid JSON and counts calls."""

    def __init__(self, term_task, malformed_leak_every=0, extra_cast=0, planner_quirk=None,
                 truth=None, beats_reply=None):
        self.term_task = term_task
        self.beats_reply = beats_reply
        self.must_not = []      # must_not_happen of every leak check
        self.truth = truth
        self.planner_quirk = planner_quirk
        self.extra_cast = extra_cast
        self.malformed_leak_every = malformed_leak_every
        self.calls = Counter()
        self.leak_chars = []
        self.disciplines = []
        self.seed_speakers = []

    def text(self, system, user):
        self.calls["style"] += 1
        return "Short turns, lots of hedging."

    def json(self, system, user, max_tokens=4000, model=None):
        body = user if isinstance(user, str) else "\n".join(b["text"] for b in user)

        if system.startswith(agent1_prompt.SYSTEM_PROMPT):
            self.calls["agent1"] += 1
            self.disciplines = re.search(r"Disciplines in the meeting: (.*)", body).group(1).split(", ")
            truth = ({"term": TERM, "meanings": [
                          {"discipline": self.disciplines[0], "meaning": "x"},
                          {"discipline": self.disciplines[1], "meaning": "y"}],
                      "transcript": [{"speaker": "Speaker C", "utterance": "scripted"}]}
                     if self.term_task else self.truth or {"conflict": "approval after interviews"})
            return {"research_problem": "urban heat", "disciplines": self.disciplines,
                    "discipline_distance": "distant", "meeting_context": "Week 3 sync.",
                    "seed": {"explicit_instruction": f"{self.disciplines[0]} and "
                             f"{self.disciplines[1]} both use the term.", "ground_truth": truth}}

        if system.startswith(agent2_prompt.SYSTEM_PROMPT):
            self.calls["agent2"] += 1
            cast = [{"name": f"Speaker {chr(65 + i)}", "discipline": d,
                     "background": "x", "distinct_perspective": "y"}
                    for i, d in enumerate(self.disciplines)]
            # extra people cast for roles named in the seed ("project lead")
            cast += [{"name": f"Extra {i}", "discipline": "project lead",
                      "background": "x", "distinct_perspective": "y"}
                     for i in range(self.extra_cast)]
            return {"speakers": cast}

        if "Prepare shared meeting background" in system:
            self.calls["planner"] += 1
            self.planner_setup = json.loads(body)
            names = [s["name"] for s in json.loads(body)["speakers"]]
            facts = [] if self.term_task else [
                {"speaker": names[0], "fact": "Approval is expected March 1, 2027.", "cue": "March 1, 2027"},
                {"speaker": names[1], "fact": "Interviews start February 1, 2027.", "cue": "February 1, 2027"},
                {"speaker": "Nobody", "fact": "dropped: unknown speaker", "cue": "x"}]
            keys = names
            if self.planner_quirk == "titles":      # "Dr. Speaker A" for "Speaker A"
                keys = [f"Dr. {n}" for n in names]
                facts = [dict(f, speaker=f"Dr. {f['speaker']}") for f in facts]
            if self.planner_quirk == "miss_first" and self.calls["planner"] == 1:
                keys = names[:-1]
            return {"shared_context": "Durham, grant due Dec 1.",
                    "briefs": {k: f"brief for {k}" for k in keys},
                    "required_facts": facts}

        if "You plan the few key moments" in system:
            self.calls["beats"] += 1
            names = [c["name"] for c in json.loads(body)["cast"]]
            if self.beats_reply:
                return self.beats_reply(names)
            return {"beats": [
                {"id": "b1", "owner": names[0], "window": "early", "says": "Approval is expected March 1, 2027."},
                {"id": "b2", "owner": names[0], "window": "late", "says": "Interviews start February 1, 2027.",
                 "linked": ["b1"], "never": "nobody connects b1 and b2"}],
                "conditions": ["the conflict stays unnoticed"]}

        if "You write the reference answer for a benchmark item" in system:
            self.calls["ground_truth"] += 1
            return {"ground_truth": {"conflict": "rewritten from the transcript", "evidence_turns": [5, 18]},
                    "changes": ["owner changed to the cast speaker"]}

        if "Add the given point to it as a" in system:
            self.calls["plant"] += 1
            req = json.loads(body)
            return {"text": req["turn"] + " Oh, and " + req["point"]}

        if "against a point the speaker was meant" in system:
            self.calls["beat_check"] += 1
            return {"conveyed": True, "missing": ""}

        if system.startswith(agent3_prompt.BID_PROMPT):
            self.calls["bid"] += 1
            turns = body.count("\nSpeaker ") + body.startswith("Speaker ")
            return {"urgency": random.randint(5, 9) if turns < 18 else 1,
                    "intent": random.choice(["respond", "respond", "brief", "interject"]),
                    "react": random.random() < 0.5}

        if system.startswith(floor_control.ROLES_PROMPT):
            self.calls["roles"] += 1
            return {"dominant": self.disciplines[0], "quiet": self.disciplines[-1]}

        if system.startswith(agent3_prompt.SYSTEM_PROMPT):
            self.calls["speak"] += 1
            name = re.search(r"Speak only as (.+?)\.\n", body).group(1)
            items = re.findall(r"^- (.+?) — (.+?)$", body, re.M)
            if "run through the action items" in body:
                self.calls["wrap_up"] += 1
                return {"text": "Okay, six things. " + " ".join(f"{task}: {who}." for task, who in items)}
            if "Keep this turn short" in body:
                return {"text": f"{name} here, short point."}
            # Seed speakers (first two) only say the term once nudged.
            says_term = self.term_task and name != "Speaker C" and "you haven't raised yet" in body
            filler = "so I think the corridor data from last spring would let us test that properly"
            # Required facts are only said once nudged (with the "1st" form).
            fact = re.search(r"haven't mentioned yet:\n- .*?(\w+) 1, 2027", body)
            return {"text": f"{name} here, {filler}"
                            + (f" and the {TERM} of the system matters" if says_term else "")
                            + (f", and {fact.group(1)} 1st, 2027 is the date" if fact else "") + "."}

        if system.startswith(agent3_prompt.LEAK_CHECK_PROMPT):
            self.calls["leak"] += 1
            self.leak_chars.append(len(body))
            self.must_not.append(json.loads(body).get("must_not_happen", []))
            if self.malformed_leak_every and self.calls["leak"] % self.malformed_leak_every == 0:
                return {"leaked": "maybe"}  # malformed on purpose
            return {"leaked": False, "reason": "fine"}

        if system.startswith(agent3_prompt.SPEECH_PASS_PROMPT):
            self.calls["speech"] += 1
            return {"text": json.loads(body)["turn"]}

        if "inspect a generated meeting transcript" in system:
            self.calls["locator"] += 1
            return {"seed_location": "turns 9-12"}

        if system.startswith(agent4_prompt.SYSTEM_PROMPT):
            self.calls["judge"] += 1
            self.judge_message = body
            return {k: 5 for k in agent4.APPROVAL_THRESHOLDS} | {"issues": [], "evidence_turns": [9]}

        if system.startswith(agent4_prompt.SEED_USE_PROMPT):
            self.calls["seed_use"] += 1
            turns = re.findall(r"^\[(\d+)\] [^(]*\(([^)]*)\)", body, re.M)
            return {"turns": [{"turn": int(n), "sense": d, "comments_on_term": False,
                               "renames": False} for n, d in turns]}

        if system.startswith(agent4_prompt.SPOKEN_CHECK_PROMPT):
            self.calls["spoken"] += 1
            return {"labels": []}

        if system.startswith(agent4_prompt.MOVE_CHECK_PROMPT):
            self.calls["moves"] += 1
            return {"labels": []}

        raise AssertionError(f"Unrecognised prompt: {system[:80]!r}")


def run_task(task_id, **fake_kwargs):
    random.seed(0)
    task = main.get_task(task_id)
    fake = FakeLLM(term_task=agent1.is_term_task(task["benchmark_category"], task["benchmark_task"]),
                   **fake_kwargs)
    patched = [(m, "call_llm_json") for m in (agent1, agent2, agent3, agent4, floor_control, beats)]
    saved = {(m, a): getattr(m, a) for m, a in patched}
    saved[(style_extractor, "call_llm")] = style_extractor.call_llm
    for m, a in patched:
        setattr(m, a, fake.json)
    style_extractor.call_llm = fake.text
    try:
        result = main.run_pipeline({**main.CONFIG, "task_id": task_id, "disciplines": None})
    finally:
        for (m, a), f in saved.items():
            setattr(m, a, f)
    # don't leave fake transcripts in data/outputs
    for path in (ROOT / "data" / "outputs").glob(f"{task_id}/*/*_{result.transcript_id}.json"):
        path.unlink()
    return result, fake


def test_jargon_restores_term_checks():
    result, fake = run_task("jargon_01")
    terms = [TERM]
    said_by = {t.speaker for t in result.transcript if TERM in t.text}
    assert {"Speaker A", "Speaker B"} <= said_by, "nudges should get both seed speakers to say the term"
    # leak checks only run on turns that contain the term
    assert fake.calls["leak"] <= sum(TERM in t.text for t in result.transcript) * 2 + 2
    assert "SEED TERM USES" in fake.judge_message
    assert fake.calls["seed_use"] == 1 and result.qa_feedback.seed_uses
    assert result.ground_truth["term"] == TERM and terms


def test_control_and_other_tasks_skip_term_checks():
    for task_id in ("jargon_03", "coordination_03"):
        result, fake = run_task(task_id)
        assert fake.calls["seed_use"] == 0
        assert "SEED TERM USES" not in fake.judge_message
        assert not any(t.text.endswith("—") for t in result.transcript), "no cut-offs outside jargon"
        # every turn and rewrite is checked, but with a bounded window
        assert fake.calls["leak"] >= len(result.transcript) - 2
        assert max(fake.leak_chars) < 6000


def test_malformed_leak_reply_does_not_crash():
    result, _ = run_task("coordination_03", malformed_leak_every=3)
    assert result.transcript


def test_task_defaults_apply():
    result, _ = run_task("assumptions_02")
    assert result.disciplines == ["clinical medicine", "sociology"]
    assert len(result.speakers) == 2


def test_outcome_note_only_for_outcome_tasks():
    """Speakers never see the task, so only OUTCOME_TASKS get told what the
    meeting must settle, more firmly in the last third."""
    from types import SimpleNamespace as S
    from schema import Turn

    def content(task_id):
        return S(seed=S(task_id=task_id))

    early = [Turn(speaker="A", text="Short turn.")] * 3
    late = [Turn(speaker="A", text="Short turn.")] * (agent3.MAX_TURNS * 2 // 3 + 1)
    assert agent3.outcome_note(content("jargon_01"), early) == ""
    assert agent3.outcome_note(content("coordination_05"), late) == ""
    note = agent3.outcome_note(content("coordination_01"), early)
    assert "who will do what next" in note and "Time is getting on" not in note
    assert "Time is getting on" in agent3.outcome_note(content("coordination_01"), late)



def test_judge_gets_planned_moments_and_no_meeting_style():
    from schema import FilmingOutput, Turn
    from utils.meeting_styles import style_block, MEETING_STYLES
    filming = FilmingOutput(transcript=[Turn(speaker="A", text="x")], seed_location="",
                            beats=[{"id": "b1", "owner": "A", "says": "Approval March 1.", "turn": 4}],
                            beat_conditions=["nobody connects b1 and b2"])
    text = agent4.planned_moments(filming)
    assert "b1 (A, placed at turn 4" in text and "nobody connects b1 and b2" in text
    assert agent4.planned_moments(FilmingOutput(transcript=[], seed_location="")) == ""
    notes = "AMI notes." + "\n\n" + style_block("tangent_heavy", MEETING_STYLES["tangent_heavy"], "x")
    assert agent4.without_meeting_style(notes) == "AMI notes."

if __name__ == "__main__":
    for task_id in ("jargon_01", "jargon_03", "coordination_03"):
        result, fake = run_task(task_id)
        print(f"{task_id:16} turns={len(result.transcript):2}  calls={dict(fake.calls)}  "
              f"max_leak_input={max(fake.leak_chars or [0]):,} chars")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_seed_speakers_ignore_scripted_example():
    """Regression, run 6c88f13b: a third speaker named only in a scripted
    example inside ground_truth was treated as a seed speaker, and QA capped
    task_compliance because 'the economics sense never appears'."""
    from types import SimpleNamespace as NS
    from utils.seed_terms import seed_speakers

    truth = {"term": "attention", "meanings": [
        {"discipline": "neuroscience", "speaker": "Dr. Elena Park", "meaning": "cognitive focus"},
        {"discipline": "political science", "speaker": "Dr. Malik Torres", "meaning": "issue salience"}],
        "transcript": [{"speaker": "Dr. Priya Shah, economist", "utterance": "I will keep those separate."}]}
    speakers = [NS(name="Dr. Elena Park", discipline="neuroscience"),
                NS(name="Dr. Malik Torres", discipline="political science"),
                NS(name="Dr. Priya Shah", discipline="economics")]
    content = NS(seed=NS(ground_truth=truth, explicit_instruction="Read the meeting transcript.",
                         benchmark_category="Jargon", benchmark_task="Give a meeting..."))
    assert [s.name for s in seed_speakers(content, speakers)] == ["Dr. Elena Park", "Dr. Malik Torres"]

    cleaned = agent1.strip_dialogue(truth)
    assert "transcript" not in cleaned and cleaned["term"] == "attention"


def test_required_facts_get_said_before_meeting_ends():
    """Tasks without beats (utils/beats.NO_BEAT_TASKS) still track facts."""
    result, fake = run_task("coordination_05")
    assert fake.calls["ground_truth"] == 0          # no beats: Agent 1's ground truth stays
    text = " ".join(t.text for t in result.transcript)
    assert "March 1st, 2027" in text and "February 1st, 2027" in text


def test_beats_are_placed_and_recorded():
    """Hidden-conflict task: the later piece is said live by its owner at
    its turn; the earlier piece is planted afterwards in one of its owner's
    turns well before it, from a different person; neither is in a brief."""
    result, fake = run_task("coordination_03")
    assert fake.calls["beats"] >= 1 and fake.calls["plant"] >= 1
    b1, b2 = result.beats
    assert b1["conveyed"] and b2["conveyed"]
    assert b1["owner"] != b2["owner"]                       # linked: separated in code
    assert b2["turn"] - b1["turn"] >= beats.LINKED_GAP
    planted = result.transcript[b1["turn"] - 1]
    assert planted.speaker == b1["owner"] and "Approval is expected March 1" in planted.text
    assert result.transcript[b2["turn"] - 1].speaker == b2["owner"]
    assert result.beat_conditions == ["the conflict stays unnoticed"]
    setup = fake.planner_setup
    # The planner never sees the hidden pieces, the seed or Agent 1's answer.
    assert "comes_up_later" not in setup
    assert "seed_instruction" not in setup and "ground_truth" not in setup
    assert setup["planned_moments"] == []
    # Ground truth rewritten from the transcript; Agent 1's draft kept.
    assert result.ground_truth == {"conflict": "rewritten from the transcript", "evidence_turns": [5, 18]}
    assert result.seed_spec.ground_truth == {"conflict": "approval after interviews"}
    assert result.ground_truth_changes == ["owner changed to the cast speaker"]



def test_combined_action_item_list_is_read_for_coordination_05_only():
    """beats_v1 run: Agent 1 wrote one "action_items" list with owner and
    status, the wrap-up never ran and half the items went unsaid."""
    from types import SimpleNamespace as NS
    from utils import floor_control as floor
    truth = {"action_items": [
        {"action": "Draft the plot plan.", "owner": "Mira", "due_date": "28 March 2027", "status": "assigned"},
        {"action": "Meet the community reps.", "owner": None, "due_date": None, "status": "unassigned"}]}
    assigned, unassigned = floor.action_items(NS(seed=NS(task_id="coordination_05", ground_truth=truth)))
    assert assigned == [{"item": "Draft the plot plan.", "owner": "Mira", "date": "28 March 2027"}]
    assert [i["item"] for i in unassigned] == ["Meet the community reps."]
    assert floor.action_items(NS(seed=NS(task_id="coordination_01", ground_truth=truth))) is None


def test_once_beat_stays_out_of_brief_and_owner_is_held_to_it():
    """disagreement_02, 23 Nov: the objector objected early (from their brief)
    and later called the chosen dataset "the primary dataset"."""
    def reply(names):
        return {"beats": [
            {"id": "b1", "owner": names[0], "window": "early", "says": "Recommends the 2022-25 counts."},
            {"id": "b2", "owner": names[1], "window": "middle", "says": "Objects: counts miss residue effects.",
             "once": True},
            {"id": "b3", "owner": names[0], "window": "late", "says": "The group adopts the counts."}],
            "conditions": ["the decision is not unanimous"]}
    result, fake = run_task("disagreement_02", beats_reply=reply)
    objection = next(b for b in result.beats if b.get("once"))
    owner = objection["owner"]
    moments = {m["says"]: m for m in fake.planner_setup["planned_moments"]}
    assert moments[objection["says"]]["once"] is True
    rules = [r for checks in fake.must_not for r in checks if r.startswith(f"This turn is by {owner}")]
    assert any("will make this point later" in r for r in rules)
    assert any("already made this point once" in r for r in rules)
    # never applied to anyone else's turns
    assert not any(r.startswith("This turn is by") and owner not in r
                   for checks in fake.must_not for r in checks)


def test_brief_has_no_once_point():
    from types import SimpleNamespace as NS
    fake = FakeLLM(term_task=False)
    planned = [{"id": "b1", "owner": "Speaker A", "window": "early", "says": "Point A.", "linked": [], "once": False},
               {"id": "b2", "owner": "Speaker B", "window": "middle", "says": "Objection B.", "linked": [], "once": True}]
    content = NS(research_problem="p", meeting_context="c", seed=NS(
        benchmark_category="Disagreement", benchmark_task="t", explicit_instruction="i", ground_truth={}))
    casting = NS(speakers=[NS(name=n, model_dump=lambda mode=None, n=n: {"name": n}) for n in ("Speaker A", "Speaker B")])
    real = agent3.call_llm_json
    agent3.call_llm_json = fake.json
    try:
        _, briefs, _ = agent3.prepare_private_briefs(content, casting, planned=planned)
    finally:
        agent3.call_llm_json = real
    assert "Point A." in briefs["Speaker A"] and "Objection B." not in briefs["Speaker B"]


def test_extra_cast_is_trimmed_not_fatal():
    result, _ = run_task("coordination_03", extra_cast=3)
    assert [s.name for s in result.speakers] == ["Speaker A", "Speaker B", "Speaker C"]


def test_cue_matching():
    from utils.required_facts import cue_said, parse_facts
    assert cue_said("so Feb- February 1st, 2027 works", "February 1, 2027")
    assert not cue_said("February 10, 2027", "February 1, 2027")
    assert not cue_said("in February", "February 1, 2027")
    assert cue_said("we start March 18th", "March 18, 2027")
    assert not cue_said("the 2027 cohort", "March 18, 2027")
    from types import SimpleNamespace as NS
    facts = parse_facts([{"speaker": "A", "fact": "f", "cue": "one two three four five six seven"},
                         {"speaker": "A", "fact": "f", "cue": "Priya"}, "junk"], [NS(name="A")])
    assert [f["cue"] for f in facts] == ["Priya"]
    from utils.required_facts import is_value_cue
    assert is_value_cue("February 1, 2027") and is_value_cue("300-meter buffer") and is_value_cue("WHO-5")
    assert not is_value_cue("cannot occur until approved")
    assert not is_value_cue("as part of those interviews")


def test_planner_names_with_titles_still_match():
    """Claude wrote 'Priya Raman' for 'Dr. Priya Raman' and filming crashed."""
    result, fake = run_task("assumptions_04", planner_quirk="titles")
    assert fake.calls["planner"] == 1
    assert result.transcript


def test_planner_reply_missing_a_brief_is_retried():
    result, fake = run_task("assumptions_04", planner_quirk="miss_first")
    assert fake.calls["planner"] >= 2
    assert result.transcript


def test_match_speaker():
    from types import SimpleNamespace as S
    from utils.names import match_speaker
    cast = [S(name="Dr. Priya Raman"), S(name="Marcus Ellery"), S(name="Wei-Lin Chang")]
    assert match_speaker("Priya Raman", cast) == "Dr. Priya Raman"
    assert match_speaker("Prof. Marcus Ellery", cast) == "Marcus Ellery"
    assert match_speaker("Chang", cast) == "Wei-Lin Chang"
    assert match_speaker("Nobody", cast) is None


def test_rejudge_rebuilds_a_saved_transcript(tmp_path, monkeypatch):
    """rejudge.py can re-score a saved JSON with another judge."""
    import rejudge
    import utils.llm as llm
    result, fake = run_task("assumptions_04")
    folder = tmp_path / "assumptions_04" / "failed"
    folder.mkdir(parents=True)
    (folder / "x.json").write_text(result.model_dump_json())
    monkeypatch.setattr(llm, "output_root", lambda: tmp_path)
    monkeypatch.setattr(agent4, "call_llm_json", fake.json)
    monkeypatch.setenv("JUDGE_MODEL", "restored-after-test")
    monkeypatch.setattr(sys, "argv", ["rejudge.py", "--judge", "some-judge"])
    rejudge.main()
    out = list(tmp_path.glob("rejudge_some-judge_*.csv"))
    assert out and "assumptions_04" in out[0].read_text()


def test_airtime_task_gives_the_dominant_speaker_most_words():
    """integration_01: Claude kept airtime even (50%); the code now steers it."""
    result, fake = run_task("integration_01")
    assert fake.calls["roles"] == 1
    turns = result.transcript
    dominant = next(s.name for s in result.speakers if s.discipline == fake.disciplines[0])
    quiet = next(s.name for s in result.speakers if s.discipline == fake.disciplines[-1])
    assert floor_control.word_share(turns, dominant) >= 0.6
    quiet_at = [i for i, t in enumerate(turns) if t.speaker == quiet]
    assert quiet_at and quiet_at[0] >= floor_control.QUIET_FROM_TURN
    assert len(quiet_at) <= floor_control.QUIET_MAX_TURNS + 1     # + a goodbye
    assert all(a.speaker != b.speaker for a, b in zip(turns, turns[1:]))


ITEMS_TRUTH = {
    "total_action_items": 6,
    "assigned_items": [
        {"item": "Deploy three sensors", "owner": "Speaker A", "due_date": "March 14"},
        {"item": "Send case definition", "owner": "Speaker B", "date": "March 18"},
        {"item": "Hold listening sessions", "owner": "Speaker C", "date": "March 28"}],
    "unassigned_items": [{"item": f"Open item {i}", "owner": "unassigned", "date": "none"}
                         for i in range(3)]}


def test_action_items_are_run_through_once_at_the_end():
    """coordination_05: the group added a seventh item; the list is now fixed in code."""
    result, fake = run_task("coordination_05", truth=ITEMS_TRUTH)
    assert fake.calls["wrap_up"] == 1
    wrap = [t.text for t in result.transcript if t.text.startswith("Okay, six things")]
    assert len(wrap) == 1
    for cue in ("March 14", "March 18", "March 28", "Speaker A", "Open item 2"):
        assert cue in wrap[0]
    assert fake.calls["roles"] == 0                       # no airtime steering here


def test_floor_control_units():
    from types import SimpleNamespace as S
    from schema import Turn
    content = S(seed=S(task_id="coordination_05", ground_truth=ITEMS_TRUTH))
    assigned, unassigned = floor_control.action_items(content)
    assert [i["date"] for i in assigned] == ["March 14", "March 18", "March 28"]
    assert len(unassigned) == 3
    assert floor_control.action_items(S(seed=S(task_id="x", ground_truth={"a": 1}))) is None
    cast = [S(name="Dr. Priya Nair"), S(name="Marcus Feldman")]
    assert floor_control.owner_cue("Priya Nair", cast) == "Priya"
    cues = floor_control.wrap_up_cues(([{"item": "x", "owner": "Priya Nair", "date": "March 14"}], []), cast)
    assert floor_control.wrap_up_missing("Priya, by March 14th", cues) == []
    assert floor_control.wrap_up_missing("Priya, soon", cues) == ["March 14"]

    roles = {"dominant": "D", "quiet": "Q", "share": 0.65}
    early = [Turn(speaker="D", text="a " * 10), Turn(speaker="E", text="b " * 30)]
    assert floor_control.steer(roles, early, 3) == ("D", {"Q"})
    late = early + [Turn(speaker="D", text="a " * 200)]
    assert floor_control.steer(roles, late, 16) == ("Q", set())
    assert floor_control.quiet_still_due(roles, late)
