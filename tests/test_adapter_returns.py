"""What the adapter learns about when conversations come back (fhr3.adapter.returns)."""

from __future__ import annotations

from fhr3.adapter.returns import FIRST, LATER, NOTHING, TOOL, ReturnLearner, kind_of


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def run(learner: ReturnLearner, clock: Clock, cls: tuple, conversations: int, returning: int, gap: float, start: int = 0) -> None:
    """``conversations`` requests of a class end; ``returning`` of them, spread evenly among the others, are
    followed by another request of their conversation after ``gap`` seconds."""
    for n in range(conversations):
        sid = f"s{start + n}-{cls}"
        learner.arrived(sid)
        learner.ended(sid, cls)
        if (n + 1) * returning // conversations > n * returning // conversations:
            clock.now += gap
            learner.arrived(sid)
        clock.now += 1.0


def test_nothing_is_said_before_enough_requests_of_a_kind_have_ended():
    clock = Clock()
    learner = ReturnLearner(clock)
    assert learner.lookup(("billing", FIRST)) is NOTHING
    run(learner, clock, ("billing", FIRST), conversations=20, returning=20, gap=3.0)
    assert learner.lookup(("billing", FIRST)) is NOTHING        # 20 are too few
    run(learner, clock, ("billing", FIRST), conversations=20, returning=20, gap=3.0, start=20)
    said = learner.lookup(("billing", FIRST))
    assert said.share == 1.0 and said.samples >= 30


def test_an_agents_loop_is_expected_back_within_seconds_and_a_chat_is_only_given_its_hold_time():
    """A request that returns a tool's result is followed by another within seconds, nearly always: the adapter then
    says when to expect it, and FHR's policy holds the conversation's KV blocks until then. Half of a chat's
    requests are followed by another, after minutes: that gets a hold time and no promise."""
    clock = Clock()
    learner = ReturnLearner(clock)
    run(learner, clock, ("ops-agent", TOOL), conversations=60, returning=57, gap=1.5)
    run(learner, clock, ("chat", LATER), conversations=60, returning=30, gap=100.0)
    agent, chat = learner.lookup(("ops-agent", TOOL)), learner.lookup(("chat", LATER))
    assert agent.expected_return_s == 2.0 and agent.expires_s == 5.0            # nine in ten back within 2 s; held one and a half times that, at least 5 s
    assert chat.expected_return_s is None and chat.expires_s == 180.0           # one and a half times 120 s
    assert 0.4 < chat.share < 0.6 and not agent.one_off and not chat.one_off


def test_an_application_with_too_little_of_its_own_borrows_from_all_applications():
    clock = Clock()
    learner = ReturnLearner(clock)
    run(learner, clock, ("big-app", LATER), conversations=80, returning=40, gap=50.0)
    assert learner.lookup(("new-app", LATER)).expires_s == 90.0                 # the fleet's figure for a later turn
    assert learner.lookup(("new-app", FIRST)) is NOTHING                        # but not another kind's


def test_a_change_of_behaviour_shows_within_the_hour_and_old_knowledge_is_not_lost_overnight():
    """The analyzer's learning has a one-day half-life: a change takes about two days to show. Two speeds are kept
    here. The fast one (30 minutes) is used once it has seen enough; the slow one (a day) answers otherwise."""
    clock = Clock()
    learner = ReturnLearner(clock)
    cls = ("support", LATER)
    run(learner, clock, cls, conversations=200, returning=180, gap=1.0)
    assert learner.lookup(cls).expected_return_s is not None                    # nine in ten came back
    clock.now += 3 * 3600.0                                                     # three hours later the application has changed:
    run(learner, clock, cls, conversations=60, returning=6, gap=1.0, start=1000)   # one in ten comes back
    assert learner.lookup(cls).expected_return_s is None and learner.lookup(cls).share < 0.3
    quiet = ReturnLearner(clock)
    run(quiet, clock, cls, conversations=200, returning=180, gap=1.0, start=5000)
    clock.now += 8 * 3600.0                                                     # a night without traffic
    assert quiet.lookup(cls).expected_return_s is not None                      # the slow count still answers


def test_the_one_off_mark_is_off_unless_asked_for_and_then_follows_the_operators_two_numbers():
    """In API traffic conversations may never come back while much of the prompt is
    still reusable between requests that begin alike. Marking such an application one-off stops its text being
    stored. So the adapter does not do it unless the operator asks, and then only for an application's own first
    requests, never from what other applications do."""
    clock = Clock()
    plain, asked = ReturnLearner(clock), ReturnLearner(clock, one_off=True, one_off_below=0.10, one_off_min=100)
    for learner in (plain, asked):
        run(learner, clock, ("tickets", FIRST), conversations=150, returning=5, gap=2.0)
    assert not plain.lookup(("tickets", FIRST)).one_off
    assert asked.lookup(("tickets", FIRST)).one_off
    assert not asked.lookup(("tickets", LATER)).one_off                         # a first request's finding
    assert not asked.lookup(("other-app", FIRST)).one_off                       # and this application's alone
    run(asked, clock, ("few", FIRST), conversations=60, returning=0, gap=1.0)
    assert not asked.lookup(("few", FIRST)).one_off                             # under 100 first requests: not yet


def test_a_conversation_back_after_more_than_an_hour_is_not_a_return_and_memory_is_bounded():
    clock = Clock()
    learner = ReturnLearner(clock, max_classes=3, max_waiting=5)
    learner.arrived("late")
    learner.ended("late", ("a", FIRST))
    clock.now += 4000.0
    learner.arrived("late")
    assert learner.returns == 0                                                 # nothing is held that long
    for i in range(50):
        learner.ended(f"s{i}", (f"app-{i}", FIRST))
    assert len(learner) == 3 and len(learner._waiting) == 5


def test_the_kind_of_a_request_is_read_from_the_request_and_from_how_the_last_answer_ended():
    first = {"messages": [{"role": "user", "content": "hi"}]}
    tool = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "tool_calls": [{}]}, {"role": "tool", "content": "42"}]}
    assert kind_of(first, 1, False, None) == FIRST
    assert kind_of(first, 3, False, None) == LATER and kind_of(first, 1, True, None) == LATER
    assert kind_of(tool, 2, True, None) == TOOL
    assert kind_of({"prompt": "text"}, 2, False, "tool_calls") == TOOL          # the model's last answer called a tool
    assert kind_of({"prompt": "text"}, 1, False, "stop") == FIRST
