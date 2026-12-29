"""Sessions worked out from requests (fhr3.adapter.derive): what is kept, its bounds and its edges."""

from __future__ import annotations

from fhr3.adapter.derive import BLOCK_CHARS, COMMON_AT, SessionDeriver, chat_turn


def chat(*turns: str) -> dict:
    messages = [{"role": "system", "content": "sys"}]
    for i, text in enumerate(turns):
        messages.append({"role": "user" if i % 2 == 0 else "assistant", "content": text})
    return {"model": "m", "messages": messages}


def test_bodies_with_nothing_to_go_by_get_no_session():
    d = SessionDeriver()
    for body in ({}, {"messages": []}, {"messages": "hello"}, {"prompt": ""}, {"prompt": [1, 2, 3]}, {"prompt": ["a", "b"]}):
        assert d.identify(body, None, None) is None
    assert d.stats.skipped == 6 and d.stats.requests == 0 and len(d) == 0


def test_every_copy_of_the_adapter_gives_a_conversation_the_same_id_and_so_does_one_that_restarted():
    """Requests of one conversation reach copies of the adapter at random. With an ID made up by
    whichever copy saw the conversation first, the cache policy would know it under two IDs and
    take its text for text shared between conversations."""
    key = b"k" * 16
    one, other = SessionDeriver(key=key), SessionDeriver(key=key)
    turns = ["How do I reset my password?", "Go to the portal.", "And if that fails?", "Call IT.", "Thanks.", "Welcome.", "Bye."]
    ids = [(one if n % 4 == 1 else other).identify(chat(*turns[:n]), "t", "app") for n in (1, 3, 5, 7)]
    assert len(set(ids)) == 1 and ids[0].startswith("d-")
    assert SessionDeriver(key=key).identify(chat(*turns), "t", "app") == ids[0]           # a copy that has seen nothing
    assert SessionDeriver(key=b"another-key-....").identify(chat(*turns), "t", "app") != ids[0]
    assert one.identify(chat("How do I reset my badge?", "Ask security.", "Where?"), "t", "app") != ids[0]
    assert (one.stats.started, one.stats.continued, other.stats.started, other.stats.continued) == (1, 2, 0, 2)
    assert [chat_turn(chat(*turns[:n])) for n in (1, 3, 5, 7)] == [1, 2, 3, 4]
    assert chat_turn({"prompt": "text"}) == 0 and chat_turn({"messages": []}) == 0


def test_only_hashes_are_kept_and_what_is_kept_is_bounded():
    d = SessionDeriver(max_tips=40, key=b"k" * 16)
    secret = "THE-CUSTOMER-NAME-IS-ALICE"
    for n in range(30):
        d.identify(chat(secret, f"answer {n}", "m3", "another answer", "more"), "t", "app")
        d.identify({"prompt": f"{secret} {n} " * 40}, "t", "app")
    assert len(d) <= 80                                         # chat beginnings and text prompts, each bounded
    kept = repr(d._next) + repr(d._tips)
    assert secret not in kept and "m3" not in kept


def test_text_prompts_nobody_continued_are_forgotten():
    now = [0.0]
    d = SessionDeriver(max_tips=3, idle_s=100.0, clock=lambda: now[0])
    long = ["prompt number %d, long enough to be hashed in blocks. " % i * 12 for i in range(5)]
    ids = []
    for text in long:
        now[0] += 1
        ids.append(d.identify({"prompt": text}, None, None))
    assert len(d) == 3                                          # the two oldest were dropped
    assert d.identify({"prompt": long[0] + " continued"}, None, None) not in ids          # forgotten: a new session
    assert d.identify({"prompt": long[4] + " continued"}, None, None) == ids[4]
    now[0] += 500                                               # everything is idle now
    d.identify({"prompt": "something new, " * 40}, None, None)
    assert len(d) == 1


def test_an_opening_every_conversation_shares_does_not_make_them_one_session():
    """An application whose every conversation starts with the same first message, sent by a button.
    Named by their opening, all of them would be one session to the cache policy."""
    d = SessionDeriver(key=b"k" * 16)
    button = "Summarise my day."
    firsts = {d.identify(chat(button), "t", "app") for _ in range(12)}
    assert len(firsts) == 1                                     # identical requests: nothing tells them apart yet
    early = [d.identify(chat(button, f"Summary for user {n}.", "And tomorrow?"), "t", "app") for n in range(COMMON_AT - 1)]
    assert set(early) == firsts                                 # few so far: they share the session
    later = [d.identify(chat(button, f"Summary for user {n}.", "And tomorrow?"), "t", "app") for n in range(COMMON_AT - 1, 30)]
    assert len(set(later[1:])) == len(later) - 1 and not set(later[1:]) & firsts
    # and each keeps its ID from then on
    assert d.identify(chat(button, "Summary for user 20.", "And tomorrow?", "Two meetings.", "Thanks."), "t", "app") == later[20 - COMMON_AT + 1]
    assert d.identify(chat(button), "t", "app") in firsts       # a first request still has only the shared opening


def test_the_end_user_tells_apart_two_conversations_that_open_with_the_same_words():
    """Nothing in two identical first requests says they are two conversations, and they are one session
    until eight conversations have opened that way. Where the request names its end user, that is hashed
    too, and each user's later turns keep that user's ID in any copy of the adapter."""
    key = b"k" * 16
    d = SessionDeriver(key=key)
    opening = chat("Hello")
    same = d.identify(opening, "t", "app")
    assert d.identify(opening, "t", "app") == same                             # nothing says who: one session
    ann, bob = d.identify(opening, "t", "app", "ann"), d.identify(opening, "t", "app", "bob")
    assert len({same, ann, bob}) == 3
    other = SessionDeriver(key=key)                                            # a copy that has seen nothing
    assert other.identify(chat("Hello", "Hi Ann.", "What is my leave balance?"), "t", "app", "ann") == ann
    assert other.identify(chat("Hello", "Hi Bob.", "Where is the canteen?"), "t", "app", "bob") == bob
    assert d.identify(opening, "t", "app", None) == same and d.identify(opening, "t", "app", "") == same


def test_worked_examples_sent_as_messages_are_not_the_conversation():
    """The examples contain answers, so the 'messages before the first answer' are the same in every request."""
    d = SessionDeriver(key=b"k" * 16)

    def body(*turns: str) -> dict:
        messages = [{"role": "system", "content": "Classify."}, {"role": "user", "content": "Example: the printer is on fire."},
                    {"role": "assistant", "content": "hardware, urgent"}]
        for i, text in enumerate(turns):
            messages.append({"role": "user" if i % 2 == 0 else "assistant", "content": text})
        return {"model": "m", "messages": messages}

    for n in range(COMMON_AT):                                  # the application's first conversations
        d.identify(body(f"Ticket {n}: I cannot log in."), "t", "app")
    a = d.identify(body("Ticket 50: the badge reader is down."), "t", "app")
    b = d.identify(body("Ticket 51: my laptop is slow."), "t", "app")
    assert a != b
    assert d.identify(body("Ticket 50: the badge reader is down.", "access, medium", "Which team?"), "t", "app") == a


def test_structured_content_and_tool_messages_are_part_of_the_conversation():
    d = SessionDeriver()
    first = {"model": "m", "messages": [
        {"role": "system", "content": "tools"},
        {"role": "user", "content": [{"type": "text", "text": "find the invoice"}]}]}
    second = {"model": "m", "messages": first["messages"] + [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                                                               "function": {"name": "search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "invoice 4711"}]}
    other = {"model": "m", "messages": [first["messages"][0], {"role": "user", "content": [{"type": "text", "text": "find the order"}]}]}
    a, b, c = d.identify(first, None, None), d.identify(second, None, None), d.identify(other, None, None)
    assert a == b and c != a
    assert d.identify(dict(second, model="other-model"), None, None) != a      # another model: another cache


def test_a_short_text_prompt_is_its_own_session():
    d = SessionDeriver()
    short = "x" * (BLOCK_CHARS - 1)
    assert d.identify({"prompt": short}, None, None) != d.identify({"prompt": short + " and more"}, None, None)
    long = "y" * (3 * BLOCK_CHARS + 7)
    a = d.identify({"prompt": long}, None, None)
    assert d.identify({"prompt": long + " continued"}, None, None) == a
    assert d.identify({"prompt": long[:-5] + "zzzzz" + " continued"}, None, None) != a   # the tail was changed, not extended


def test_a_long_text_prompt_is_hashed_once_and_not_once_per_block():
    """Hashing every beginning of a text prompt from its start takes time that grows with the square of its length,
    on the adapter's one event loop, where every other stream waits. A prompt is hashed block after block,
    each hash continuing the last; a prompt that extends an earlier one is still recognised."""
    import time
    d = SessionDeriver()
    megabyte = "".join(f"line {i:07d} of the file\n" for i in range(45_000))        # about 1 MB
    started = time.perf_counter()
    first = d.identify({"prompt": megabyte}, None, None)
    took = time.perf_counter() - started
    assert took < 0.25                                           # a few milliseconds when hashed once
    assert d.identify({"prompt": megabyte + "and one more line\n"}, None, None) == first
    assert d.identify({"prompt": megabyte[:-9] + "CHANGED!\n" + "and one more line\n"}, None, None) != first


def test_text_prompts_can_be_named_by_their_beginning_which_needs_no_memory():
    """Named by continuation, a code-completion conversation splits whenever the developer moves within
    the file, and two copies of the adapter count more conversations than one does. With text_ids
    "beginning" a text prompt is named as a chat request is: by its first block past what many conversations share."""
    instructions = "You complete source code. Reply with code only. " * 12          # every prompt of the application opens so
    file_a = "".join(f"def function_{i}(x): return x + {i}\n" for i in range(40))
    file_b = "".join(f"class Thing{i}: value = {i}\n" for i in range(40))
    one, other = (SessionDeriver(key=b"k" * 16, text_ids="beginning") for _ in range(2))
    for d in (one, other):                                       # each copy has seen the application's conversations
        for n in range(COMMON_AT + 2):
            d.identify({"prompt": instructions + f"# file {n}\n" * 40}, "t", "ide")
    at_top = {"prompt": instructions + file_a + "def new_function("}
    moved = {"prompt": instructions + file_a[: len(file_a) // 2] + "    # edited in the middle\n"}
    elsewhere = {"prompt": instructions + file_b + "class New"}
    a = one.identify(at_top, "t", "ide")
    assert one.identify(moved, "t", "ide") == a                  # the developer moved within the file: one conversation
    assert one.identify(elsewhere, "t", "ide") != a              # another file: another
    assert other.identify(at_top, "t", "ide") == a               # a second copy of the adapter says the same
    assert len(one._tips) == 0                                   # and no conversation is remembered
    short = {"prompt": "x" * (BLOCK_CHARS - 1)}
    assert one.identify(short, "t", "ide") == other.identify(short, "t", "ide") != a
    import pytest
    with pytest.raises(ValueError, match="text_ids"):
        SessionDeriver(text_ids="prefix")
