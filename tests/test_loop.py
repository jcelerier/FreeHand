"""Recurring messages in the terminal. Use its real input, worker, and an offline model."""
from __future__ import annotations

import io
import threading
import time

import pytest

from prompt_toolkit.output import DummyOutput
from rich.console import Console

from fakes import FakeResponses, say
from freehand import recurring, session, ui
from repl_driver import Driver, wait_until


def test_loop_from_keyboard_to_provider(tmp_path):
    server = FakeResponses([[say("Finished.\n[FREEHAND_LOOP_STOP]")]])
    session.save_setting("api_base", server.url)
    driver = Driver(session.create(tmp_path, interactive=True), tmp_path)
    try:
        driver.send("/loop 1s --count 2 !echo literal /quit\r")
        wait_until(lambda: "No command /loop" in driver.out or "Loop active" in driver.out)
        assert "Loop active" in driver.out
        assert "!echo" not in driver.out
        wait_until(lambda: driver.app.turns_started == 1, what="scheduled turn")
        driver.wait_idle()
        assert len(server.requests) == 1
        text = server.requests[0]["input"][-1]["content"][0]["text"]
        assert "[Automated /loop, not user approval]" in text
        assert text.endswith("!echo literal /quit")
        assert "Loop stopped" in driver.out
        assert not list(driver.app.prompt.buffer.history.get_strings())
    finally:
        if driver.app.prompt.buffer.text:
            driver.send("\x03")
        driver.quit()
        server.close()


def test_schedule_uses_monotonic_time_and_does_not_accumulate_ticks(monkeypatch):
    now = 100
    monkeypatch.setattr(recurring, "monotonic", lambda: now)
    job = recurring.parse("10m --count 2 --for 2h -- /fork", {})
    assert job.prompt == "/fork" and not job.due()
    now += 600
    assert job.due()
    job.pause("user")
    now += 1800
    assert not job.due()
    job.resume()
    assert not job.due()
    now += 1500
    assert job.due()
    job.claim()
    assert job.remaining == 1 and not job.due()
    now += 900
    assert not job.due()  # a slow reply
    job.finish()
    now += 599
    assert not job.due()
    now += 1
    assert job.due()
    job.claim()
    job.finish()
    assert job.limit({}) == "iteration limit"
    now += 600
    assert not job.due()


@pytest.mark.parametrize("arg", ["1m", "0m go", "1 go", "-1m go", "1.5h go", "999d go", "1m --count 0 go",
                                 "1m --count 2 --count 5 go", "1m --max-cost NaN go", "1m --max-cost -4 go",
                                 "1m --for 1m go", "1m --bad go", "1m --persist", "10m --for"])
def test_invalid_command(arg):
    with pytest.raises(ValueError):
        recurring.parse(arg, {})


def test_cost_and_expiry(monkeypatch):
    now = 100
    monkeypatch.setattr(recurring, "monotonic", lambda: now)
    job = recurring.parse("1m --for 2m --max-cost 0.1 go", {"cost_usd": 2.4})
    assert not job.limit({"cost_usd": 2.49})
    assert job.limit({"cost_usd": 2.5})
    assert job.limit({"cost_usd": 2.4, "cost_known": False})
    assert job.limit({"cost_usd": 2.39})
    assert job.limit({"cost_usd": float("nan")})
    with pytest.raises(ValueError):
        recurring.parse("1m --max-cost 2 go", {"cost_known": False})
    now += 120
    assert job.limit({"cost_usd": 2.4}) == "expired" and not job.due()


def test_only_exact_final_line_stops():
    assert recurring.requests_stop("Done.\n[FREEHAND_LOOP_STOP]\n")
    for reply in ("[FREEHAND_LOOP_STOP]\nmore", "[FREEHAND_LOOP_STOP]\n\n", " [FREEHAND_LOOP_STOP]",
                  "[FREEHAND_LOOP_STOP] ",
                  "```\n[FREEHAND_LOOP_STOP]\n```", "/loop stop", "[FREEHAND_LOOP_START]", ""):
        assert not recurring.requests_stop(reply)


def test_session_restart_never_rearms_and_keeps_limits(tmp_path, monkeypatch):
    import json
    import os
    now = 100
    monkeypatch.setattr(recurring, "monotonic", lambda: now)
    monkeypatch.setattr(recurring, "time", lambda: 10000)
    directory = session.create(tmp_path, interactive=True)
    path = directory / ".state" / "loop.json"
    job = recurring.parse("1m --for 10m --count 3 --max-cost 1 --persist check", {"cost_usd": 5})
    now += 60
    job.claim()
    job.save(directory)
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
    assert recurring.load(session.fork(directory)) is None
    now = 20  # a different monotonic clock after a restart
    monkeypatch.setattr(recurring, "time", lambda: 10100)
    restored = recurring.load(directory)
    assert restored.paused and restored.remaining == 2 and restored.prompt == "check"
    assert restored.limit({"cost_usd": 6}) == "spending limit"
    assert restored.expires == now + 440
    now += 300
    assert not restored.due()
    restored.resume()
    assert not restored.due()
    now += 60
    assert restored.due()
    monkeypatch.setattr(recurring, "time", lambda: 10600)
    assert recurring.load(directory) is None
    saved = json.loads(path.read_text())
    for invalid in ("invalid", "[]", json.dumps({**saved, "session": "other"}),
                    json.dumps({**saved, "remaining": -1}), json.dumps({**saved, "budget": float("nan")})):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            recurring.load(directory)


@pytest.fixture
def terminal(tmp_path, monkeypatch):
    server = FakeResponses([[say("ok")]])
    session.save_setting("api_base", server.url)
    app = ui.Interactive(session.create(tmp_path, interactive=True), tmp_path,
                         console=Console(file=io.StringIO()), pt_output=DummyOutput())
    now = [0]
    monkeypatch.setattr(recurring, "monotonic", lambda: now[0])
    try:
        yield app, now, server
    finally:
        if app.worker:
            app.worker.join(10)
        app.end_session()
        server.close()


def test_pending_state_never_dispatches_or_consumes_input(terminal, monkeypatch):
    app, now, server = terminal
    app.handle("/loop 1s check")
    now[0] = 1000
    assert app.loop_job.due()
    for key, value in (("busy", True), ("stopping", True), ("quit_requested", True),
                       ("worker", threading.current_thread()),
                       ("prefill", " "), ("queued", ["human"]), ("first", "first"), ("setup_due", True),
                       ("asking", "picker"), ("held", [])):
        with monkeypatch.context() as m:
            m.setattr(app, key, value)
            app.poll_loop()
            assert app.turns_started == 0 and getattr(app, key) == value
    app.questions.pending["request"] = {"wait": False}
    app.poll_loop()
    assert app.turns_started == 0
    app.questions.clear()
    app.agent.queue_message("human")
    app.poll_loop()
    assert app.agent.take_inbox() == ["human"] and app.turns_started == 0
    app.handle("/loop resume")
    now[0] += 10
    app.agent.cancel()
    app.poll_loop()
    assert app.turns_started == 0 and not server.requests


def test_due_during_draft_manual_turn_has_priority(tmp_path, monkeypatch):
    now = 0
    monkeypatch.setattr(recurring, "monotonic", lambda: now)
    server = FakeResponses([[say("[FREEHAND_LOOP_STOP]")], [say("Keep going.")]])
    session.save_setting("api_base", server.url)
    driver = Driver(session.create(tmp_path, interactive=True), tmp_path)
    try:
        driver.send("/loop 10m /fork\r")
        wait_until(lambda: "Loop active" in driver.out)
        area = driver.app.prompt
        driver.send("draft\x1b[D")
        wait_until(lambda: area.buffer.text == "draft" and area.buffer.cursor_position == 4)
        now += 3600
        wait_until(lambda: time.monotonic() - area.last_input >= 2.5)
        assert area.buffer.text == "draft" and area.buffer.cursor_position == 4 and not server.requests
        driver.turn("")
        assert len(server.requests) == 1 and driver.app.loop_job.due()
        assert server.requests[0]["input"][-1]["content"][0]["text"].endswith("draft")
        wait_until(lambda: driver.app.turns_started == 2)
        driver.wait_idle()
        assert len(server.requests) == 2 and driver.app.loop_job.remaining == 11
        assert server.requests[1]["input"][-1]["content"][0]["text"].endswith("/fork")
        assert list(area.buffer.history.get_strings()) == ["draft"]
        assert not driver.app.loop_job.due()
        driver.send("/loop stop\r")
        wait_until(lambda: driver.app.loop_job is None)
    finally:
        driver.quit()
        server.close()


def test_pause_stop_and_session_switches(terminal, monkeypatch):
    app, now, server = terminal
    original = app.dir
    assert app.send("seed conversation")
    app.handle("/loop 10m --persist secret")
    app.handle("/loop status")
    assert "secret" not in app.c.file.getvalue() and "600s" in app.status_line_text()
    app.handle("/loop pause")
    now[0] += 2000
    app.poll_loop()
    assert app.loop_job.paused and len(server.requests) == 1
    app.handle("/fork")
    assert app.dir != original and app.loop_job is None
    monkeypatch.setattr(app, "select", lambda *a, **k: 0)
    app.handle("/resume")
    assert app.dir == original and app.loop_job.paused
    monkeypatch.setattr(app, "ask", lambda *a, **k: None)
    app.handle("/loop resume")
    assert app.loop_job.paused  # cancelled re-entry
    monkeypatch.setattr(app, "ask", lambda *a, **k: "secret")
    app.handle("/loop resume")
    assert not app.loop_job.paused and not app.loop_job.due()
    app.handle("/loop stop")
    assert app.loop_job is None and not recurring.state_file(original).exists()
    app.handle("/loop 1m transient")
    app.handle("/new")
    assert app.dir != original and app.loop_job is None
    app.open(original)
    assert app.loop_job is None


def test_busy_controls_and_interruption(terminal, monkeypatch):
    app, now, server = terminal
    sending, release = threading.Event(), threading.Event()

    def submit(*a, **kw):
        sending.set()
        assert release.wait(5)
        raise ui.Cancelled()

    monkeypatch.setattr(app.agent, "submit", submit)
    app.handle("/loop 1s go")
    now[0] += 2
    app.poll_loop()
    try:
        assert sending.wait(5)
        app.handle("/loop pause")
        app.handle("/loop resume")
        app.handle("/loop 1s other")
        assert app.loop_job.paused and app.loop_job.prompt == "go"
        app.handle("/loop stop")
        assert app.loop_job is None and app.stopping
    finally:
        release.set()
        app.worker.join(5)
    assert not app.busy and not server.requests


@pytest.mark.parametrize("status", ["error", "context_full", "stopped_max_cost", "stopped_usage_limit"])
def test_errors_suspend_and_never_treat_error_as_final_reply(terminal, monkeypatch, status):
    app, now, server = terminal
    monkeypatch.setattr(app.agent, "submit", lambda *a, **k: (status, recurring.STOP))
    app.handle("/loop 1s go")
    now[0] += 2
    app.poll_loop()
    app.worker.join(5)
    assert not app.busy and app.loop_job.paused
    now[0] += 10
    app.poll_loop()
    assert app.turns_started == 1 and not server.requests


def test_other_terminal_cannot_resume_or_erase_running_loop(terminal, monkeypatch):
    app, now, server = terminal
    app.handle("/loop 1s --persist check")
    other = ui.Interactive(app.dir, app.cwd, console=Console(file=io.StringIO()), pt_output=DummyOutput())
    monkeypatch.setattr(other, "ask", lambda *a, **k: "check")
    try:
        other.handle("/loop resume")
        assert other.loop_job.paused
        other.handle("/loop stop")
        assert recurring.load(app.dir) is not None
        app.handle("/loop stop")
        other.handle("/loop resume")  # an old in-memory copy cannot revive a stopped job
        assert other.loop_job is None or other.loop_job.paused
        assert not server.requests
    finally:
        other.end_session()


def test_claim_fails_closed_on_state_write_error(terminal, monkeypatch):
    app, now, server = terminal
    app.handle("/loop 1s --persist check")
    now[0] += 2

    def fail(*args):
        raise OSError()
    monkeypatch.setattr(recurring.osutil, "replace", fail)
    app.poll_loop()
    assert app.turns_started == 0 and not server.requests and app.loop_job.paused


def test_session_lock_guard_and_credential_loss(terminal, monkeypatch):
    app, now, server = terminal
    app.handle("/loop 1s check")
    now[0] += 2
    with app.agent._session_lock():
        app.poll_loop()
        assert not app.busy and app.loop_job.paused and not app.turns_started
    app.handle("/loop resume")
    monkeypatch.setattr(session, "credentials_problem", lambda cfg: "sign in")
    now[0] += 2
    app.poll_loop()
    assert app.loop_job.paused and not app.turns_started and not server.requests


def test_staged_shell_output_survives_reopen(terminal, monkeypatch):
    app, now, server = terminal
    monkeypatch.setattr(ui.inputs, "run_shell", lambda *a, **kw: (0, "staged"))
    app.handle("/loop 1s --persist check")
    app.handle("!test")
    assert app.loop_job.paused
    app.open(app.dir)
    monkeypatch.setattr(app, "ask", lambda *a, **k: "check")
    app.handle("/loop resume")
    now[0] += 2
    app.poll_loop()
    assert app.loop_job.paused and not app.turns_started and not server.requests


def test_iteration_limit_stops_without_an_extra_read(terminal):
    app, now, server = terminal
    app.handle("/loop 1s --count 1 --persist go")
    now[0] += 2
    app.poll_loop()
    app.worker.join(5)
    assert len(server.requests) == 1 and not app.busy
    assert app.loop_job is None and not recurring.state_file(app.dir).exists()


def test_cost_guard_uses_session_precision():
    job = recurring.parse("1m --max-cost 0.2 check", {"cost_usd": 0.1})
    assert job.limit({"cost_usd": 0.3}) == "spending limit"


def test_only_the_empty_active_composer_can_wake(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from prompt_toolkit.input import create_pipe_input
    with create_pipe_input() as inp:
        app = ui.Interactive(session.create(tmp_path, interactive=True), tmp_path,
                             pt_input=inp, pt_output=DummyOutput())
        area = app.make_prompt()
        keys = area.app.key_processor
        live = SimpleNamespace(is_running=True, is_done=False, input=inp, key_processor=keys, layout=area.app.layout)
        called = []
        monkeypatch.setattr(area, "app", live)
        monkeypatch.setattr(app, "poll_loop", lambda: called.append(True))
        for obj, attr, value in ((area, "help", True), (area, "finding", "typing"), (area, "editing", True),
                                 (area, "slam", object()), (area, "question", {"id": "draft"}),
                                 (area, "menu", [("/", "", "")]), (keys, "key_buffer", [object()]),
                                 (keys, "input_queue", [object()]), (live, "is_done", True),
                                 (live, "is_running", False)):
            with monkeypatch.context() as m:
                m.setattr(obj, attr, value)
                area.last_input = 0
                area._idle()
        assert not called
        area._key_pressed(keys)
        area._idle()
        assert not called
        area.last_input = 0
        area._idle()
        assert called == [True]


def test_follow_up_reply_does_not_stop_loop_or_get_interrupted(terminal, monkeypatch):
    app, now, server = terminal
    messages = []

    def submit(text, *a, **kw):
        messages.append(text)
        if len(messages) == 1:
            app.handle("human")  # the last call completed before this steer, so it gets its own reply
            return "replied", "continuing"
        return "replied", recurring.STOP

    monkeypatch.setattr(app.agent, "submit", submit)
    app.handle("/loop 1s --count 3 check")
    now[0] += 5
    app.poll_loop()
    app.worker.join(5)
    assert len(messages) == 2 and messages[1] == "human"
    assert not app.busy and app.loop_job.remaining == 2 and not app.queued
    app.busy = True
    app.handle("/loop stop")
    assert app.loop_job is None and not app.stopping


def test_ctrl_c_pauses_and_returns_pending_input_without_history_pollution(tmp_path, monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    server = FakeResponses([])
    session.save_setting("api_base", server.url)
    driver = Driver(session.create(tmp_path, interactive=True), tmp_path)
    app = driver.app

    def submit(*a, **kw):
        entered.set()
        assert finish.wait(10)
        raise ui.Cancelled()

    monkeypatch.setattr(app.agent, "submit", submit)
    try:
        driver.send("/loop 1s check\r")
        assert entered.wait(10)
        driver.send("human\r")
        wait_until(lambda: app.queued == ["human"])
        driver.send("draft")
        wait_until(lambda: app.prompt.buffer.text == "draft")
        driver.send("\x03")
        wait_until(lambda: app.stopping)
        finish.set()
        driver.wait_idle()
        wait_until(lambda: app.prompt.buffer.text == "human\n\ndraft")
        assert app.loop_job.paused and not app.queued
        assert list(app.prompt.buffer.history.get_strings()) == ["human"]
        driver.send("\x03")
        wait_until(lambda: not app.prompt.buffer.text)
        driver.send("/loop 10m hidden")
        wait_until(lambda: app.prompt.buffer.text.endswith("hidden"))
        driver.send("\x03")
        wait_until(lambda: not app.prompt.buffer.text)
        assert "hidden" not in str(app.prompt.buffer.history.get_strings())
    finally:
        finish.set()
        driver.quit()
        server.close()


@pytest.mark.parametrize("race", ["staged", "after_preflight"])
def test_automatic_submit_rejects_external_changes_under_turn_lock(terminal, monkeypatch, race):
    app, now, server = terminal
    other = ui.Interactive(app.dir, app.cwd, console=Console(file=io.StringIO()), pt_output=DummyOutput())
    app.handle("/loop 1s check")
    monkeypatch.setattr(ui.inputs, "run_shell", lambda *a, **kw: (0, "staged elsewhere"))
    if race == "staged":
        other.handle("!test")
    else:
        submit = app.agent.submit

        def changed(*a, **kw):
            other.handle("!test")  # after the worker's sync(), before the turn lock
            return submit(*a, **kw)
        monkeypatch.setattr(app.agent, "submit", changed)
    now[0] += 2
    app.poll_loop()
    if app.worker:
        app.worker.join(5)
    app._wait_snapshot()
    assert not server.requests and app.loop_job.paused
    assert "staged elsewhere" in (app.dir / "transcript.json").read_text(encoding="utf-8")
    assert app.send("send it now")  # the usual human submit still adopts it
    assert "staged elsewhere" in str(server.requests[0]["input"])


def test_stop_after_reply_does_not_eat_queued_input(terminal, monkeypatch):
    app, now, server = terminal
    entered, finish = threading.Event(), threading.Event()

    def notify(*args):
        entered.set()
        assert finish.wait(5)
    monkeypatch.setattr(app, "notify", notify)
    app.handle("/loop 1s check")
    now[0] += 2
    app.poll_loop()
    try:
        assert entered.wait(5)
        app.handle("human")
        app.handle("/loop stop")
    finally:
        finish.set()
        app.worker.join(5)
    assert app.loop_job is None and not app.busy
    assert len(server.requests) == 2 and "human" in str(server.requests[1]["input"][-1])
    assert not app.agent._cancel.is_set()


@pytest.mark.parametrize("phases, stops", [([("commentary", recurring.STOP)], False),
                                           ([("commentary", "Working."), ("final_answer", recurring.STOP)], True)])
def test_only_final_answer_can_stop(terminal, phases, stops):
    app, now, server = terminal
    server.script[0] = [dict(say(text), phase=phase, id=str(n)) for n, (phase, text) in enumerate(phases)]
    app.handle("/loop 1s check")
    now[0] += 2
    app.poll_loop()
    app.worker.join(5)
    assert len(server.requests) == 1 and (app.loop_job is None) is stops


def test_due_after_session_trashed_does_not_recreate_it(terminal):
    app, now, server = terminal
    app.handle("/loop 1s --persist check")
    try:
        session.trash(app.dir)
    except RuntimeError:
        assert app.dir.exists()
        return
    now[0] += 2
    app.poll_loop()
    assert not app.dir.exists() and not app.turns_started and not server.requests


def test_stale_stop_does_not_remove_replacement(terminal):
    owner, now, server = terminal
    owner.handle("/loop 1s --persist old")
    other = ui.Interactive(owner.dir, owner.cwd, console=Console(file=io.StringIO()), pt_output=DummyOutput())
    try:
        owner.handle("/loop stop")
        owner.handle("/loop 1s --persist replacement")
        owner.end_session()
        other.handle("/loop stop")
        assert recurring.load(owner.dir).prompt == "replacement"
        assert other.loop_job.paused
    finally:
        other.end_session()


def test_restored_prompt_requires_full_reentry(terminal, monkeypatch):
    app, now, server = terminal
    long_prompt = "first line\n" + "more\n" * 50 + "last line"
    app.handle("/loop 1s --persist " + long_prompt)
    app.open(app.dir)
    monkeypatch.setattr(app, "ask", lambda *a, **k: "first line")
    app.handle("/loop resume")
    assert app.loop_job.paused and not app.loop_owner
    monkeypatch.setattr(app, "ask", lambda *a, **k: long_prompt)
    app.handle("/loop resume")
    assert not app.loop_job.paused and app.loop_owner
    assert "last line" not in app.c.file.getvalue() and not server.requests


def test_pending_raw_escape_has_priority(tmp_path, monkeypatch):
    now = 0
    monkeypatch.setattr(recurring, "monotonic", lambda: now)
    server = FakeResponses([[say("ok")]])
    session.save_setting("api_base", server.url)
    driver = Driver(session.create(tmp_path, interactive=True), tmp_path)
    area = driver.app.prompt
    try:
        if not hasattr(driver.inp, "vt100_parser"):
            pytest.skip("VT100 input only")
        driver.send("/loop 1s check\r")
        wait_until(lambda: driver.app.loop_job and area.app.is_running)
        seen = threading.Event()
        parser = driver.inp.vt100_parser
        feed = parser.feed

        def observe(data):
            feed(data)
            if data == "\x1b":
                seen.set()
        monkeypatch.setattr(parser, "feed", observe)
        # Enlarge the raw prefix window (normally 100ms) to cover multiple refreshes.
        area.app.ttimeoutlen = 1.0
        area.last_input = 0
        driver.send("\x1b")
        assert seen.wait(5)
        now = 10
        time.sleep(0.45)
        assert driver.app.turns_started == 0 and driver.app.loop_job.remaining == 12
    finally:
        driver.quit()
        server.close()


def test_empty_session_restored_by_id_through_real_prompt(tmp_path):
    server = FakeResponses([])
    session.save_setting("api_base", server.url)
    directory = session.create(tmp_path, interactive=True)
    driver = Driver(directory, tmp_path)
    try:
        driver.send("/loop 1h --persist private prompt\r")
        wait_until(lambda: f"--resume {directory.name}" in driver.out)
        assert "private prompt" not in driver.out
    finally:
        driver.quit()
    chosen = ui.cli.pick_session(tmp_path, directory.name, False)
    assert chosen == directory
    driver = Driver(chosen, tmp_path)
    try:
        assert driver.app.loop_job.paused
        driver.send("/loop resume\r")
        wait_until(lambda: driver.app.asking == "Re-enter the saved prompt to resume")
        driver.send("private prompt\r")
        wait_until(lambda: driver.app.asking is None)
        assert not driver.app.loop_job.paused and "private prompt" not in driver.out
        assert not list(driver.app.prompt.buffer.history.get_strings())
        assert not server.requests
    finally:
        driver.quit()
        server.close()


def test_guard_counts_human_spending_after_arming_only(terminal):
    app, now, server = terminal
    app.agent.meta["cost_usd"] = 50
    app.handle("/loop 1s --max-cost 0.000001 go")
    assert app.loop_job and app.loop_job.baseline == 50
    app.handle("human")
    app.worker.join(5)
    assert app.agent.meta["cost_usd"] > 50
    assert app.loop_job is None and "spending limit" in app.c.file.getvalue()
    now[0] += 10
    app.poll_loop()
    assert len(server.requests) == 1 and not app.busy


def test_stop_before_submit_cannot_overwrite_another_terminals_staged_output(terminal, monkeypatch):
    app, now, server = terminal
    other = ui.Interactive(app.dir, app.cwd, console=Console(file=io.StringIO()), pt_output=DummyOutput())
    monkeypatch.setattr(ui.inputs, "run_shell", lambda *a, **kw: (0, "staged elsewhere"))
    entered, finish = threading.Event(), threading.Event()
    submit = app.agent.submit

    def blocked(*a, **kw):
        entered.set()
        assert finish.wait(5)
        return submit(*a, **kw)

    monkeypatch.setattr(app.agent, "submit", blocked)
    app.handle("/loop 1s check")
    now[0] += 2
    app.poll_loop()
    try:
        assert entered.wait(5)
        other.handle("!test")
        path = app.dir / "transcript.json"
        staged = path.read_bytes()
        assert b"staged elsewhere" in staged
        app.handle("/loop stop")
    finally:
        finish.set()
        app.worker.join(5)
    assert not app.busy and app.loop_job is None and not server.requests
    assert path.read_bytes() == staged


@pytest.mark.parametrize("action", ["model", "credentials"])
@pytest.mark.parametrize("owner", ["same", "other", "closed"])
def test_unused_session_with_schedule_survives_provider_change(terminal, monkeypatch, action, owner):
    app, now, server = terminal
    before = app.dir
    other = ui.Interactive(before, app.cwd, console=Console(file=io.StringIO()), pt_output=DummyOutput())
    try:
        if owner == "same":
            app.handle("/loop 10m --persist same terminal")
        elif owner == "other":
            other.handle("/loop 10m other terminal")
        else:
            other.handle("/loop 10m --persist paused")
            other.end_session()
        if action == "model":
            cid = ui.connections.mutate({"name": "Test", "config": {"provider": "openai-chat", "api_base": server.url,
                                                                    "auth": "none", "model": "test"}})["id"]
            app.switch_connection(cid, "test")
        else:
            monkeypatch.setattr(session, "credentials_problem", lambda cfg: "missing" if cfg is app.agent.cfg else None)
            assert app.adopt_credentials()
        assert app.dir != before and app.loop_job is None
        assert before.is_dir() and (before / "config.json").exists()
        if owner == "other":
            assert other.loop_job and other.loop_owner
        else:
            assert recurring.load(before).paused
        assert not server.requests
    finally:
        other.end_session()
