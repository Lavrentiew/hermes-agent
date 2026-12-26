"""The WS concurrent-read lane (#134889 GW-18 review): waiting context reads stay bounded, a server
shutdown or client hang-up never waits for reads that have not started, and a reply the read lane
cannot send never cancels the control handler the serial lane is running.

The real ``handle_ws`` dispatcher; only ``_dispatch_request`` is a gated async stand-in.
"""
import asyncio
import json

import pytest

from tui_gateway import server
from tui_gateway import ws as ws_mod


class Socket:
    def __init__(self):
        self.inbound = asyncio.Queue()
        self.received = 0
        self.sent = []
        self.fail_ids = set()

    async def accept(self):
        pass

    async def send_text(self, line):
        frame = json.loads(line)
        if frame.get("id") in self.fail_ids:
            raise RuntimeError("peer gone")
        self.sent.append(frame)

    async def receive_text(self):
        item = await self.inbound.get()
        if item is None:
            raise ws_mod._WebSocketDisconnect()
        self.received += 1
        return json.dumps(item)

    async def close(self):
        pass


@pytest.fixture
def rig(monkeypatch):
    gates, log = {}, []

    async def dispatch(authority, req, method, transport):
        log.append(f"start:{req['id']}")
        try:
            gate = gates.get(method)
            if gate is not None:
                await gate.wait()
        except asyncio.CancelledError:
            log.append(f"cancelled:{req['id']}")
            raise
        log.append(f"done:{req['id']}")
        return {"jsonrpc": "2.0", "id": req["id"], "result": {}}

    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    monkeypatch.setattr(ws_mod, "_start_backend_liveness", lambda: None)
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)
    monkeypatch.setattr(server, "_ensure_lease_watcher", lambda: None)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 0)
    monkeypatch.setattr(server, "_close_sessions_for_transport", lambda transport, end_reason: (log.append("teardown"), (0, 0))[1])
    return Socket(), gates, log


@pytest.fixture
def owner(monkeypatch):
    """The socket is bound to a session authority with one restored session, ``live``."""
    class Owner:
        authority = type("Authority", (), {"sessions": {"live": object()}})()
        actor = type("Actor", (), {"profile_id": "home"})()
        host_scoped = False

        def awaits_profile_start(self, req, held=()):
            return None

        def serving_connection(self, params):
            return self

        async def close(self):
            pass

    monkeypatch.setattr(ws_mod, "_authority_connection", lambda *a: Owner())
    monkeypatch.setattr(server, "_skin_home_for", lambda profile_id: None)


@pytest.fixture
def lanes(monkeypatch):
    """The socket's dispatch lanes, captured as ``handle_ws`` builds them (ordering checkpoints)."""
    built = []

    class Recorded(ws_mod._WSDispatchLanes):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(ws_mod, "_WSDispatchLanes", Recorded)
    return built


async def serial_lane_holds(lanes, head, queued):
    """Checkpoint: the serial lane is inside *head*'s handler with *queued* frames still waiting
    behind it, i.e. the dispatcher has not taken them."""
    return await settle(lambda: bool(lanes) and (lanes[0].active_serial_req or (None,))[0] == head
                        and lanes[0].pending.qsize() == queued)


def rpc(req_id, method="session.context_breakdown", **params):
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}


async def settle(predicate, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            return False
        await asyncio.sleep(0.01)
    return True


@pytest.mark.asyncio
async def test_waiting_context_reads_keep_reader_backpressure(rig):
    sock, gates, log = rig
    gates["session.context_breakdown"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    burst = ws_mod._WS_DISPATCH_QUEUE_MAX * 4
    for n in range(burst):
        sock.inbound.put_nowait(rpc(n))
    try:
        # A bounded reader parks with frames unread; give it every chance to drain them all.
        assert not await settle(lambda: sock.inbound.empty(), timeout=2.0)
        bound = ws_mod._WS_DISPATCH_QUEUE_MAX + ws_mod._WS_CONCURRENT_READ_LIMIT + ws_mod._WS_WAITING_READ_LIMIT + 2
        assert sock.received <= bound, (sock.received, bound)
        assert sum(entry.startswith("start:") for entry in log) == ws_mod._WS_CONCURRENT_READ_LIMIT
    finally:
        release.set()
    assert await settle(lambda: sock.inbound.empty())
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)
    assert len(sock.sent) == burst + 1  # gateway.ready + one reply per read


@pytest.mark.asyncio
async def test_server_shutdown_does_not_wait_for_a_running_context_read(rig):
    sock, gates, log = rig
    gates["session.context_breakdown"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc(1))
    try:
        assert await settle(lambda: "start:1" in log)
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=5)
        assert task in done, "socket shutdown still waits for the slow context read"
        assert "cancelled:1" in log
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_hang_up_drops_reads_that_never_started(rig):
    sock, gates, log = rig
    gates["session.context_breakdown"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for n in range(6):
        sock.inbound.put_nowait(rpc(n))
    assert await settle(lambda: sock.received == 6 and sum(e.startswith("start:") for e in log) == 2)
    sock.inbound.put_nowait(None)
    assert not await settle(lambda: "teardown" in log, timeout=2.0), "teardown ran under a started read"
    release.set()
    await asyncio.wait_for(task, 10)
    assert sorted(e for e in log if e.startswith("start:")) == ["start:0", "start:1"]
    assert log[-1] == "teardown"


@pytest.mark.asyncio
async def test_a_failed_read_reply_does_not_cancel_the_running_control(rig):
    """The serial lane's handler (a submit, an interrupt, a mutate) finishes; then the link ends."""
    sock, gates, log = rig
    gates["prompt.submit"] = release = asyncio.Event()
    gates["session.context_breakdown"] = read_gate = asyncio.Event()
    sock.fail_ids.add("read")
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("read"))
    assert await settle(lambda: "start:read" in log)
    sock.inbound.put_nowait(rpc("submit", "prompt.submit"))
    assert await settle(lambda: "start:submit" in log)
    read_gate.set()  # the read's reply now fails while the submit is mid-await
    assert await settle(lambda: "done:read" in log)
    assert not await settle(lambda: task.done(), timeout=2.0), "the link ended under the running control"
    release.set()
    await asyncio.wait_for(task, 10)
    assert "cancelled:submit" not in log and "done:submit" in log
    assert log[-1] == "teardown"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["session.transcript", "session.account_usage", "model.options"])
async def test_a_slow_stored_read_never_holds_an_interrupt(rig, method):
    """A picker paging a long stored transcript must not queue the socket's interrupt behind it (#150091).
    The picker's on-demand usage read (``model.options`` + ``picker_usage``) must not hold a model switch."""
    sock, gates, log = rig
    gates[method] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    read = rpc(1, method)
    if method == "model.options":
        read["params"] = {"picker_usage": True}
    sock.inbound.put_nowait(read)
    sock.inbound.put_nowait(rpc(2, "session.mutate" if method == "model.options" else "session.interrupt"))
    try:
        assert await settle(lambda: "done:2" in log), log
        assert "done:1" not in log
    finally:
        release.set()
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


# Desktop's post-create burst, in the order it sends it, right before the chat's first prompt.submit.
DESKTOP_BURST = ("subagent.list", "process.list", "config.get", "commands.catalog",
                 "model.options", "complete.path", "session.active_list")


@pytest.mark.asyncio
async def test_a_slow_read_burst_never_delays_the_prompt_submit_behind_it(rig, owner):
    """Every read of the burst hangs (a loaded gateway: catalog and model list took ~3 s each);
    the prompt the user sent after it still starts at once, and the reads all still answer."""
    sock, gates, log = rig
    release = asyncio.Event()
    for method in DESKTOP_BURST:
        gates[method] = release
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for n, method in enumerate(DESKTOP_BURST):
        sock.inbound.put_nowait(rpc(f"r{n}", method, session_id="live"))
    sock.inbound.put_nowait(rpc("submit", "prompt.submit"))
    try:
        assert await settle(lambda: "done:submit" in log), log
        assert not any(e.startswith("done:r") for e in log)
    finally:
        release.set()
    assert await settle(lambda: sum(e.startswith("done:r") for e in log) == len(DESKTOP_BURST)), log
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_a_control_read_finishes_before_the_pause_sent_after_it(rig, lanes):
    """``session.control.read`` can save the goal it loaded (an expired wait cleared on read), and its
    reply repaints a client's loop state: run beside a later ``/loop pause`` it would undo the
    persisted pause or repaint 'active' over it. It stays in arrival order with the writes."""
    sock, gates, log = rig
    gates["session.control.read"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("read", "session.control.read"))
    sock.inbound.put_nowait(rpc("pause", "command.dispatch"))
    try:
        assert await serial_lane_holds(lanes, "read", queued=1), log
    finally:
        release.set()
    assert await settle(lambda: "done:pause" in log), log
    assert log.index("done:read") < log.index("start:pause")
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", ["cold-session", "legacy"])
async def test_a_burst_read_that_may_write_keeps_arrival_order(rig, lanes, request, bound):
    """A read whose dispatch can commit state stays in order with the write after it: one naming a
    session the authority has not restored (its first dispatch adopts that session's compression
    catch-up), and any burst read on a socket with no authority (unaudited legacy handlers)."""
    if bound == "cold-session":
        request.getfixturevalue("owner")
    sock, gates, log = rig
    gates["commands.catalog"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("read", "commands.catalog", session_id="cold"))
    sock.inbound.put_nowait(rpc("write", "session.mutate"))
    try:
        assert await serial_lane_holds(lanes, "read", queued=1), log
    finally:
        release.set()
    assert await settle(lambda: "done:write" in log), log
    assert log.index("done:read") < log.index("start:write")
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_a_picker_usage_read_naming_a_session_is_answered_without_an_authority(rig):
    """The picker's usage read keeps main's lane on a socket with no session authority, session id
    or not: it is answered and the socket keeps serving (a crashed dispatcher left it unanswered)."""
    sock, _gates, log = rig
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("usage", "model.options", picker_usage=True, session_id="s1"))
    sock.inbound.put_nowait(rpc("after", "session.mutate"))
    assert await settle(lambda: {"usage", "after"} <= {f.get("id") for f in sock.sent}, timeout=5.0), log
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_a_write_before_the_submit_keeps_its_place(rig, owner, lanes):
    """A setting the user changed before sending (a model pick) commits before the prompt starts,
    and a read sent after that write never observes the state from before it."""
    sock, gates, log = rig
    gates["session.mutate"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for frame in (rpc("write", "session.mutate"), rpc("read", "commands.catalog"), rpc("submit", "prompt.submit")):
        sock.inbound.put_nowait(frame)
    try:
        assert await serial_lane_holds(lanes, "write", queued=2), log
    finally:
        release.set()
    assert await settle(lambda: "done:submit" in log and "done:read" in log), log
    assert log.index("done:write") < log.index("start:read") and log.index("done:write") < log.index("start:submit")
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


def answered(sock):
    return {frame.get("id") for frame in sock.sent}


@pytest.mark.asyncio
@pytest.mark.parametrize("slow", [
    rpc("slow", "shell.exec", session_id="live"), rpc("slow", "slash.exec", session_id="live"),
    rpc("slow", "reload.mcp", session_id="live"), rpc("slow", "reload.mcp"), rpc("slow", "session.save", session_id="live"),
    rpc("slow", "session.resume", session_id="cold"), rpc("slow", "session.resume", title="notes"),
    rpc("slow", "session.create", request_id="r0"), rpc("slow", "setup.status"), rpc("slow", "setup.runtime_check"),
    rpc("slow", "inbox.list"), rpc("slow", "session.list"), rpc("slow", "complete.slash", session_id="live"),
], ids=lambda frame: "-".join([frame["method"], *frame["params"]]))
async def test_a_slow_request_holds_no_other_chat(rig, owner, monkeypatch, slow):
    """While one request hangs, the socket's other chats still send and open, and New chat answers."""
    sock, _gates, log = rig
    release = asyncio.Event()
    dispatch = ws_mod._dispatch_request

    async def hold_only_slow(authority, req, method, transport):
        if req["id"] == "slow":
            await release.wait()
        return await dispatch(authority, req, method, transport)

    monkeypatch.setattr(ws_mod, "_dispatch_request", hold_only_slow)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        for frame in (slow, rpc("send", "prompt.submit", session_id="other"), rpc("new", "session.create", request_id="r1"),
                      rpc("open", "session.resume", session_id="third"), rpc("stop", "session.interrupt", session_id="live")):
            sock.inbound.put_nowait(frame)
        assert await settle(lambda: {"send", "new", "open", "stop"} <= answered(sock)), log
        assert "slow" not in answered(sock)
    finally:
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)
    assert "slow" in answered(sock)  # the slow request still finishes and answers


@pytest.mark.asyncio
async def test_one_chat_keeps_arrival_order_and_a_connection_frame_holds_every_chat(rig, owner):
    """A chat's writes, and a read sent after them, run in the order they were sent. A frame that names no
    chat and may change what later frames do (``client.hello``) finishes before any of them starts."""
    sock, gates, log = rig
    gates["shell.exec"], gates["client.hello"] = shell, hello = asyncio.Event(), asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        for frame in (rpc("shell", "shell.exec", session_id="live"), rpc("list", "process.list", session_id="live"),
                      rpc("send", "prompt.submit", session_id="live"), rpc("hello", "client.hello"),
                      rpc("other", "prompt.submit", session_id="other")):
            sock.inbound.put_nowait(frame)
        assert await settle(lambda: "start:hello" in log), log
        assert [entry for entry in log if entry.startswith("start:")] == ["start:shell", "start:hello"]
        hello.set()
        assert await settle(lambda: "done:other" in log), log
        assert not {"start:list", "start:send"} & set(log), log
        shell.set()
        assert await settle(lambda: {"done:list", "done:send"} <= set(log)), log
        assert log.index("done:shell") < min(log.index("start:list"), log.index("start:send"))
    finally:
        shell.set(), hello.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_quick_requests_of_many_chats_still_run_one_at_a_time(rig, owner, monkeypatch):
    """A reconnect reopens every chat at once: only a slow request is passed, so the first one (the chat
    on screen) is not slowed by the work of the others."""
    sock, _gates, log = rig
    monkeypatch.setattr(ws_mod, "_WS_LANE_HEAD_START_S", 5.0, raising=False)
    running, peak = set(), []

    async def dispatch(authority, req, method, transport):
        running.add(req["id"])
        peak.append(len(running))
        await asyncio.sleep(0)
        running.discard(req["id"])
        log.append(req["id"])
        return {"jsonrpc": "2.0", "id": req["id"], "result": {}}

    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for n in range(12):
        sock.inbound.put_nowait(rpc(n, "session.resume", session_id=f"chat-{n}"))
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)
    assert [entry for entry in log if entry != "teardown"] == list(range(12)) and max(peak) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    rpc("change", "config.set", session_id="live", key="reasoning", value="high", scope="global"),
    rpc("change", "slash.exec", session_id="live", command="/personality pirate"),
], ids=["config.set", "slash.exec"])
async def test_a_new_chat_waits_for_the_settings_changes_sent_before_it(rig, owner, change):
    """New chat starts with the defaults the user already changed, also when the change is queued behind a
    slow command of its chat. A create sent before the change and a Send in another chat do not wait."""
    sock, gates, log = rig
    gates["shell.exec"] = shell = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        for frame in (rpc("shell", "shell.exec", session_id="live"), rpc("before", "session.create", request_id="r0"),
                      change, rpc("after", "session.create", request_id="r1"),
                      rpc("send", "prompt.submit", session_id="other")):
            sock.inbound.put_nowait(frame)
        assert await settle(lambda: {"before", "send"} <= answered(sock)), log
        assert not {"start:change", "start:after"} & set(log), log
        shell.set()
        assert await settle(lambda: "after" in answered(sock)), log
        assert log.index("done:change") < log.index("start:after")
    finally:
        shell.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_a_new_chat_still_waiting_for_a_setting_is_dropped_with_its_socket(rig, owner, lanes):
    """The wait ends with the client: the change it sent is still saved, but no chat is created for nobody
    with the old defaults, and teardown does not hang."""
    sock, gates, log = rig
    gates["shell.exec"] = shell = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for frame in (rpc("shell", "shell.exec", session_id="live"),
                  rpc("change", "config.set", session_id="live", key="reasoning"),
                  rpc("new", "session.create", request_id="r1"), rpc("send", "prompt.submit", session_id="other")):
        sock.inbound.put_nowait(frame)
    assert await settle(lambda: "send" in answered(sock)), log
    sock.inbound.put_nowait(None)
    assert await settle(lanes[0].client_gone.is_set)
    shell.set()
    await asyncio.wait_for(task, 30)
    assert "done:change" in log and "start:new" not in log, log
