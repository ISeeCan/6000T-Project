from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from minisgl.message import AbortBackendMsg, BatchBackendMsg
from minisgl.scheduler import scheduler as scheduler_module

for inflight, finished, managed, duplicate in (
    (True, False, True, False), (True, False, False, True),
    (True, True, False, False), (False, False, True, False),
):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.deferred_aborts = set()
    req = Mock(uid=7)
    order = []
    scheduler.finished_reqs = {req} if finished else set()
    scheduler.prefill_manager = Mock()
    scheduler.prefill_manager.abort_req.return_value = None
    scheduler.decode_manager = Mock()
    scheduler.decode_manager.abort_req.side_effect = [req if managed else None, None]
    scheduler.cache_manager = Mock()
    scheduler.cache_manager.lazy_free_region.side_effect = nullcontext
    scheduler._free_req_resources = Mock(side_effect=lambda req: order.append("free"))
    scheduler.send_result = Mock()
    scheduler.metrics = Mock()
    batch = SimpleNamespace(reqs=[req])
    copy_done = Mock()
    copy_done.synchronize.side_effect = lambda: order.append("sync")
    msg = AbortBackendMsg(uid=7)
    batch_msg = BatchBackendMsg(data=[msg, msg]) if duplicate else msg
    with patch.object(scheduler_module, "logger"):
        scheduler._process_one_msg(batch_msg, batch if inflight else None)
    if inflight:
        assert order == [] and scheduler.deferred_aborts == {7}
        scheduler._process_last_data((SimpleNamespace(batch=batch), (None, [], copy_done)))
        assert order == (["sync"] if finished else ["sync", "free"]), order
        scheduler.send_result.assert_called_once_with([])
        scheduler.metrics.observe_token.assert_not_called()
        assert not scheduler.deferred_aborts
    else:
        assert order == ["free"], order
    scheduler.metrics.abort.assert_called()
print("Four cancellation regression cases passed")
