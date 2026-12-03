"""At an admission frontier, service an already due fence or one ordinary cleanup step."""
def is_unconstrained_greedy(req):
    return (req.sampling_params is not None and req.sampling_params.temperature == 0
            and not req.abort_immediately and not req.use_structured_output)


def _typed(message, add):
    if message[0] != add:
        return False
    req = message[1][0]
    return bool(req.sampling_params and req.sampling_params.temperature > 0 and not req.abort_immediately)


def _siblings(engine, message, add):
    if not _typed(message, add):
        return False
    scope = getattr(message[1][0], "rtx_frontend_scope", 0)
    queue = engine.input_queue
    with queue.mutex:
        if not queue.queue:
            return bool(scope & 1)
        next_message = queue.queue[0]
        if not _typed(next_message, add):
            return False
        other = getattr(next_message[1][0], "rtx_frontend_scope", 0) // 2
        return bool(scope & 1 or (scope // 2 and other and scope // 2 != other))


def _state(engine):
    scheduler = engine.scheduler
    retained = bool(scheduler.requests or scheduler.has_unfinished_requests()
                    or scheduler.num_waiting_for_streaming_input)
    due = bool(scheduler.finished_req_ids or scheduler.deferred_frees or engine.batch_queue)
    idle = not (retained or due or scheduler.has_requests())
    return retained, due, idle


def dispatch(engine, msg, add, admit, retry=False):
    scheduler = engine.scheduler
    if (msg[0] != add or not engine.is_running() or scheduler.has_unfinished_requests()
            or scheduler.num_waiting_for_streaming_input):
        admit(engine, msg, add)
        return False
    sampled_burst = _siblings(engine, msg, add)
    # The previous response can reach the client before its last batch is reaped.
    return_to_dflash = (getattr(engine, "_cohort_owner", "dflash") == "mtp"
                        and is_unconstrained_greedy(msg[1][0]))
    if not (sampled_burst or return_to_dflash):
        admit(engine, msg, add)
        return False
    retained, due, idle = _state(engine)
    if not retained and due and scheduler.deferred_frees:
        if scheduler.deferred_frees[0][0] <= scheduler.processed_step_seq:
            scheduler._drain_deferred_frees()
            retained, due, idle = _state(engine)
    if not retry and not retained and due and engine.has_work():
        if getattr(engine, "_ingress_held", None) is not None:
            raise RuntimeError("Two pending FIFO heads")
        engine._ingress_held = (msg, add)
        return True
    engine._ingress_typed_ready = sampled_burst and idle and engine.is_running()
    try:
        admit(engine, msg, add)
    finally:
        engine._ingress_typed_ready = False
    return False


def resume(engine, admit):
    held = getattr(engine, "_ingress_held", None)
    if held is not None:
        engine._ingress_held = None
        msg, add = held
        dispatch(engine, msg, add, admit, retry=True)
