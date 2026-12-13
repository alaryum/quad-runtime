"""Delivery coverage using the roster recorded when the owner submitted the objective."""
from datetime import datetime


def dispatch_slo(baseline, dispatches, sends):
    if not baseline or not baseline.get("at"):
        return {"status": "no_intake_baseline"}
    start = datetime.fromisoformat(baseline["at"])
    roster = set(baseline.get("eligible_quadron") or ())
    if not roster:
        return {"status": "no_eligible_roster_at_intake", "intake_at": baseline["at"]}
    graph = {aid: set() for aid in sorted(roster)}
    confirmed = set()
    first = None
    for sent in sends:
        recipient = sent["recipient"]
        if recipient not in roster:
            continue
        record = dispatches.get(sent["delivery_id"]) or {}
        context = record.get("context") or {}
        task = context.get("task_id")
        if record.get("dispatch_kind") != "task" or not task:
            continue
        delay = (datetime.fromisoformat(sent["sent_at"]) - start).total_seconds()
        if delay < 0:
            continue
        first = delay if first is None else min(first, delay)
        if delay <= 480:
            graph[recipient].add(task)
            if sent.get("intake_at"):
                confirmed.add(recipient)
    # A pair is credited only once per recipient AND once per meaningfully distinct
    # task ID. Repeated attempts or assignments of the same work cannot pad coverage.
    matches = {}

    def assign(agent, visited):
        for task in sorted(graph[agent] - visited):
            visited.add(task)
            prior = matches.get(task)
            if prior is None or assign(prior, visited):
                matches[task] = agent
                return True
        return False

    for recipient in graph:
        assign(recipient, set())
    return {"status": "observed", "intake_at": baseline["at"], "eligible_quadron": len(roster),
            "first_carrier_ack_seconds": first, "within_180s": first is not None and first <= 180,
            "distinct_task_recipients_by_480s": len(matches),
            "intake_verified_recipients_for_sends_by_480s": len(confirmed),
            "missing_unique_task_ack": sorted(roster - set(matches.values()))}
