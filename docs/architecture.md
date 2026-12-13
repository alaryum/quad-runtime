# Following a task through QUAD

Take the [restart example](../quad_brain/demo.py). The original worker stops responding. Before assigning its task again, QUAD has to answer two different questions. Is anyone still responsible for the task? Could a previous request already have reached an external service?

## 1. Open the profile

[compose_profile](../quad_brain/ui/composition.py) registers 13 domains, including sessions, research, scheduling and dispatch. Each supplies two functions. A domain's `decide` checks a command against the current state and proposes events. Its `reduce` applies those events to build the next state.

[Runtime.submit](../quad_brain/runtime.py#L418) writes the command and its events to SQLite. Retrying the same command returns its recorded events. Reusing the ID with different contents fails. A failed update must also leave the command ID available for a valid retry.

- [Retry the same command, then change the payload](../tests/brain/test_runtime.py#L113)
- [Force a failure and verify transaction rollback](../tests/brain/test_runtime.py#L315)

## 2. Reassign the work

The demo submits `research.open` and `research.assign`, then moves its clock forward by 90 seconds. It reopens the same database and marks the first worker as disconnected.

[QuadOrganizationEngine.step](../quad_brain/engine.py#L6925) runs a coordination cycle. The [scheduling loop](../quad_brain/engine.py#L5290) uses the current assignments, eligible workers and [scheduling rules](../quad_brain/scheduling.py) to decide what can run. The trace shows the old assignment expiring before the next assignment opens.

```text
research.assignment_expired
scheduling.plan_decided
research.assigned
```

## 3. Decide whether to send

An assignment lease tracks responsibility for a task. A delivery claim tracks who can act on a particular message. They expire independently. Losing a lease alone tells us nothing about whether a message reached its destination.

The demo has no earlier outbound request to reconcile. For the ambiguous case, follow the [SQLite queue](../quad_brain/adapters/live.py) and its tests. The queue can wait for evidence of an earlier delivery before sending again. An old worker cannot report success under a claim that has since changed hands.

- [Delayed delivery evidence](../tests/brain/test_carrier_queue_v2.py#L368)
- [Claim renewal and stale reports](../tests/brain/test_carrier_queue_v2.py#L618)

## 4. Record the result and replay the log

The replacement worker writes its input and computation to the [artifact store](../quad_brain/artifacts.py) and returns a reference with its answer. [Reply handling](../quad_brain/engine.py#L2048) checks the incoming delivery before [applying the task result](../quad_brain/engine.py#L3161).

[Runtime.rebuild](../quad_brain/runtime.py#L740) reads the project's events in sequence and runs the reducers again. The demo compares all 13 resulting domain states with the snapshot taken before replay. This comparison covers database state. It cannot establish whether an external provider actually performed an action.

## One more case worth tracing

A downstream task needs the evidence from two previous contributions. The combined material may exceed the size limit for one message. The [context delivery test](../tests/brain/test_owner_outbound.py#L454) checks what the worker receives, acknowledges each part, then confirms the final task still refers to the same dependencies. It also checks that an unrelated result stays private and that reopening the upstream task invalidates access.
