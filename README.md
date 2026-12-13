# QUAD

[![Tests](https://github.com/alaryum/quad-runtime/actions/workflows/tests.yml/badge.svg)](https://github.com/alaryum/quad-runtime/actions/workflows/tests.yml)

QUAD coordinates work across AI agents. It keeps track of who's working on each task, what evidence they returned and which decisions are still valid after a restart.

I built it to run research tasks that can outlast a single session. The hard part was deciding when to give a job to someone else. If a worker goes quiet, it might have stopped before doing any work, or it might have already sent a request.

## Try a restart

From a checkout with Python 3.12, run the following command. It uses the standard library and a temporary SQLite database.

```sh
python -m quad_brain demo
```

```text
Loaded 13 domains in a temporary SQLite profile.
Reopened profile after 90 seconds of simulated time. Original lease: expired.
Replacement: worker-b | executions: 1 | p95: 34 ms
State after replay: identical.
```

The [demo](quad_brain/demo.py) assigns a task to one worker and reopens the database after its lease expires. The scheduler chooses a replacement. A local Python function plays the second worker, calculates a percentile on sample data and saves the measurements as evidence. Finally, QUAD rebuilds its state from the event log and compares it with the original snapshot.

Use `python -m quad_brain demo --json` to see the sequence of events. The clock and workers are scripted. Scheduling, result validation, storage and replay run through the same code as the rest of the system.

## Where to start reading

| Question | Implementation | Test |
| --- | --- | --- |
| What survives a restart? | [SQLite event log and replay](quad_brain/runtime.py#L740) | [Reopen a profile](tests/brain/test_runtime.py#L90) |
| Who picks up an abandoned task? | [Engine scheduling loop](quad_brain/engine.py#L5290) | [Recovery from end to end](tests/brain/test_offline_demo.py) |
| Can a late worker overwrite a new claim? | [Delivery queue](quad_brain/adapters/live.py) | [Expired claims](tests/brain/test_carrier_queue_v2.py#L618) |
| Can a worker see unrelated results? | [Context archive](quad_brain/context_archive.py) | [Access to prerequisite evidence](tests/brain/test_owner_outbound.py#L454) |

[Follow a task through the code](docs/architecture.md) for a longer walkthrough. For a small, self-contained version of the delivery problem, see [QUAD Queue](https://github.com/alaryum/quad-queue).

## Run the tests

The restart test uses only the standard library. To run the full suite, install the test extra and use pytest. It collects both the unittest classes and the parametrized tests.

```sh
python -m unittest tests.brain.test_offline_demo -v
python -m pip install ".[test]"
python -m pytest -q tests
```

## Scope

This is a public snapshot of the working Python runtime. It includes the scheduler, event store, delivery queue, review and recovery logic, and tests. The desktop interface, live provider clients, account configuration and project histories stay outside this repository. The public history starts with this snapshot.

I developed QUAD with help from AI coding tools. The tests exercise local behavior. They don't measure the quality of a live model or guarantee exactly-once execution at an external service.
