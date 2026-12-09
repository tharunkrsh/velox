# Both rule engines share one stage lifecycle

The reference engine and the vectorised engine used to implement the day-end stage machine twice. Every rule kind meant to touch both copies, and they had already drifted in small ways. We moved it into one module, `velox.domain.rules.lifecycle`. It is a transition table plus `day_end`, works on lanes, and the reference engine runs it with a single lane. Only the per-trade loop is still written separately in each engine.

The cost is that the parity tests no longer check the lifecycle independently: if the lifecycle is wrong, both engines are wrong in the same way. We accepted that trade, as `6a65af3` already did for `close_day`, `end_day` and `settle_day`. The lifecycle is checked in two ways instead:

- golden scenarios with hand-computed expectations, run through both engines;
- direct tests of the transition table (`tests/unit/test_lifecycle.py`). A transition the table does not list raises an error.
