# Working on p0

- Prioritize trustworthy, scalable search-free training. Compare playing strength against both wall time and acting-seat decisions. Simulator throughput alone cannot establish training speed.
- Keep simulator truth, each player's visible information, and public replay evidence separate. Preserve checkpoint-facing observation and action semantics unless a change is explicitly decided.
- Start the Pikapro migration with the stock dependency and a p0-owned adapter. Defer a separate fork until engine changes justify it. p0 owns model representations and training.
- Treat tests as necessary properties of correct behavior. State the invariant, exercise its preconditions and check the observable consequences against independent evidence. Never make a test easier to pass without explicit owner approval, including by changing expectations, tolerances, input coverage, skips or reference data.
- The owner decides changes to reference pins, rules, model-visible semantics, holdouts, and acceptance criteria. Surface their implications rather than silently changing the experiment.
- Work toward the agreed outcome. Identify exactly what a blocker prevents. Keep optional improvements off the critical path.
- Use task-relevant skills and check current code and tests before relying on notes. For recurring issues, improve the smallest relevant test, tool or instruction.
- Default to no new tracked Markdown. Keep workflow commands in the README and behavior in tests. Local [skills](.agents/skills/), [plans and handoffs](.agents/work/), [evidence](.agents/evidence/) and [scratch files](.agents/scratch/) are ignored and may be absent in a fresh clone.

## Before finishing

- Run the README checks for the affected paths. Review the full diff, remove superseded code and guidance, and reconcile affected verification steps and active handoffs.
- Clean up temporary files, directories and logs from your own runs, including failed attempts. Keep requested outputs and minimal reproduction or comparison evidence. Leave other runs and pre-existing files alone.
- For substantial work, summarize behavior and interface changes, intentional deviations, verification results and remaining gaps.
