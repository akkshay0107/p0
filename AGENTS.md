# Working on p0

- Prioritize trustworthy, scalable search-free training. Compare playing strength against both wall time and acting-seat decisions; simulator throughput alone is not training speed.
- Keep simulator truth, each player's visible information, and public replay evidence separate. Preserve checkpoint-facing observation and action semantics unless a change is explicitly decided.
- Start the Pikapro migration with the stock dependency and a p0-owned adapter. Defer a separate fork until engine changes justify it. p0 owns model representations and training.
- Use the README for development commands and required checks. For consequential behavior or performance changes, use the appropriate reference and describe what the evidence does and does not establish.
- The owner decides changes to reference pins, rules, model-visible semantics, holdouts, and acceptance criteria. Surface their implications rather than silently changing the experiment.
- Use task-relevant skills. For a useful recurring lesson from a failure or correction, improve the smallest appropriate test, tool, skill, or decision record; remove superseded guidance. Do not create a record for every task.
- Local agent files live under [.agents/](.agents/), including [skills/](.agents/skills/), [work/](.agents/work/), [evidence/](.agents/evidence/), and [scratch/](.agents/scratch/). Browse filenames and open what the task calls for. Name new work files by subject and purpose. These directories are ignored and may be absent in a fresh clone.
