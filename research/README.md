# Durable Tasklets research controller (prototype)

This is a local durable queue for explicitly specified experiments, not yet an autonomous research agent. It does not publish to Flywheel, verify a Flywheel preregistration, generate Pi/OpenCode proposals, enforce GPU or dollar budgets, verify model layer/parameter counts, or validate dataset disjointness. Do not use it as an unattended scientific campaign until these integrations are implemented and tested. A `protocol_node_id` in a submitted spec is an unverified reference. Register and check the protocol in Flywheel yourself before submission.

The controller accepts arbitrary local command argument arrays. Run only trusted, reviewed specs in an appropriate execution environment. It does not sandbox commands. Inputs and outputs should be on persistent storage, not `/tmp`. A stable copy of this repository, installed dependencies, datasets and a GPU are required by the actual Tasklets commands. Set explicit train, validation and test identifiers; distinct names do not prove disjoint samples. `mean_primary_accuracy` is a candidate ranking metric, not evidence of replication.

## Commands

After installing the project in its configured environment, `uv run research --help` exposes the console entry point. For the standard-library-only prototype, use `uv run --no-project python -m research.cli --help` to avoid syncing the full training environment. The full training dependencies are still required for real experiments.


```
python -m research.cli --db /persistent/location/state.sqlite init campaign.json
python -m research.cli --db /persistent/location/state.sqlite submit CAMPAIGN job.json
python -m research.cli --db /persistent/location/state.sqlite run CAMPAIGN --background
python -m research.cli --db /persistent/location/state.sqlite status CAMPAIGN
python -m research.cli --db /persistent/location/state.sqlite steer CAMPAIGN 'Investigate sorting failures'
python -m research.cli --db /persistent/location/state.sqlite events CAMPAIGN
python -m research.cli --db /persistent/location/state.sqlite pause CAMPAIGN
```

Pause is cooperative between command steps: it does not signal a running trainer or force a checkpoint. Start the worker again with `run` to resume queued steps. Instructions are recorded as events but there is currently no coordinator to consume them automatically. Completed command steps are not rerun.

If a worker dies with a running or launching step, starting it again marks the job `recovery_required`. The previous PID must no longer be alive; if a PID was not recorded, manually verify no command is running and pass `--confirm-no-process`. Only then use `recover JOB --action resume` (a declared resume command and existing checkpoint path are required) or `--action restart` (if the step declared restart). Restart may repeat work, so use it only with an idempotent step. Checking existence of a checkpoint is not a completeness or compatibility validation. The owner must validate the checkpoint and its trainer's resume behavior; this prototype does not verify random, optimizer or data-loader state. PID reuse may make recovery conservatively fail. There is a small ambiguous window between launching a command and recording its PID, and the controller deliberately asks for reconciliation there. Never run multiple workers against copies of the same database on different machines; the local lock is not distributed.

## Input examples

Campaign JSON:

```json
{"num_layers": 2, "tasks": ["counting", "multi-recall", "modular-addition", "sorting"], "splits": {"train": "train-v1", "validation": "validation-v1", "test": "test-v1"}, "baseline_commit": "REPLACE", "evaluation_protocol": "REPLACE", "objective": "mean_primary_accuracy", "max_experiments": 10}
```

Job JSON. Replace every placeholder with a real, reviewed command and absolute persistent paths:

```json
{
  "hypothesis": "Falsifiable single change",
  "protocol_node_id": "FLYWHEEL_NODE_ID",
  "candidate_commit": "CANDIDATE_COMMIT", "control_commit": "CONTROL_COMMIT",
  "success_criterion": "Pre-registered success criterion",
  "rejection_criterion": "Pre-registered rejection criterion",
  "seeds": [42],
  "workdir": "/persistent/repo",
  "artifact_dir": "/persistent/experiments/example",
  "steps": [{"argv": ["python", "your_reviewed_command.py"], "recovery": "manual"}]
}
```

For checkpoint recovery, a step may declare `"recovery": "resume"`, `"checkpoint": "/persistent/path/to/checkpoint"` and `"resume_argv": ["..."]`. A `restart` step reruns its `argv` after explicit recovery. A `manual` step is never automatically requeued. Each command writes a separate attempt log. A nonzero exit is recorded as failed; it never becomes a score.

The `research.evaluate.aggregate` function reads one CSV per Tier-0 task from `tasklets.evaluate`, requires one row each and checks task, split and finite score. Integration into an actual paired experiment runner is still required.
