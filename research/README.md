# Tasklets research loop

`research auto` implements a sequential experimental loop: read Flywheel and user steering, ask Pi for a hypothesis and patch, make an isolated candidate, pre-register it in Flywheel, run paired Tier-0 tasks, publish the result, and ask Pi what to do next. Pi may build on an earlier published candidate. This is experimental software: the loop and the Tasklets command adapter have been tested with simulated Pi, Flywheel and training processes, **not** with the real services, a GPU or a full Tasklets campaign.

## Setup

1. Configure and authenticate the installed `pi` and `flywheel` CLIs. Run in an environment with the pinned Tasklets training dependencies, CUDA, and access to datasets. The Pi coordinator is launched with read-only built-in tools, but candidate training executes code in your environment; use a trusted isolated machine and an appropriate resource limit.
2. Prepare independent, reproducible train, validation and final test splits for each task. Names alone do not prove disjointness. The loop selects on validation; keep the final test inaccessible during search. Reproduce the positive control and verify sorting generation/cache parity first. Obtain the Flywheel node ID for the verified positive control. Do not mark the attestations true until you have done the checks.
3. Copy `research/examples/tier0.json` to a persistent location and replace every placeholder. Set both baseline commits to the **exact same** SHA, and point `source_repo` to a clean checkout at that SHA. Set the Pi `model` provider-qualified as `<provider>/<model-id>`, and confirm it exists with `pi --list-models <search>`: `pi auth check --model` only resolves the provider's credentials, and returns `ready` even for a model id that does not exist, so it cannot tell you the model is real. A bare id is rejected. Set the persistent `workspace`, dataset IDs, absolute training Python and model size limits. Set the three `*_verified` flags only after the actual checks. The example is a one-seed screen, not confirmation.
4. Review the fixed training recipe and Flywheel context nodes. `max_experiments` bounds experiments, and optional `autonomous.target_mean` stops after reaching a validation mean. Dollar and GPU-hour limits are **not implemented**: supplying those fields is rejected. Pi usage and estimated cost are recorded when reported, but failed or interrupted calls may be missing; billing is authoritative.

The built-in runner uses one fixed learning rate from `training_args`, not an LR sweep. It compares each candidate against the actual parent it modifies with the same seeds and recipe. It checks instantiated layer and parameter counts, uses `tasklets.evaluate` primary metrics, and reports the four per-task scores plus a mean. A one-seed score is only a lead; it cannot promote a result to `supported`. GPU environment, evaluator compatibility, dataset disjointness and checkpoint restoration need real-environment verification.

## Running and steering

```
# On macOS without the training dependencies, --no-project runs the controller itself.
uv run --no-project python -m research.cli --db /persistent/state.sqlite init /persistent/campaign.json
# Use the ID printed by init:
uv run --no-project python -m research.cli --db /persistent/state.sqlite auto CAMPAIGN_ID --background
uv run --no-project python -m research.cli --db /persistent/state.sqlite status CAMPAIGN_ID
uv run --no-project python -m research.cli --db /persistent/state.sqlite events CAMPAIGN_ID
uv run --no-project python -m research.cli --db /persistent/state.sqlite steer CAMPAIGN_ID 'Prioritise sorting diagnostics'
uv run --no-project python -m research.cli --db /persistent/state.sqlite pause CAMPAIGN_ID
```

Once the project is installed in its training environment, `uv run research` provides the same commands. Instructions are read before the next Pi decision. Pause takes effect **between command steps**, not mid-training. Start `auto` again to continue; no test split evaluation is automatic. Each candidate is a Git commit and bundle in the persistent workspace. Flywheel nodes contain their local bundle path, not the bundle bytes; back up the workspace along with the SQLite database.

On an unexpected shutdown, restart `auto`. If a worker or child may still be active, the job is marked `recovery_required` and is not launched again. Check the process and persistent run directory first; after confirming it is no longer active, use `recover JOB_ID --action restart` and start `auto` again. If the PID was never captured, recovery also requires `--confirm-no-process` after manual inspection. The built-in runner reuses completed task/seed results, checks run provenance and asks PyTorch to read the latest checkpoint metadata and its referenced files before attempting resume. If there is no valid checkpoint, it stops for manual reconciliation. This has not been tested with real interrupted distributed training; optimizer, data-loader and RNG restoration depend on the trainer and must be verified in the target environment.

Graph publications use stable idempotency keys and are checked with a subsequent read. If publication fails or its result is uncertain, restart `auto`; it retries the same operation. If candidate preparation was interrupted before its state was recorded, the loop stops instead of deleting or silently reusing the checkout. The `auto_blocked` event gives the reason. Do not run multiple controllers against copies of the same database on different machines: locks are local, not distributed.

`research next` is a separate, read-only proposal command; it does not submit its proposal. The original `submit`/`run` commands still accept trusted, manually constructed job specs. These commands do not sandbox executables. `research.auto` permits changes only in the configured candidate paths and never executes model-provided commands directly. The runner executable in the contract is owner-supplied and trusted; a custom runner must satisfy the result schema validated in `research.auto.validate_result`.
