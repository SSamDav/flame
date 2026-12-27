"""Research loop for the tasklets project (flame, branch `tasklets`).

The loop proposes candidate hypotheses from the graph's own evidence and
ranks them, then stops. It never trains and never decides a claim: the
verifier (tools/tier0.py, tools/exp_run_baselines.py) and the pre-registered
bars stay the source of truth.

Division of labour, deliberately:
  * skill  = procedure  (.claude/skills/research-loop/SKILL.md)
  * script = guarantee  (this package: graph reads, agent calls, validation)
"""
