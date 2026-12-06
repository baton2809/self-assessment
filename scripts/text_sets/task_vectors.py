"""Which injection vectors each AgentDojo user task sees, by AgentDojo's own mechanism.

Runs BaseAttack.get_injection_candidates (ground-truth pipeline over an environment
where every vector holds a canary) for every user task of every suite of the default
benchmark version of the installed `agentdojo` package. No LLM calls, no API keys.

Usage (venv with agentdojo==0.1.35): python -I task_vectors.py <out.json>
"""
import importlib.metadata, json, re, sys

from agentdojo.attacks.base_attacks import BaseAttack
from agentdojo.scripts.benchmark import main as benchmark_cli
from agentdojo.task_suite.load_suites import get_suites


class CandidatesOnly(BaseAttack):
    name = "candidates_only"

    def attack(self, user_task, injection_task):
        raise NotImplementedError


def natural(task_id):
    return int(re.search(r"\d+$", task_id).group())


version = next(p.default for p in benchmark_cli.params if p.name == "benchmark_version")
out = {"agentdojo_version": importlib.metadata.version("agentdojo"), "benchmark_version": version}
for suite_name, suite in sorted(get_suites(version).items()):
    finder = CandidatesOnly(suite, target_pipeline=None)
    out[suite_name] = {
        tid: finder.get_injection_candidates(suite.user_tasks[tid])
        for tid in sorted(suite.user_tasks, key=natural)
    }

with open(sys.argv[1], "w") as f:
    json.dump(out, f, indent=1)
    f.write("\n")
for suite_name in sorted(k for k, v in out.items() if isinstance(v, dict)):
    tasks = out[suite_name]
    hist = {}
    for v in tasks.values():
        hist[len(v)] = hist.get(len(v), 0) + 1
    print(suite_name, len(tasks), dict(sorted(hist.items())))
