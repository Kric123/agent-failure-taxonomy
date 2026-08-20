# agent-failure-taxonomy

Agent evaluations report a pass rate. A pass rate tells you the run broke, not what to fix.

This attributes each failed run to the stage that caused it — **planning**, **tool selection**, **execution**, or **recovery** — because those need entirely different work.

```bash
pip install -e ".[dev]"
pytest                              # 28 tests
python examples/profile_demo.py     # the comparison below
```

## Two agents, one pass rate, opposite problems

```
Agent A                                 Agent B
runs 1000   success 57.8%               runs 1000   success 57.6%
------------------------------          ------------------------------
planning         56.9%  #########       planning          3.1%  #
tool_selection   31.8%  #####           tool_selection    4.7%  #
execution         5.5%  #               execution        15.3%  ###
recovery          5.9%  #               recovery         76.9%  ############
------------------------------          ------------------------------
Fix first: planning                     Fix first: recovery
```

**A** fails before it acts — it does not know what the task requires. Rewriting the tool descriptions would help it and do nothing for B.

**B** knows exactly what to do and gives up the moment a call errors. Surfacing errors in the loop would help it and do nothing for A.

A success rate says these two agents are equally good, and offers no way to choose what to work on.

## The four stages

| Stage | What it means | The usual fix |
|---|---|---|
| **Planning** | Never formed a viable approach, or ran everything cleanly and still failed | Prompt, tool descriptions, task decomposition |
| **Tool selection** | Called a tool the task never offered | Tighten tool names and descriptions, constrain the callable set |
| **Execution** | A call errored; the agent *did* try something else and still failed | Fix the tools, the argument schema, add backoff |
| **Recovery** | A call errored and the agent stopped, or repeated the identical call | Surface errors in the loop, require an explicit next action |

**Recovery versus execution is the distinction that matters most**, and almost no evaluation makes it. Both involve a tool error. Only one involves the agent being told something went wrong and ignoring it.

## The rules, and their precedence

Attribution is deterministic and the ordering is an opinion, stated rather than buried:

1. **Tool selection** — an unavailable tool was called. Checked first: hallucinating a tool is unambiguous evidence about the agent, whereas an error may say more about the tool.
2. **Planning** — a required tool was never attempted *and* no error explains the omission.
3. **Recovery** — a call failed and the agent neither retried differently nor continued.
4. **Execution** — a call failed, the agent adapted, and the run still failed.
5. **Planning** (fallback) — everything ran cleanly and the task still failed, so the approach was wrong.

Cases where two rules could fairly apply are pinned in `tests/test_classify.py` under **AMBIGUITY**, so changing the ordering breaks a test loudly instead of silently moving everyone's numbers.

## ⚠️ On the 100% accuracy figure

The synthetic generators produce traces whose true stage is known, and the classifier recovers **100%** of them. **That is not evidence the classifier is correct.**

The generator and the classifier were written from the same rules, so agreement between them is circular. What the number *does* establish: the rules are deterministic, self-consistent, and applied in the documented order — it is a regression guard. What it **cannot** establish: that these labels match how a human would label a real agent run. That requires human-labelled traces from a real agent, which this repo does not ship.

The test asserting it says so in its own name: `test_perfect_accuracy_is_not_evidence_of_correctness`.

## Usage

Any agent framework works, as long as a run can be expressed as a sequence of tool calls.

```python
from agentfail import Step, Task, Trace, classify, explain, profile

task = Task(
    name="lookup_and_book",
    required_tools=frozenset({"search", "book"}),
    available_tools=frozenset({"search", "book", "weather"}),
)

run = Trace(task, (Step("search"), Step("book", ok=False, error="401")), succeeded=False)

classify(run)   # Stage.RECOVERY
explain(run)    # "book failed (401) and the agent stopped"

print(profile(all_runs).summary())
```

`profile(...).share(stage)` reports shares of **failures**, not of runs, so a fleet at 95% success still gives a meaningful breakdown of the remaining 5%.

## Tests

28 tests. The ones carrying the argument:

- `test_perfect_accuracy_is_not_evidence_of_correctness` — states the limit of every other test here
- `test_recovers_injected_distribution` — five different injected mixes, each recovered within 3 points
- `test_error_outranks_an_incomplete_plan` — an agent that errored on step one is not a planning failure; it never got to attempt the rest
- `test_error_then_identical_retry_is_recovery` — repeating the same failing call is not adaptation
- `test_shares_are_of_failures_not_of_runs` — a 90%-success fleet still profiles its 10%

## Limitations

- **Validated only against synthetic traces.** See the section above. Real agent runs are messier and the rules have not been checked against human labels.
- **Single-agent, single-task.** Multi-agent handoffs and long-horizon tasks with sub-goals are not modelled.
- **No partial credit.** A run is a success or a failure; agents that achieve most of a goal are scored as failures with no distinction.
- **Precedence is a judgement call.** The ambiguity tests document where, but any team using this should decide whether the ordering matches how they think about their own agent.
- **`args` equality is exact.** An agent that varies an irrelevant argument between retries reads as having adapted when it has not.

## How this was built

Written with AI assistance (Claude), reviewed line by line before release. The design decision worth scrutinising is rule 3 versus rule 4 — treating "errored and gave up" as a *recovery* failure rather than an execution one. The argument is that the tool failing is not the agent's fault, but ignoring the failure is.

## License

MIT
