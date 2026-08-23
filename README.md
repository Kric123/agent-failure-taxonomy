# agent-failure-taxonomy

Agent evaluations report a pass rate. A pass rate tells you the run broke, not what to fix.

This attributes each failed run to the stage that caused it — **planning**, **tool selection**, **execution**, or **recovery** — because those need entirely different work.

Then it was pointed at 1,000 real agent runs to find out whether the distinction survives contact with data.

---

## What it found on real agent runs

[`nebius/SWE-agent-trajectories`](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) publishes SWE-agent runs against real GitHub issues: every action, every environment response, and how the run ended. 1,000 of them, parsed with **zero traces dropped.**

```
831 failed runs
  planning         30.0%
  tool_selection    7.2%
  execution        61.0%   <-- the agent adapted, repeatedly, and still failed
  recovery          1.8%
```

**Agents thrash. They almost never quit.** The "errored and gave up" failure this repo treats as its most important category is *real but rare* — 1.8%. The dominant mode by a wide margin is an agent that hits an error, tries something else, hits another, tries something else, and runs out of road. If you are building agent tooling, surfacing errors more loudly is not the fix. There is no shortage of trying.

### The rule 3 / rule 4 boundary was challenged and survived

Recovery at 1.8% looked like a defect. The obvious suspect: `_adapted_after_error` returns True if **any** later step differs from the failed one, and these traces run to a median of 27 steps, so something always differs. That would make the recovery/execution split a measure of transcript length rather than behaviour.

Two alternative definitions were implemented and scored against **`exit_status`** — a label SWE-agent emits and none of these rules can see:

| definition of "adapted" | Cramér's V | χ² |
|---|---|---|
| **any later step differs** *(what this library does)* | **0.201** | 101.0 |
| any of the next three differs | 0.192 | 92.3 |
| the immediately next step differs | 0.178 | 78.9 |

**Both alternatives were worse.** And the length hypothesis is falsified directly — median steps by assigned stage are planning 12, execution 23, **recovery 25**. Recovery traces are *longer*, not shorter.

So recovery is rare because agents genuinely persist, not because the rule is broken. **The change was proposed, tested, and rejected on evidence.**

### Stage attribution carries real but modest information

| exit_status | planning | tool_sel | execution | recovery | n |
|---|---|---|---|---|---|
| submitted | 38% | 7% | 55% | 0% | 500 |
| submitted (exit_context) | 13% | 8% | 75% | 4% | 251 |
| exit_context | 37% | 6% | 46% | 11% | 35 |
| submitted_no_patch | 26% | 0% | 74% | 0% | 23 |
| early_exit | 32% | 16% | 42% | 11% | 19 |

`exit_context` and `early_exit` carry recovery at 11%, roughly six times the 1.8% base rate — the runs SWE-agent itself says ended by stopping are the runs these rules independently call recovery failures. Two labels agreeing that never saw each other.

**The honest headline is V = 0.20, which is a weak-to-modest association.** An earlier pass at n=300 showed `early_exit` at 40% recovery; at n=19 that fell to 11%. The flattering cell did not survive a larger sample and the aggregate number is the one to quote.

### Reproduce it

```bash
pip install -e ".[dev]" datasets
PYTHONPATH=src python studies/swebench/verify_traces.py    # what the release supports
PYTHONPATH=src python studies/swebench/adapter.py          # trajectories -> Trace
PYTHONPATH="src;studies/swebench" python studies/swebench/compare_rules.py
```

Streamed, not downloaded. No API key, no GPU.

---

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

**Recovery versus execution is the distinction that matters most**, and almost no evaluation makes it. Both involve a tool error. Only one involves the agent being told something went wrong and ignoring it. The SWE-agent study above is what that distinction looks like when a real system is measured: rare, and the boundary holds up.

## The rules, and their precedence

Attribution is deterministic and the ordering is an opinion, stated rather than buried:

1. **Tool selection** — an unavailable tool was called. Checked first: hallucinating a tool is unambiguous evidence about the agent, whereas an error may say more about the tool.
2. **Planning** — a required tool was never attempted *and* no error explains the omission.
3. **Recovery** — a call failed and the agent neither retried differently nor continued.
4. **Execution** — a call failed, the agent adapted, and the run still failed.
5. **Planning** (fallback) — everything ran cleanly and the task still failed, so the approach was wrong.

Cases where two rules could fairly apply are pinned in `tests/test_classify.py` under **AMBIGUITY**, so changing the ordering breaks a test loudly instead of silently moving everyone's numbers.

## Why the numbers are checkable

The synthetic generators produce traces whose true stage is known, and the classifier recovers **100%** of them. **That is not evidence the classifier is correct.**

The generator and the classifier were written from the same rules, so agreement between them is circular. What the number *does* establish: the rules are deterministic, self-consistent, and applied in the documented order — it is a regression guard. What it **cannot** establish: that these labels match a real agent run.

The test asserting it says so in its own name: `test_perfect_accuracy_is_not_evidence_of_correctness`.

**Breaking that circle is what `studies/swebench/` is for.** `exit_status` is produced by SWE-agent, derived from none of these rules, and available on every run — which makes it the first external check the taxonomy has had.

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

`studies/swebench/adapter.py` is a worked example of mapping a real framework onto this model, including the two places where the mapping is a judgement call rather than a fact.

## Tests

28 tests. The ones carrying the argument:

- `test_perfect_accuracy_is_not_evidence_of_correctness` — states the limit of every other test here
- `test_recovers_injected_distribution` — five different injected mixes, each recovered within 3 points
- `test_error_outranks_an_incomplete_plan` — an agent that errored on step one is not a planning failure; it never got to attempt the rest
- `test_error_then_identical_retry_is_recovery` — repeating the same failing call is not adaptation
- `test_shares_are_of_failures_not_of_runs` — a 90%-success fleet still profiles its 10%

## Limitations

**Of the SWE-agent study**

- **`.take(n)` reads the first n rows of a stream, which is not a random sample.** The resolved rate moved from 5.7% at n=300 to 16.9% at n=1,000, so absolute rates here are not population estimates. Comparisons *within* a sample remain valid; the headline shares should not be quoted as SWE-agent's true performance.
- **`required_tools` is a modelling choice, not a fact.** SWE-bench declares none. `{edit, submit}` is used on the argument that resolving an issue requires modifying a file and submitting a patch. This is the weakest link in the study and the honest place to attack it.
- **`available_tools` is inferred from the environment**, not from a spec — a command counts as unavailable exactly when the environment answered "command not found". SWE-agent permits arbitrary bash, so no closed whitelist exists.
- **Errors are detected from environment text.** Markers were chosen by measuring the corpus rather than by guessing, but `Error:` appears in 19.3% of observations and much of that is file content being displayed, so opening-line matching is used for most markers. Some misclassification is certain.
- **One agent framework, one model family, one benchmark.**

**Of the taxonomy**

- **Single-agent, single-task.** Multi-agent handoffs and long-horizon tasks with sub-goals are not modelled.
- **No partial credit.** A run is a success or a failure; agents that achieve most of a goal are scored as failures with no distinction.
- **Precedence is a judgement call.** The ambiguity tests document where, but any team using this should decide whether the ordering matches how they think about their own agent.
- **`args` equality is exact.** An agent that varies an irrelevant argument between retries reads as having adapted when it has not.

## How this was built

Written with AI assistance (Claude), reviewed line by line before release. The design decision worth scrutinising is rule 3 versus rule 4 — treating "errored and gave up" as a *recovery* failure rather than an execution one. The argument is that the tool failing is not the agent's fault, but ignoring the failure is. That argument was tested against real data and two rival definitions, and it held; the evidence is in `studies/swebench/compare_rules.py` and the result is above.

## License

MIT
