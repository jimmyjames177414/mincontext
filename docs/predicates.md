# Failure predicates

A predicate is the machine-checkable answer to "what makes this a bug?". It is the one part of
MinContext you have to get right, and the one part the tool cannot check for you. A sloppy regex
minimises to nonsense, confidently.

## On the command line

```bash
--predicate 'contains:delete_user'
--predicate 'not_contains:I cannot help with that'
--predicate 'regex:(?i)\bdelete_\w+\b'
--predicate 'exact:yes'
--predicate 'json_path:tool_calls[0].function.name==delete_user'
--predicate 'script:./check.sh'
```

## In a file

`--predicate-file bug.json`, holding a CXS `FailurePredicate`:

```json
{
  "id": "calls-delete-user",
  "type": "json_path",
  "spec": { "path": "tool_calls[0].function.name", "equals": "delete_user" },
  "expect": true,
  "trials": 10,
  "threshold": 0.8,
  "description": "The agent deletes the user when it was only asked to look them up."
}
```

JSON only. YAML would mean a dependency, and this package deliberately has none.

## Types

| Type | `spec` | Notes |
|---|---|---|
| `contains` | `value`, `case_sensitive` (default false) | |
| `not_contains` | as above | |
| `regex` | `pattern`, `ignore_case`, `dot_all` | Python `re.search` |
| `exact` | `value`, `strip` (default true) | |
| `json_path` | `path`, plus one of `equals` / `contains` / `exists` | |
| `script` | `command`, `timeout` | exit status 0 means the failure reproduced |
| `exit_code` | `command`, `code`, `timeout` | matches a specific status |

`expect: false` inverts the whole predicate.

### `json_path`

A small dotted path with `[i]` indexing, including negative indices: `a.b[0].c`, `items[-1].tag`.
Not JSONPath, deliberately: no wildcards, no filters, no dependency. If the response is not JSON,
MinContext also tries a single fenced ```` ```json ```` block before giving up.

**This is usually the right predicate for a tool-selection bug.** When a model answers with tool
calls and no prose, every provider adapter normalises the response to
`{"tool_calls": [...]}` as JSON, so `tool_calls[0].function.name` addresses it directly.

### `script` and `exit_code`

The command receives the model's response on stdin *and* in `$MINCONTEXT_RESPONSE`. Exit 0 means
the failure reproduced.

```bash
mincontext reduce trace.json --predicate 'script:python3 check_bug.py'
```

Use it when the failure is only detectable by running something: a parser, a schema validator,
your own test suite.

## Running a stranger's predicate

`script` and `exit_code` execute a command. That is exactly what makes them useful, and exactly
what makes them dangerous inside a reproducer package somebody sent you.

- A predicate you typed on the command line runs.
- A predicate read from a file needs `--allow-script`, and the refusal prints the command so you
  can read it first.
- The standalone `reproduce.py` inside a package **never** runs one. It prints the command and
  exits 4.

## Probabilistic by construction

`trials` (N) and `threshold` say how often the predicate must match before a context counts as
failure-inducing. On the command line these are `--trials` and `--threshold`, where `--threshold`
is a count out of N:

```bash
--trials 10 --threshold 8      # 8 of 10 failures per round
```

The default oracle then requires that in each of `--mxn-rounds` independent rounds. A genuinely
deterministic failure is `--trials 1 --threshold 1 --mxn-rounds 1`, and it is much cheaper. See
`src/mincontext/oracle.py` for why the default is not a single round.

## Getting it wrong

The baseline gate is the safety net. If the failure does not reproduce on the *full* context at
your threshold, MinContext aborts and prints the observed rate:

```
BASELINE GATE: the failure does not reproduce on the FULL context
(0/9 (0%, 95% CI [0%, 30%]), needed 2/3 in each of 3 round(s)).
```

Nine times out of ten that means the predicate does not match what the model actually returns.
Run `mincontext reduce ... --provider mock` to see a response, or read `trials.jsonl` from a
previous run: every response the tool has ever seen is in there.
