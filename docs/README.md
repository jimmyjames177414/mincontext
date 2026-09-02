# Documentation

| Page | What it covers |
|---|---|
| [trace-format.md](trace-format.md) | The two input formats, and how a context becomes a unit tree |
| [predicates.md](predicates.md) | Defining "this is the bug" so a machine can check it |
| [extending.md](extending.md) | The three extension points: providers, predicates, loaders |
| [cxs-conformance.md](cxs-conformance.md) | What MinContext claims about CXS v0.1, and where it interprets the spec |

The reasoning behind the oracle lives in the module that implements it,
`src/mincontext/oracle.py`, and the reduction order lives in
`src/mincontext/reduce/hierarchical.py`. Both are written to be read.

For what is and is not novel about this project, see [`NOVELTY.md`](../NOVELTY.md) in the repo
root. It names the prior art and lists claims this project must never make.
