# Vendored schemas

These files are **vendored copies**, not a dependency. Per CXS v0.1 ("Why a spec and not a
package"), projects in this family interoperate by reading and writing JSON files, never by
importing each other. Nothing here is installed at runtime; `mincontext` has zero runtime
dependencies.

| File | Object |
|---|---|
| `cxs/model-descriptor.schema.json` | `ModelDescriptor` |
| `cxs/context-unit.schema.json` | `ContextUnit` |
| `cxs/intervention.schema.json` | `Intervention` |
| `cxs/trial.schema.json` | `Trial` |
| `cxs/outcome.schema.json` | `Outcome` |
| `cxs/failure-predicate.schema.json` | `FailurePredicate` |
| `cxs/run-manifest.schema.json` | `RunManifest` |
| `mincontext-trace.schema.json` | MinContext's own input trace format (not part of CXS) |

`$id`s are URNs (`urn:cxs:0.1:trial`) rather than URLs. They are stable identifiers for local
`$ref` resolution; they are deliberately not fetchable, so validation never touches the network.
`tests/test_cxs_conformance.py` builds a `referencing.Registry` from these files and validates a
real offline run of the demo against them.

CXS v0.1 conformance is a claim about files. See `docs/cxs-conformance.md` for exactly which
claim this project makes and the one place it interprets the spec.
