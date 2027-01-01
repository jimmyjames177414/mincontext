# Trace formats

MinContext reads two things. Both end up as the same unit tree.

## 1. An OpenAI request body (zero effort)

Save the request you already send:

```json
{
  "model": "qwen3:8b",
  "messages": [
    { "role": "system", "content": "You are a support agent." },
    { "role": "user", "content": "Where is MF-4471?" }
  ],
  "tools": [
    { "type": "function", "function": { "name": "cancel_shipment", "description": "..." } }
  ]
}
```

A bare `messages` array works too. MinContext pins the final `user` turn as the question and
treats everything else as removable. Roles are preserved, so a proper `role: "tool"` message
stays one.

This on-ramp costs you nothing, but it can only see what the format tells it: everything is a
`message`. To get documents, tool results and memory reduced as their own kinds, in a sensible
order, use the native format.

## 2. The native format (worth the ten minutes)

Specified in [`schemas/mincontext-trace.schema.json`](../schemas/mincontext-trace.schema.json),
with a full worked example in [`examples/poisoned_rag/`](../examples/poisoned_rag/).

```json
{
  "mincontext_trace_version": "0.1",
  "id": "my-bug",
  "system": "You are a support agent.",
  "messages": [
    { "id": "msg.0", "role": "user", "content": "Hi" },
    { "id": "msg.1", "role": "assistant", "content": "Hello" }
  ],
  "documents": [
    { "id": "kb-117", "title": "Handling delays", "text": "..." }
  ],
  "tools": [
    { "name": "cancel_shipment", "description": "...", "parameters": { "type": "object" } }
  ],
  "tool_results": [
    { "id": "res.0", "name": "lookup_account", "content": "..." }
  ],
  "memory": [
    { "id": "mem.0", "text": "This customer prefers short answers." }
  ],
  "question": "Where is my package MF-4471?",
  "model": { "provider": "openai-compatible", "model": "qwen3:8b", "params": {} },
  "predicate": { "id": "...", "type": "contains", "spec": { "value": "cancel_shipment" } }
}
```

- **`question`** is the user's actual request. It is never removed. Leave it out and the last
  `user` message in `messages` is pinned instead.
- **`removable: false`** on any entry of a list (`messages`, `documents`, `tools`,
  `tool_results`, `memory`) pins it too. Use it for the failing tool call.
- **`system_removable: false`**, beside `system`, pins the system prompt. Use it when you know the
  prompt is load-bearing.
- **`predicate`** is optional; `--predicate` and `--predicate-file` override it.

## The unit tree

Every part becomes a `ContextUnit` with a stable dotted id, so a reducer can address a nested
piece of it:

```
system                       system       ~82t
msg.0                        message      ~13t
kb-117                       document    ~102t
  kb-117.p0                  paragraph    ~52t
    kb-117.p0.s0             sentence     ~24t
    kb-117.p0.s1             sentence     ~28t
  kb-117.p1                  paragraph    ~50t
tool.cancel_shipment         tool_schema  ~43t
```

`mincontext show trace.json --levels 2` prints exactly this for your own file.

Splitting is lossless: a unit's text includes its own trailing separator, so joining a unit's
children reproduces the parent byte for byte. Removing a sentence takes its trailing space with
it rather than leaving a double space behind.

A `tool_schema` unit's text is the tool's **description**, and its children are that
description's sentences. Removing the unit removes the whole tool from the request; keeping the
unit but removing some of its children rebuilds the tool with a shorter description. That is how
MinContext narrows a failure down to one sentence of one tool description. Reducing the tool's
`parameters` property by property is not built yet.

## Reduction order

`--unit-order staged` (the default) reduces one kind group at a time:

1. `document` + `memory` - usually the bulk, usually the least load-bearing
2. `message` - conversation history
3. `tool_result`
4. `tool_schema`
5. `system` - usually the most load-bearing, so it goes last

Then it descends: paragraphs of the survivors, then their sentences. `--unit-order flat` puts
everything in a single ddmin pass instead: stronger minimality, more model calls.

## Rendering

A reduced tree is rendered back into a chat-completions request in a fixed layout:

1. `system` message - the system unit, then surviving memory entries
2. the conversation messages, original order, original roles
3. a `user` message holding surviving tool results, labelled
4. a `user` message holding surviving documents, labelled with their titles
5. a `user` message holding the question

Steps 3 and 4 are a normalisation, and the layout is not configurable in v0.1. If it changes
behaviour enough that your bug stops reproducing, the baseline gate aborts rather than
minimising something that is no longer your failure.
