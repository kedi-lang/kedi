# Models and Integrations { #agent-adapters }

Adapters translate Kedi's uniform prompt contract into a model framework or an
agent harness. A model call runs in direct mode (`> adapter:`, one request) or
in agent mode (`> agent:`, an agent run); see
[Direct and Agent Mode](../agentic-engineering/backend-selection.md).

## Agent Framework Adapters

Use `> adapter:` / Python `adapter=` for direct mode, or `> agent:` / `agent=`
for their agent loops:

| Shortname | Backend |
| --- | --- |
| `pydantic` | Pydantic AI |
| `langchain` | LangChain |

Framework adapters accept Kedi-defined tools and structured output directly.

## Agent Harness Adapters

Harnesses run agents only: use `> agent:` or Python `agent=`:

| Shortname | Backend |
| --- | --- |
| `claude` | Claude Agent SDK |
| `codex` | Codex App Server |
| `acp` | Generic stdio ACP agent |
| `a2a` | Remote Agent2Agent agent |

Harnesses are full agent processes with their own tools, sessions, sandboxing,
and permission models. Kedi maps what each protocol actually supports.

## Shared Adapter Contract

Every adapter provides async and sync paths for:

- `produce(...)`: a template plus structured output schema;
- `invoke(...)`: a raw prompt returning text.

It also declares `kind`, `shortname`, and `AdapterCapabilities`. Optional
protocols add profile overrides, tool registration, approvals, subagents,
compact artifacts, and stateful conversation handoff.

## Capability Negotiation

The [capability matrix](../reference/capability-matrix.md) is generated from
the built-in adapters' declared metadata and is the canonical support table.
Kedi checks required capabilities rather than silently emulating a missing
surface. For example, `>> ... [field]` requires structured output; a text-only
adapter must use raw capture instead:

```kedi
[answer] << Answer the question in plain text.
```

Transport modes, provider restrictions, native harness tools, and lifecycle
details are adapter-specific and remain documented on each adapter page.

## Choose a Backend

- Choose Pydantic for the broadest typed Python integration.
- Choose LangChain for LangChain models, middleware, and tool ecosystems.
- Choose Claude or Codex when a coding-agent harness and its native tools are
  part of the task.
- Choose ACP when driving an existing stdio ACP agent as a text harness.
- Choose A2A when orchestration stays local but an independently deployed agent
  owns execution, tools, and sandboxing.

## In This Section

**Selection**

- [Direct and Agent Mode](../agentic-engineering/backend-selection.md)
- [Models and Reasoning](../agentic-engineering/models-and-reasoning.md)
- [Capability Matrix](../reference/capability-matrix.md)
- [Codex Model Connections](codex-models.md)

**Framework Adapters**

- [Pydantic AI](pydantic-ai.md)
- [LangChain](langchain.md)

The former [DSPy runtime adapter](dspy.md) is an unmaintained external package.
GEPA still uses DSPy internally and works with the selected runtime adapter.

**Agent Harnesses**

- [Codex App Server](codex.md)
- [Claude Agent SDK](claude.md)
- [ACP Agents](acp.md)
- [A2A Cloud Agents](a2a.md)

**Decision Models**

- [TypeSafe Jev](typesafe.md)
- [Claims and Thresholds](jev-claims.md)
- [Criteria and Output Types](jev-criteria.md)
- [Finite Extraction](jev-extraction.md)
- [Decision Evidence](jev-evidence.md)
- [Tool Selection](jev-tools.md)
- [Generate, Evaluate, Route](jev-workflow.md)

**Extending Kedi**

- [Custom Adapters](custom-adapters.md)
- [Adapter Development](../adapter-development/index.md)
