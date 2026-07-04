# OWASP LLM03: Prompt Insecure Output Handling

LLM03 highlights insecure output handling, especially when structured actions are emitted by the model. Guardrails must include strict schemas, schema validation, and action allow-lists. Before executing any tool call, verify the call type and arguments against a policy engine. Do not execute arbitrary tool names or free-form user-provided payloads because one escaped JSON field can trigger harmful behavior.
