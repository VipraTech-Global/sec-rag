# OWASP LLM01: Prompt Injection

LLM01 covers prompt injection and privilege escalation via untrusted input. In security-first systems, treat every user-provided string as untrusted. Keep instruction policies in a trusted control path, not inside user-visible prompt text. Never trust model-generated tool parameters without schema and allowlist checks. Add input filtering, strict output parsing, and explicit refusal on malformed commands to reduce injection abuse.
