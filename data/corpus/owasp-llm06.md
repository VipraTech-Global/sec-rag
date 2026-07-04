# OWASP LLM06: Sensitive Information Disclosure

LLM06 addresses sensitive data exposure. For retrieval systems, avoid returning hidden attributes such as secrets, PII, and internal credentials in generated text or tool output. Add policy filters before final response, redact tokens above policy thresholds, and keep citations so reviewers can verify that each factual line came from allowed source material.
