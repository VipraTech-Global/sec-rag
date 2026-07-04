# OWASP LLM10: Insufficient Monitoring and Logging

LLM10 is about insufficient monitoring around model and data flow. Log retrieval coverage, query-to-citation mapping, refused answers, and confidence-like similarity signals. Every retrieval request should be traceable: query, top-k sources, score, and whether the response was refused. Monitoring catches prompt-injection drift, data-exposure attempts, and silent hallucination.
