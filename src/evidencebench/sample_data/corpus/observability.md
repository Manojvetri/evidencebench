# Observability

Harbor's fictional dashboard reports time to first token as a p95 latency metric. The timer starts when the API accepts a request and stops when it streams the first generated token.

Structured logs include a request ID, model revision, and HTTP status. The service omits raw prompts and generated text from logs so operators can trace request failures without recording content.
