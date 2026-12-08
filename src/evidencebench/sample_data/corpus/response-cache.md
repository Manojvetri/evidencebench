# Response cache

Harbor's fictional response cache stores completed generations for five minutes. Failed and interrupted generations are skipped so callers can try again without reusing a partial result.

The cache key includes the model revision, normalized prompt, and decoding settings. Changing the temperature therefore produces a different cache key for an otherwise identical prompt.
