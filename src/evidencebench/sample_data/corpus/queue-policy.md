# Queue policy

The fictional Harbor Inference API accepts up to 32 waiting generation requests. When the queue is full, the FastAPI gateway returns HTTP 429 with a Retry-After header set to two seconds. Clients should back off before submitting another request.

The scheduler expires a request if it spends more than 15 seconds waiting for a worker. An expired request returns HTTP 503. This queue timeout is measured from admission to the start of generation.
