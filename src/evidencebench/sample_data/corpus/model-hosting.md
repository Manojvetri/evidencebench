# Model hosting

Harbor's fictional staging worker serves a 7-billion-parameter language model. It uses 4-bit weight quantization to fit on an 8 GB GPU. Model weights are loaded when the process starts.

When a prompt exceeds the 4,096-token context budget, the API returns HTTP 422 with a message explaining the accepted length. The worker preserves the complete prompt for requests that pass validation.
