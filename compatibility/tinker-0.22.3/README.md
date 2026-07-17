# Tinker 0.22.3 compatibility evidence

This directory freezes the CPU protocol evidence for the unpatched `tinker==0.22.3` client. It does not claim cookbook recipe execution or GPU numerical parity.

- `sdk-contract.json`: generated routes, public signatures, request/response schemas, source hashes, and the exact wheel identity.
- `cookbook-recipes.json`: all 49 cookbook entrypoints at commit `3e04119ce293a2b6ba5284e35267c9ba6d27c5da`.
- `cookbook-summary.json`: inventory counts.
- `capability-matrix.json`: executable mapping from each row to CPU tests and explicit unvalidated/unsupported classifications.

Pinned comparison sources are SkyRL `0835f2145b2b` and AstraFlow `9417152f9443`. The wheel is `tinker-0.22.3-py3-none-any.whl`, SHA-256 `42b1a571c7a848f756bbedd841b9e2fe17d4dcec6f9fea88aa6da3e01849648f` (232,521 bytes).
