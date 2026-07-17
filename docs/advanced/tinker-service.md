---
title: Tinker-compatible service
---

# Tinker-compatible service

Miles includes a CPU-importable HTTP control plane for the unmodified `tinker==0.22.3` Python client. The CPU artifact validates protocol behavior. It does not establish GPU training correctness, model quality, throughput, or numerical parity.

## Architecture

`miles.tinker.api` owns FastAPI authentication, sessions, durable futures, administration, and checkpoint metadata. SQLite or PostgreSQL stores durable control-plane state. The per-model scheduler preserves submission order and isolates independent model queues. A `BackendProtocol` implementation owns training and sampling resources; this boundary keeps Ray, Megatron, FSDP, and SGLang imports out of the CPU process. FastAPI lifespan shutdown stops admission, drains scheduler queues, calls the backend's `close()` hook when present, and then closes the store.

Install the service extra and the pinned client:

```bash
pip install -e '.[tinker-service]'
python -c 'import importlib.metadata; print(importlib.metadata.version("tinker"))'
# 0.22.3
```

## Launch and connect

A backend factory is a `MODULE:CALLABLE` that accepts either one `ServiceConfig` argument or no arguments and returns `BackendProtocol`.

```bash
python scripts/launch_tinker_service.py \
  --host 0.0.0.0 --port 8000 \
  --api-keys 'replace-with-a-secret' \
  --database-url 'sqlite:////var/lib/miles/tinker.db' \
  --checkpoint-root /var/lib/miles/checkpoints \
  --model-allowlist 'Qwen/Qwen3.5-0.8B-Base' \
  --backend-factory your_package.tinker_backend:create_backend
```

The equivalent environment variables are `MILES_TINKER_HOST`, `MILES_TINKER_PORT`, `MILES_TINKER_API_KEYS`, `MILES_TINKER_DATABASE_URL`, `MILES_TINKER_CHECKPOINT_DIR`, `MILES_TINKER_MODELS`, and `MILES_TINKER_BACKEND_FACTORY`. Explicit CLI values override environment values.

```python
from tinker import ServiceClient, types

service = ServiceClient(
    api_key="replace-with-a-secret",
    base_url="http://127.0.0.1:8000",
    max_retries=0,
)
trainer = service.create_lora_training_client("Qwen/Qwen3.5-0.8B-Base", rank=8)
datum = types.Datum(
    model_input=types.ModelInput.from_ints([1, 2, 3]),
    loss_fn_inputs={"target_tokens": [2, 3, 4], "weights": [1.0, 1.0, 1.0]},
)
trainer.forward_backward([datum], "cross_entropy").result()
trainer.optim_step(types.AdamParams(learning_rate=1e-4)).result()
checkpoint = trainer.save_state("step-1").result()
print(checkpoint.path)
```

Rank greater than zero requests LoRA training. Rank zero requests full-parameter training. Whether a specific production backend supports either mode remains a backend and model constraint; the CPU tests validate metadata and request routing only.

## Database and isolation

SQLite is the local default. Use an absolute URL such as `sqlite:////var/lib/miles/tinker.db`; the store enables WAL mode. For multiple service processes, use a PostgreSQL URL such as `postgresql+psycopg://user:password@db/miles`. PostgreSQL adapter selection and transaction SQL have CPU tests, but live PostgreSQL integration is unvalidated in this artifact.

API keys are comma-separated. Requests may use `X-API-Key` or bearer authentication. The service hashes each key into a principal and scopes sessions, models, futures, and checkpoints to that principal. Use a TLS reverse proxy, a secret manager, key rotation, network policy, and a dedicated database role in deployment. Do not put keys in shell history or source control.

### Trusted pickled losses are remote code execution

Custom SDK losses serialize Python callables. Deserializing a pickle can execute arbitrary code. They are rejected by default. `--allow-pickled-losses` (or `MILES_TINKER_ALLOW_TRUSTED_CUSTOM_LOSS=true`) is only for authenticated clients that are as trusted as the server operator. The launcher prints an RCE warning when enabled. Do not enable it for multi-tenant or Internet-facing services.

## Futures, ordering, and checkpoints

Training and sampling calls return futures. Submission persists before execution; `.result()` polls the durable future. Operations for one model execute in durable-ID order, so optimizer and load operations act as barriers. Different models have independent queues. A restart marks an interrupted running operation indeterminate, restores recoverable model state, and replays pending operations. Shutdown rejects new private work and drains accepted work before releasing backend and database resources.

`save_state()` stores training state; `save_weights_for_sampler()` creates sampling state. `create_training_client_from_state()` resumes weights without optimizer state, while `create_training_client_from_state_with_optimizer()` requests optimizer restoration. Names are path-validated, overwrite and TTL are explicit, and administration routes support list, archive, publish, unpublish, and delete.

FSDP sampler export is not implemented. It requires a collective, GPU-aware full-state-dict gather and remains blocked until the GPU lane resolves it. Do not depend on `save_weights_for_sampler()` with an FSDP production backend yet.

## Deployment and observability

Run one controlled launcher per database namespace until live PostgreSQL and multi-process behavior are validated. Put it behind TLS and a health-aware process manager, mount checkpoint storage durably, set CPU/memory/file limits, and stop with a normal termination signal so lifespan cleanup runs. Back up the database and checkpoint root together.

- `GET /api/v1/healthz` is public for liveness.
- `GET /metrics` is authenticated and exposes request, future, and pending-work Prometheus metrics.
- Logs should capture launcher configuration without secrets, backend initialization, future failures, recovery, and shutdown.
- Alert on 401/403 spikes, terminal future failures, an increasing pending gauge, checkpoint I/O errors, and repeated recovery.

## Compatibility evidence

The exact machine-readable evidence is in [`compatibility/tinker-0.22.3`](../../compatibility/tinker-0.22.3/README.md). It pins:

| Input | Pinned identity |
| --- | --- |
| Tinker SDK | `0.22.3`, wheel SHA-256 `42b1a571c7a848f756bbedd841b9e2fe17d4dcec6f9fea88aa6da3e01849648f` |
| Tinker cookbook | `3e04119ce293a2b6ba5284e35267c9ba6d27c5da` |
| SkyRL reference | `0835f2145b2b` |
| AstraFlow reference | `9417152f9443` |

The matrix contains all 49 cookbook entrypoints: 42 open-checkpoint rows map by capability to official-client CPU HTTP tests and carry both `cpu_contract_pass` and `gpu_unvalidated`. Six open-model rows also carry `external_environment_contract`. Six of the seven proprietary audio rows also require external assets, for 12 external-environment dependencies across the full inventory; proprietary rows remain labeled only `unsupported_proprietary`. These labels do not claim that a cookbook recipe ran on a GPU or real model.

| Capability contract | CPU evidence | GPU interpretation |
| --- | --- | --- |
| SFT, RL, DPO/custom loss | forward/backward, optimizer, custom-loss security | protocol pass; trainer math unvalidated |
| Distillation, SDFT, evaluation | prompt logprobs and top-k logprobs | protocol pass; real teacher/student run unvalidated |
| Checkpoint/export | save, load, resume, archive, TTL | CPU fake-backend pass; FSDP sampler export unsupported |
| Tool and multi-agent sampling | isolated official sampling clients | protocol pass; real environment and SGLang unvalidated |
| Multimodal | text, inline image, and image-pointer chunks | wire validation pass; real VLM execution unvalidated |

The experiment allocation reported generic NVIDIA H200 capability. That is evidence about this experiment's compute environment only. It is not a completed Tinker GPU validation, and it is not a universal Miles package limitation or support guarantee.

## Current limitations

The following remain unvalidated in this CPU artifact:

- GPU-backed Miles trainer and SGLang integration;
- numerical parity against the direct Miles training path;
- real-model cookbook lanes and recipe-level outcomes;
- live PostgreSQL integration;
- Miles-versus-SkyRL correctness or performance benchmarks;
- FSDP sampler export;
- the seven proprietary Inkling/audio cookbook rows.

## Upstream sync workflow

When Tinker or the cookbook changes:

1. Pin the new wheel and source commits; never use a floating revision.
2. Regenerate the SDK route/signature/schema inventory and cookbook inventory in a new `compatibility/tinker-X.Y.Z/` directory.
3. Diff routes and schemas before changing the server.
4. Map every open row to a passing official-client capability test; keep proprietary and external-environment labels explicit.
5. Run the focused CPU suite, Ruff, compileall, JSON parsing, and `git diff --check`.
6. Add GPU and live-database validation separately. Do not promote CPU contract evidence into a GPU claim.

## Troubleshooting

- **401:** confirm the client key exactly matches one configured key.
- **403 on custom loss:** expected unless trusted pickle mode is deliberately enabled.
- **Model not supported:** add the exact model ID to `--model-allowlist` and confirm the backend supports it.
- **Future remains pending:** inspect `/metrics`, backend logs, and per-model queue failures; do not delete the database while work is active.
- **Restart marks work indeterminate:** the process stopped during execution. Resume from the latest completed checkpoint rather than retrying an optimizer step blindly.
- **Checkpoint not found:** use the complete `tinker://...` path, verify principal ownership, TTL, and the checkpoint mount.
- **PostgreSQL connection failure:** install the service extra, use a supported SQLAlchemy URL, and remember that a live deployment test is still required.
- **FSDP sampler export error:** this is a documented limitation, not a transient retry condition.
