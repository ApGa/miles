from __future__ import annotations

import httpx
import pytest
from tinker import ServiceClient, types
from tinker._exceptions import RequestFailedError


def client(service, key="tml-test-key"):
    return ServiceClient(api_key=key, base_url=service["url"], max_retries=0)


def datum():
    return types.Datum(
        model_input=types.ModelInput.from_ints([1, 2, 3]),
        loss_fn_inputs={"target_tokens": [2, 3, 4], "weights": [1.0, 1.0, 1.0]},
    )


def test_session_capabilities_lora_and_full_parameter_metadata(service):
    sdk = client(service)
    assert sdk.holder.get_session_id().startswith("session_")
    assert sdk.get_server_capabilities().supported_models[0].model_name == "fake/model"

    lora = sdk.create_lora_training_client("fake/model", rank=8)
    lora_info = lora.get_info()
    assert lora_info.is_lora is True and lora_info.lora_rank == 8

    full = sdk.create_lora_training_client("fake/model", rank=0)
    full_info = full.get_info()
    assert full_info.is_lora is False and full_info.lora_rank is None


def test_forward_backward_optim_and_barrier_order(service):
    sdk = client(service)
    training = sdk.create_lora_training_client("fake/model", rank=4)
    before = len(service["backend"].calls)
    fwd = training.forward([datum()], "cross_entropy")
    fwd_bwd = training.forward_backward([datum()], "cross_entropy")
    optim = training.optim_step(types.AdamParams(learning_rate=0.01))

    assert fwd.result().metrics["num_datums:sum"] == 1.0
    assert fwd_bwd.result().loss_fn_outputs[0]["loss"].data == [3.0]
    assert optim.result().metrics["step"] == 1.0
    calls = [name for name, model_id in service["backend"].calls[before:] if model_id == training.model_id]
    assert calls == ["forward", "forward_backward", "optim_step"]


def test_sample_and_prompt_logprobs_with_official_client(service):
    sdk = client(service)
    sampler = sdk.create_sampling_client(base_model="fake/model")
    response = sampler.sample(
        types.ModelInput.from_ints([10, 11, 12]),
        num_samples=2,
        sampling_params=types.SamplingParams(max_tokens=3, seed=7),
        include_prompt_logprobs=True,
    ).result()
    assert [sequence.tokens for sequence in response.sequences] == [[7, 8, 9], [8, 9, 10]]
    assert response.prompt_logprobs == [None, -0.25, -0.25]

    logprobs = sampler.compute_logprobs(types.ModelInput.from_ints([10, 11, 12])).result()
    assert logprobs == [None, -0.25, -0.25]


def test_save_load_sampler_and_resume(service):
    sdk = client(service)
    training = sdk.create_lora_training_client("fake/model", rank=4)
    training.forward_backward([datum()], "cross_entropy").result()
    training.optim_step(types.AdamParams(learning_rate=0.01)).result()

    saved = training.save_state("step-one").result()
    assert saved.path == f"tinker://{training.model_id}/weights/step-one"
    training.optim_step(types.AdamParams(learning_rate=0.01)).result()
    loaded = training.load_state(saved.path).result()
    assert loaded.path == saved.path

    sampler_saved = training.save_weights_for_sampler("sample-one").result()
    assert sampler_saved.path.endswith("/sampler_weights/sample-one")
    sampler = sdk.create_sampling_client(model_path=sampler_saved.path)
    assert sampler.sample(types.ModelInput.from_ints([1]), 1, types.SamplingParams(max_tokens=1)).result().sequences[0].tokens

    resumed = sdk.create_training_client_from_state(saved.path)
    assert resumed.get_info().lora_rank == 4
    assert service["backend"].models[resumed.model_id]["step"] == 0

    resumed_with_optimizer = sdk.create_training_client_from_state_with_optimizer(saved.path)
    assert service["backend"].models[resumed_with_optimizer.model_id]["step"] == 1


def test_two_models_progress_independently(service):
    sdk = client(service)
    first = sdk.create_lora_training_client("fake/model", rank=2)
    second = sdk.create_lora_training_client("fake/model", rank=2)
    first.optim_step(types.AdamParams(learning_rate=0.1)).result()
    second.optim_step(types.AdamParams(learning_rate=0.2)).result()
    first.optim_step(types.AdamParams(learning_rate=0.1)).result()
    assert service["backend"].models[first.model_id]["step"] == 2
    assert service["backend"].models[second.model_id]["step"] == 1


def test_auth_failure_and_backend_terminal_error(service):
    response = httpx.post(f"{service['url']}/api/v1/client/config", json={"sdk_version": "0.22.3"}, headers={"Authorization": "Bearer wrong"})
    assert response.status_code == 401

    sdk = client(service)
    training = sdk.create_lora_training_client("fake/model", rank=2)
    service["backend"].fail_next = "forward"
    with pytest.raises(RequestFailedError, match="injected forward failure"):
        training.forward([datum()], "cross_entropy").result()
