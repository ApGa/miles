"""Pure translation between Tinker sampling payloads and SGLang requests."""

from __future__ import annotations

from typing import Any


_PARAM_NAMES = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "max_tokens": "max_new_tokens",
    "seed": "sampling_seed",
    "stop": "stop",
    "stop_token_ids": "stop_token_ids",
    "frequency_penalty": "frequency_penalty",
    "presence_penalty": "presence_penalty",
}


def to_sglang_request(payload: dict[str, Any], *, lora_path: str | None = None) -> dict[str, Any]:
    """Translate encoded text/images and supported sampling parameters."""
    input_ids: list[int] = []
    image_data: list[Any] = []
    for chunk in payload["prompt"]["chunks"]:
        kind = chunk.get("type", "encoded_text")
        if kind == "encoded_text":
            input_ids.extend(int(token) for token in chunk.get("tokens", []))
        elif kind == "image":
            image_data.append(f"data:image/{chunk['format']};base64,{chunk['data']}")
        elif kind == "image_asset_pointer":
            image_data.append(chunk["location"])
        else:
            raise ValueError(f"unsupported prompt chunk type {kind!r}")

    source_params = payload.get("sampling_params") or {}
    sampling_params = {target: source_params[source] for source, target in _PARAM_NAMES.items() if source in source_params and source_params[source] is not None}
    if int(payload.get("num_samples", 1)) > 1:
        sampling_params["n"] = int(payload["num_samples"])
    request: dict[str, Any] = {
        "input_ids": input_ids,
        "sampling_params": sampling_params,
        "return_logprob": True,
        "logprob_start_len": 0 if payload.get("prompt_logprobs") or payload.get("topk_prompt_logprobs") else -1,
    }
    if image_data:
        request["image_data"] = image_data
    if payload.get("topk_prompt_logprobs"):
        request["top_logprobs_num"] = int(payload["topk_prompt_logprobs"])
    if lora_path is not None:
        request["lora_path"] = lora_path
    return request


def _tokens_and_logprobs(items: list[Any] | None) -> tuple[list[int], list[float | None]]:
    tokens: list[int] = []
    logprobs: list[float | None] = []
    for item in items or []:
        if item is None:
            logprobs.append(None)
            continue
        if isinstance(item, dict):
            tokens.append(int(item.get("token_id", item.get("token", 0))))
            logprobs.append(float(item["logprob"]) if item.get("logprob") is not None else None)
        else:
            logprobs.append(float(item[0]) if item[0] is not None else None)
            tokens.append(int(item[1]))
    return tokens, logprobs


def _top_logprobs(items: list[Any] | None) -> list[Any] | None:
    if items is None:
        return None
    result: list[Any] = []
    for position in items:
        if position is None:
            result.append(None)
            continue
        converted = []
        for candidate in position:
            if isinstance(candidate, dict):
                converted.append((int(candidate.get("token_id", candidate.get("token", 0))), float(candidate["logprob"])))
            else:
                converted.append((int(candidate[1]), float(candidate[0])))
        result.append(converted)
    return result


def from_sglang_response(
    response: dict[str, Any] | list[dict[str, Any]],
    *,
    current_version: int,
    behavior_version: int,
) -> dict[str, Any]:
    """Translate output/prompt/top-k logprobs and attach version metadata."""
    responses = response if isinstance(response, list) else [response]
    sequences = []
    first_meta: dict[str, Any] = responses[0].get("meta_info", {}) if responses else {}
    for item in responses:
        meta = item.get("meta_info", {})
        tokens, logprobs = _tokens_and_logprobs(meta.get("output_token_logprobs"))
        if not tokens:
            tokens = [int(token) for token in item.get("output_ids", item.get("token_ids", []))]
        finish = meta.get("finish_reason", item.get("finish_reason", "stop"))
        if isinstance(finish, dict):
            finish = finish.get("type", finish.get("reason", "stop"))
        stop_reason = {"length": "length", "abort": "cancelled"}.get(str(finish), "stop")
        sequences.append({"tokens": tokens, "logprobs": logprobs, "stop_reason": stop_reason})

    _, prompt_logprobs = _tokens_and_logprobs(first_meta.get("input_token_logprobs"))
    return {
        "type": "sample",
        "sequences": sequences,
        "prompt_logprobs": prompt_logprobs or None,
        "topk_prompt_logprobs": _top_logprobs(first_meta.get("input_top_logprobs")),
        "metadata": {
            "current_weight_version": current_version,
            "behavior_weight_version": behavior_version,
            "staleness": current_version - behavior_version,
        },
    }
