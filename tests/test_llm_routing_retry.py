"""Hermetic tests for shared model routing and LLM retry behavior."""

import json

import httpx
import openai
import pytest
from openai import OpenAI

import kapso.core.llm as llm_module
from kapso.core.api_endpoint import openai_compatible_options
from kapso.core.llm import (
    LLMBackend,
    LLMRetryError,
    ModelRouter,
    RetryPolicy,
    is_transient_llm_error,
)
from kapso.researcher import Researcher


class StatusError(Exception):
    def __init__(self, status_code):
        super().__init__(f"status {status_code}")
        self.status_code = status_code


class AuthenticationError(Exception):
    pass


def no_jitter_policy(**overrides):
    values = {
        "max_attempts": 2,
        "initial_delay_seconds": 1,
        "max_delay_seconds": 10,
        "multiplier": 2,
        "jitter": False,
    }
    values.update(overrides)
    return RetryPolicy(**values)


def test_model_router_is_embedding_only_after_cli_conversion():
    # Every non-embedding role died with the completion surface
    # (cli-only-inference §5); the router resolves the embedding route
    # and preserves explicit model strings, nothing else.
    router = ModelRouter({"embedding": "vendor/embedder"})

    assert router.resolve(None) == "vendor/embedder"
    assert router.resolve("embedding") == "vendor/embedder"
    assert router.resolve("vendor/custom") == "vendor/custom"
    assert router.to_dict() == {"embedding": "vendor/embedder"}
    assert router.route("embedding") == "vendor/embedder"
    # Retired roles are now configuration errors, not silent routes.
    with pytest.raises(ValueError, match="Unknown model role"):
        ModelRouter({"utility": "vendor/cheap"})
    with pytest.raises(ValueError, match="Unknown default model role"):
        router.resolve(None, default_role="web_search")


@pytest.mark.parametrize(
    "routes,match",
    [
        ({"unknown": "model"}, "Unknown model role"),
        ({"embedding": ""}, "non-empty string"),
        # The rich {model, reasoning_effort} form died with completions.
        ({"embedding": {"model": "m"}}, "non-empty string"),
    ],
)
def test_invalid_model_routes_fail_during_configuration(routes, match):
    with pytest.raises(ValueError, match=match):
        ModelRouter(routes)


def test_retry_policy_computes_capped_backoff_and_full_jitter():
    policy = RetryPolicy(
        max_attempts=5,
        initial_delay_seconds=2,
        max_delay_seconds=5,
        multiplier=2,
        jitter=False,
    )

    assert [policy.delay_for_retry(index) for index in (1, 2, 3)] == [2, 4, 5]

    jittered = RetryPolicy(
        initial_delay_seconds=4,
        max_delay_seconds=10,
        jitter=True,
    )
    assert jittered.delay_for_retry(1, lambda: 0.25) == 1


@pytest.mark.parametrize(
    "config,match",
    [
        ({"max_attempts": 0}, "positive integer"),
        ({"initial_delay_seconds": -1}, "non-negative"),
        (
            {"initial_delay_seconds": 10, "max_delay_seconds": 5},
            "at least initial_delay_seconds",
        ),
        ({"multiplier": 0.5}, "at least 1"),
        ({"jitter": "yes"}, "boolean"),
        ({"unknown": 1}, "Unknown retry setting"),
    ],
)
def test_invalid_retry_policy_fails_during_configuration(config, match):
    with pytest.raises(ValueError, match=match):
        RetryPolicy.from_config(config)


@pytest.mark.parametrize("error", [TimeoutError(), ConnectionError(), StatusError(429), StatusError(503)])
def test_transient_classifier_accepts_transport_throttle_and_server_errors(error):
    assert is_transient_llm_error(error) is True


@pytest.mark.parametrize(
    "error",
    [AuthenticationError(), StatusError(400), ValueError("bad config"), RuntimeError("bug")],
)
def test_transient_classifier_rejects_auth_config_and_programming_errors(error):
    assert is_transient_llm_error(error) is False


def test_researcher_failure_propagates():
    # Fail loud: a research failure returned as empty findings poisons
    # every downstream consumer silently — an ingest took nothing and
    # reported success (found live 2026-08-24 by the facade E2E).
    # Provider errors must reach the caller.
    class FailingBackend:
        def llm_completion_with_web_search(self, **kwargs):
            raise AuthenticationError("bad key")

    researcher = Researcher(llm_backend=FailingBackend())

    with pytest.raises(AuthenticationError, match="bad key"):
        researcher.research("test query", mode="study", depth="light")


def test_request_timeout_must_be_positive():
    with pytest.raises(ValueError, match="request_timeout_seconds"):
        LLMBackend(retry_policy={"request_timeout_seconds": 0})


@pytest.fixture
def provider(monkeypatch):
    """The real SDK over a scripted transport: `provider(*statuses)` answers
    each request with the next status, then 200 with the vector [0.1, 0.2],
    and returns the list the requests land in (the body, with its `url`)."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://ambient.test/v1")

    def script(*statuses):
        pending, requests = list(statuses), []

        def respond(request):
            requests.append(
                {"url": str(request.url), **json.loads(request.content)}
            )
            status = pending.pop(0) if pending else 200
            if status != 200:
                # The SDK waits as long as the provider asks between its tries.
                return httpx.Response(
                    status, headers={"retry-after-ms": "1"},
                    json={"error": {"message": f"status {status}"}},
                )
            return httpx.Response(200, json={
                "object": "list",
                "model": requests[-1]["model"],
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            })

        monkeypatch.setattr(llm_module, "OpenAI", lambda **options: OpenAI(
            **options, http_client=httpx.Client(transport=httpx.MockTransport(respond))))
        return requests

    return script


def test_create_embedding_routes_role_and_caps_at_provider_limit(provider):
    """Embedding inputs are truncated to the provider's 8192-token hard cap
    (user-approved 2026-07-28): an over-cap request raises a non-transient
    400 that would kill a campaign at bookkeeping. Under-cap inputs pass
    through byte-identical."""
    import tiktoken

    calls = provider()
    backend = LLMBackend(
        models={"embedding": "text-embedding-3-small"},
        retry_policy=no_jitter_policy(),
    )

    encoder = tiktoken.get_encoding("cl100k_base")
    over_cap = "solution body " * 5000  # ~15k tokens, over the 8192 cap
    vector = backend.create_embedding(over_cap)
    assert vector == [0.1, 0.2]
    # The endpoint is the config's, never an ambient OPENAI_BASE_URL.
    assert calls[0]["url"] == (
        openai_compatible_options()["base_url"] + "/embeddings"
    )
    assert calls[0]["model"] == "text-embedding-3-small"
    sent = calls[0]["input"][0]
    assert len(encoder.encode(sent)) == llm_module.EMBEDDING_MAX_TOKENS
    assert sent == encoder.decode(
        encoder.encode(over_cap)[: llm_module.EMBEDDING_MAX_TOKENS]
    )

    under_cap = "short document"
    backend.create_embedding(under_cap)
    assert calls[1]["input"] == [under_cap]


def test_create_embedding_takes_special_token_markers_as_text(provider):
    """A solution about a tokenizer spells its markers out; tiktoken refuses
    them by default, and the store embeds every solution it keeps."""
    calls = provider()
    backend = LLMBackend(
        models={"embedding": "text-embedding-3-small"},
        retry_policy=no_jitter_policy(),
    )

    solution = "Pad with <|endoftext|> and infill with <|fim_prefix|>."

    assert backend.create_embedding(solution) == [0.1, 0.2]
    assert calls[0]["input"] == [solution]


def test_create_embedding_default_role_and_explicit_override(provider):
    calls = provider()
    backend = LLMBackend(
        models={"embedding": "text-embedding-3-small"},
        retry_policy=no_jitter_policy(),
    )

    backend.create_embedding("a")
    backend.create_embedding("b", model="custom-embedder")

    assert calls[0]["model"] == "text-embedding-3-small"  # configured route
    assert calls[1]["model"] == "custom-embedder"          # explicit wins


def test_a_null_route_turns_the_role_off_with_no_built_in_model():
    """`models.embedding: null` (the shipped default) means no embedding:
    the route reports None, resolving the role is a configuration error
    naming the key to set, and an explicit model string still passes
    through. A missing OpenAI key used to surface only at the first
    node's bookkeeping, half an hour into a campaign."""
    for routes in (None, {}, {"embedding": None}):
        router = ModelRouter(routes)
        assert router.route("embedding") is None
        assert router.to_dict() == {"embedding": None}
        with pytest.raises(ValueError, match="models.embedding"):
            router.resolve(None)
        with pytest.raises(ValueError, match="models.embedding"):
            router.resolve("embedding")
        assert router.resolve("vendor/custom") == "vendor/custom"
    assert LLMBackend().embedding_model is None
    assert LLMBackend(models={"embedding": "m"}).embedding_model == "m"


def test_create_embedding_retries_transient_then_raises_loud(provider):
    def backend():
        return LLMBackend(
            models={"embedding": "text-embedding-3-small"},
            retry_policy=no_jitter_policy(max_attempts=2),
            sleep_fn=lambda _s: None,
        )

    # An outage longer than the SDK's own tries is the policy's to retry.
    one_attempt = 1 + openai.DEFAULT_MAX_RETRIES
    calls = provider(*[503] * one_attempt)
    assert backend().create_embedding("x") == [0.1, 0.2]
    assert len(calls) == one_attempt + 1

    provider(*[503] * 2 * one_attempt)
    with pytest.raises(LLMRetryError, match="after 2 attempt"):
        backend().create_embedding("x")

    calls = provider(401)
    with pytest.raises(openai.AuthenticationError):
        backend().create_embedding("x")
    assert len(calls) == 1


def test_completion_surface_is_gone_from_llm_backend():
    # Rule 7: the CLI conversion deleted the direct-completion surface;
    # a resurrected method would mean a dual inference path.
    backend = LLMBackend()
    for name in (
        "llm_completion",
        "llm_completion_with_system_prompt",
        "llm_multiple_completions",
        "llm_completion_with_web_search",
        "llm_multiple_completions_with_web_search",
    ):
        assert not hasattr(backend, name), name
