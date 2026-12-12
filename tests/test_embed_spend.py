import openai
from openai.types.create_embedding_response import Usage

from es.ingest.embed import TRANSIENT, Spend


def test_spend_reads_openrouter_cost_field():
    sp = Spend()
    sp.add(Usage.model_validate({"prompt_tokens": 1000, "total_tokens": 1000, "cost": 0.00001}))
    sp.add(Usage.model_validate({"prompt_tokens": 500, "total_tokens": 500}))  # no cost field
    sp.add(None)
    assert sp.tokens == 1500 and sp.requests == 3
    assert abs(sp.cost - 0.00001) < 1e-12
    assert sp.unreported == 2


def test_permission_errors_are_not_retried():
    assert not issubclass(openai.PermissionDeniedError, TRANSIENT)
    assert not issubclass(openai.AuthenticationError, TRANSIENT)
    assert issubclass(openai.RateLimitError, TRANSIENT)
