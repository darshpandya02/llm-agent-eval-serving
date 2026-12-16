from fastapi.testclient import TestClient

from agenteval.api import create_app
from agenteval.cost import Pricing
from agenteval.rag import RagAgent

PRICING = Pricing(node_usd_per_hour=3.6, tokens_per_second={"big-model": 100.0, "small-model": 400.0})


def _client(retriever, models, routing=True):
    app = create_app(agent_factory=lambda: RagAgent(retriever, models, routing=routing), pricing=PRICING)
    return TestClient(app)


def test_health_reports_models_and_index(retriever, fake_models):
    r = _client(retriever, fake_models).get("/health")
    assert r.status_code == 200
    assert r.json()["models"] == {"large": "big-model", "small": "small-model"}
    assert r.json()["chunks"] == 5


def test_ask_returns_answer_sources_tokens_and_cost(retriever, fake_models):
    r = _client(retriever, fake_models).post("/ask", json={"question": "How do I restore deleted files from the trash?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] in ("large answer", "small answer")
    assert body["sources"][0]["section"] == "files_deleted.html#a"
    assert body["prompt_tokens"] == 120 and body["completion_tokens"] == 12
    expected = 132 * (0.001 / (100.0 if body["tier"] == "large" else 400.0))
    assert abs(body["cost_usd"] - expected) < 1e-12


def test_router_picks_tier_and_forced_tier_overrides(retriever, fake_models):
    c = _client(retriever, fake_models)
    simple = c.post("/ask", json={"question": "Restore deleted files trash?"}).json()
    hard = c.post("/ask", json={"question": "Why does restoring deleted files from the trash fail after a share?"}).json()
    assert simple["tier"] == "small" and simple["answer"] == "small answer"
    assert hard["tier"] == "large"
    forced = c.post("/ask", json={"question": "Restore deleted files trash?", "tier": "large"}).json()
    assert forced["tier"] == "large" and forced["model"] == "big-model"
    off = _client(retriever, fake_models, routing=False)
    assert off.post("/ask", json={"question": "Restore deleted files trash?"}).json()["tier"] == "large"



def test_metrics_count_requests_and_tokens(retriever, fake_models):
    c = _client(retriever, fake_models)
    c.post("/ask", json={"question": "Restore deleted files trash?"})
    text = c.get("/metrics").text
    assert 'ask_requests_total{status="ok",tier="small"} 1.0' in text
    assert 'ask_tokens_total{kind="completion",tier="small"} 12.0' in text


def test_llm_failure_returns_502_and_is_counted(retriever, fake_models):
    fake_models["large"][1].fail = True
    c = _client(retriever, fake_models, routing=False)
    r = c.post("/ask", json={"question": "How do I share a link?"})
    assert r.status_code == 502
    assert 'ask_requests_total{status="error",tier="auto"} 1.0' in c.get("/metrics").text


def test_bad_requests_are_rejected(retriever, fake_models):
    c = _client(retriever, fake_models)
    assert c.post("/ask", json={"question": "x"}).status_code == 422
    assert c.post("/ask", json={"question": "valid question", "tier": "huge"}).status_code == 422
