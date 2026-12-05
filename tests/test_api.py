from rag_assistant.chat import SUMMARY_PROMPT
from rag_assistant.upstream import UpstreamError


def _new_conversation(client) -> str:
    resp = client.post("/conversations")
    assert resp.status_code == 201
    return resp.json()["id"]


def test_ask_returns_answer_with_sources(client, llm):
    cid = _new_conversation(client)
    resp = client.post(f"/conversations/{cid}/messages",
                       json={"content": "How long is parental leave?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["content"] == "fake answer"
    assert any(s["source"] == "leave-policy.md" for s in body["sources"])
    assert "parental" in llm.calls[0][0]["content"].lower()


def test_history_is_persisted_and_sent_back(client, llm):
    cid = _new_conversation(client)
    client.post(f"/conversations/{cid}/messages", json={"content": "first question"})
    client.post(f"/conversations/{cid}/messages", json={"content": "follow up"})

    convo = client.get(f"/conversations/{cid}").json()
    assert [m["role"] for m in convo["messages"]] == ["user", "assistant", "user", "assistant"]
    sent = llm.calls[-1]
    assert [m["content"] for m in sent[1:]] == ["first question", "fake answer", "follow up"]


def test_llm_failure_returns_502_and_saves_nothing(client, llm):
    cid = _new_conversation(client)
    llm.error = UpstreamError("failed after 4 attempts")
    resp = client.post(f"/conversations/{cid}/messages", json={"content": "hello"})

    assert resp.status_code == 502
    assert "try again" in resp.json()["detail"]
    assert client.get(f"/conversations/{cid}").json()["messages"] == []


def test_rejected_model_call_points_at_config_and_logs_cause(client, llm, caplog):
    cid = _new_conversation(client)
    llm.error = UpstreamError("/chat/completions returned 401: bad key", retryable=False)
    resp = client.post(f"/conversations/{cid}/messages", json={"content": "hello"})

    assert resp.status_code == 502
    assert "API key" in resp.json()["detail"]
    assert "returned 401: bad key" in caplog.text


def test_embedding_failure_returns_502_and_saves_nothing(client, retriever, monkeypatch):
    def embeddings_down(*args, **kwargs):
        raise UpstreamError("/embeddings failed after 4 attempts: status 429")

    monkeypatch.setattr(retriever, "search", embeddings_down)
    cid = _new_conversation(client)
    resp = client.post(f"/conversations/{cid}/messages", json={"content": "hello"})

    assert resp.status_code == 502
    assert client.get(f"/conversations/{cid}").json()["messages"] == []


def test_summarization_failure_still_returns_the_answer(client, llm, monkeypatch, caplog):
    answer = llm.complete

    def complete(messages, max_tokens=None):
        if messages[0]["content"] == SUMMARY_PROMPT:
            raise KeyError("choices")
        return answer(messages, max_tokens)

    monkeypatch.setattr(llm, "complete", complete)
    cid = _new_conversation(client)
    for i in range(3):  # the third turn triggers summarization
        resp = client.post(f"/conversations/{cid}/messages", json={"content": f"q{i}"})
        assert resp.status_code == 200

    convo = client.get(f"/conversations/{cid}").json()
    assert len(convo["messages"]) == 6
    assert convo["summary"] == ""
    assert "summarization failed" in caplog.text


def test_old_messages_get_summarized(client, llm):
    # settings fixture: summarize after 4 pending messages, keep the last 2 verbatim
    cid = _new_conversation(client)
    for i in range(3):
        client.post(f"/conversations/{cid}/messages", json={"content": f"question {i}"})

    convo = client.get(f"/conversations/{cid}").json()
    assert convo["summary"] == "fake answer"
    summary_call = llm.calls[-1]
    assert "question 0" in summary_call[1]["content"]

    # next turn sends the summary plus only the unsummarized tail
    client.post(f"/conversations/{cid}/messages", json={"content": "question 3"})
    answer_call = next(c for c in reversed(llm.calls) if c[-1]["content"] == "question 3")
    assert "Summary of the earlier conversation" in answer_call[0]["content"]
    assert [m["content"] for m in answer_call[1:-1]] == ["question 2", "fake answer"]


def test_unknown_conversation_is_404(client):
    resp = client.post("/conversations/nope/messages", json={"content": "hi"})
    assert resp.status_code == 404


def test_empty_question_rejected(client):
    cid = _new_conversation(client)
    resp = client.post(f"/conversations/{cid}/messages", json={"content": ""})
    assert resp.status_code == 422


def test_topic_switch_still_retrieves_new_topic(client):
    cid = _new_conversation(client)
    client.post(f"/conversations/{cid}/messages",
                json={"content": "When is an express shipment refunded in full?"})
    resp = client.post(f"/conversations/{cid}/messages",
                       json={"content": "Who approves a damage claim over 200 USD?"})

    assert resp.json()["sources"][0]["source"] == "returns-and-claims.md"


def test_timestamps_are_utc_on_create_and_on_read(client):
    created = client.post("/conversations").json()
    sent = client.post(f"/conversations/{created['id']}/messages",
                       json={"content": "hi"}).json()
    convo = client.get(f"/conversations/{created['id']}").json()

    assert created["created_at"].endswith("Z")
    assert convo["created_at"] == created["created_at"]
    assert convo["messages"][1]["created_at"] == sent["created_at"]
