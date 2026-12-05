from rag_assistant.chat import ChatService
from rag_assistant.db import Conversation, make_session_factory


def test_no_db_connection_is_held_during_model_calls(settings, retriever, llm, monkeypatch):
    session_factory = make_session_factory(settings.database_url)
    pool = session_factory.kw["bind"].pool
    checked_out = []
    answer = llm.complete

    def complete(messages, max_tokens=None):
        checked_out.append(pool.checkedout())
        return answer(messages, max_tokens)

    monkeypatch.setattr(llm, "complete", complete)
    chat = ChatService(llm, retriever, settings)
    with session_factory() as db:
        conversation = Conversation()
        db.add(conversation)
        db.commit()
        cid = conversation.id

    for i in range(3):  # the third turn also summarizes
        with session_factory() as db:
            chat.reply(db, db.get(Conversation, cid), f"question {i}")

    assert checked_out == [0, 0, 0, 0]
    with session_factory() as db:
        assert len(db.get(Conversation, cid).messages) == 6
