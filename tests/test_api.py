import pytest
from fastapi.testclient import TestClient

from app import main
from tests.conftest import text_reply


@pytest.fixture
def client(engine, monkeypatch):
    monkeypatch.setattr(main, "get_engine", lambda: engine)
    return TestClient(main.app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_hospital_endpoints(client):
    assert client.get("/hospital").json()["id"] == "HG-01"
    docs = client.get("/hospital/doctors", params={"specialization": "Cardiology", "branch": "Mansoura"}).json()
    assert docs["count"] == 2
    specs = client.get("/hospital/specializations", params={"branch": "Alexandria"}).json()
    assert "Neurology" in specs["specializations"]
    assert client.get("/hospital/branches", params={"specialization": "Nonsense"}).status_code == 404


def test_chat_returns_session_and_keeps_it(client, llm):
    llm.queue(text_reply("first"), text_reply("second"))
    r1 = client.post("/chat", json={"message": "hello"}).json()
    assert r1["type"] == "answer" and r1["session_id"]
    r2 = client.post("/chat", json={"message": "again", "session_id": r1["session_id"]}).json()
    assert r2["session_id"] == r1["session_id"]
    assert len(llm.requests[1]["messages"]) > len(llm.requests[0]["messages"])


def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Wafa Health Group" in r.text
