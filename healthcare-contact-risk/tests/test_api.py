import pytest
from httpx import AsyncClient
from medtriage.service.api import app

@pytest.mark.asyncio
async def test_classify_and_risk():
    async with AsyncClient(app=app, base_url="http://test") as ac:
        r = await ac.post("/classify_and_risk", json={"transcripts":["status of my claim denial; supervisor; long wait time"]})
        assert r.status_code == 200
        body = r.json()
        assert "risk_score" in body and "intents" in body and "sentiments" in body
