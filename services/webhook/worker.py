
import os

import httpx
from celery import Celery

redis_url = os.environ.get("REDIS_URL", "redis://redis:6379/0")

app = Celery(
    "webhook",
    broker=redis_url,
    backend=redis_url,
)

app.conf.task_routes = {
    "analyze_pr": {"queue": "webhook"},
    "trigger_learning": {"queue": "learning"},
}


@app.task(
    name="analyze_pr",
    autoretry_for=(httpx.HTTPError,),
    retry_kwargs={"max_retries": 5},
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
)
def analyze_pr(
    pr_id: str,
    pr_number: int,
    repo_full_name: str,
    head_sha: str,
    installation_id: int,
):
    # Allow sufficient time for local Ollama analysis.
    with httpx.Client(timeout=600) as client:
        response = client.post(
            "http://orchestrator:8002/analyze",
            json={
                "pr_id": pr_id,
                "pr_number": pr_number,
                "repo_full_name": repo_full_name,
                "head_sha": head_sha,
                "installation_id": installation_id,
            },
        )
        response.raise_for_status()

    return {"status": "success"}


@app.task(
    name="trigger_learning",
    autoretry_for=(httpx.HTTPError,),
    retry_kwargs={"max_retries": 5},
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
)
def trigger_learning(repo_full_name: str, pr_id: str):
    with httpx.Client(timeout=60) as client:
        response = client.post(
            "http://learner:8004/learn",
            json={
                "repo_full_name": repo_full_name,
                "pr_id": pr_id,
            },
        )
        response.raise_for_status()

    return {"status": "success"}
