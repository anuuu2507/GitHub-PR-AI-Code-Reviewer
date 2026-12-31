
import os

import httpx
from celery import Celery


redis_url = os.environ.get(
    "REDIS_URL",
    "redis://redis:6379/0",
)


app = Celery(
    "webhook",
    broker=redis_url,
    backend=redis_url,
)


app.conf.update(
    task_routes={
        "analyze_pr": {"queue": "webhook"},
        "trigger_learning": {"queue": "learning"},
    },
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
)


class RetryableHTTPStatusError(httpx.HTTPError):
    pass


def post_request(url: str, payload: dict, timeout: int):
    with httpx.Client(timeout=timeout) as client:

        response = client.post(
            url,
            json=payload,
        )

        # Retry temporary server/rate-limit errors only.
        if response.status_code in (408, 429) or response.status_code >= 500:
            raise RetryableHTTPStatusError(
                f"Temporary HTTP error: {response.status_code}"
            )

        # Permanent 4xx errors fail immediately.
        response.raise_for_status()

        return response


@app.task(
    name="analyze_pr",
    autoretry_for=(
        httpx.TransportError,
        RetryableHTTPStatusError,
    ),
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

    post_request(
        "http://orchestrator:8002/analyze",
        {
            "pr_id": pr_id,
            "pr_number": pr_number,
            "repo_full_name": repo_full_name,
            "head_sha": head_sha,
            "installation_id": installation_id,
        },
        timeout=120,
    )

    return {"status": "success"}


@app.task(
    name="trigger_learning",
    autoretry_for=(
        httpx.TransportError,
        RetryableHTTPStatusError,
    ),
    retry_kwargs={"max_retries": 5},
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
)
def trigger_learning(
    repo_full_name: str,
    pr_id: str,
):

    post_request(
        "http://learner:8004/learn",
        {
            "repo_full_name": repo_full_name,
            "pr_id": pr_id,
        },
        timeout=60,
    )

    return {"status": "success"}
