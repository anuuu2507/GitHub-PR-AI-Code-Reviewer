
import hashlib
import hmac

from fastapi import FastAPI, HTTPException, Request
from prometheus_fastapi_instrumentator import Instrumentator
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from models import Settings, PullRequest
from worker import analyze_pr, trigger_learning


settings = Settings()

engine = create_async_engine(settings.database_url)

AsyncSessionLocal = sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

app = FastAPI()
Instrumentator().instrument(app).expose(app)


@app.get("/health")
async def health():
    return {"status": "ok"}


def verify_github_signature(payload: bytes, signature: str) -> bool:
    secret = settings.github_webhook_secret

    if not secret or not signature:
        return False

    expected_signature = "sha256=" + hmac.new(
        secret.encode("utf-8"),
        payload,
        hashlib.sha256,
    ).hexdigest()

    return hmac.compare_digest(expected_signature, signature)


async def set_pr_status(pr_id, status: str):
    async with AsyncSessionLocal() as session:
        await session.execute(
            update(PullRequest)
            .where(PullRequest.id == pr_id)
            .values(status=status)
        )
        await session.commit()


@app.post("/events", status_code=202)
async def receive_event(request: Request):

    raw_body = await request.body()

    signature = request.headers.get(
        "X-Hub-Signature-256", ""
    )

    if not verify_github_signature(raw_body, signature):
        raise HTTPException(
            status_code=401,
            detail="Invalid webhook signature",
        )

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid JSON payload",
        )

    action = body.get("action", "")
    pull_request = body.get("pull_request", {})
    repository = body.get("repository", {})

    repo_full_name = repository.get("full_name", "")
    pr_number = pull_request.get("number")

    if not repo_full_name or not pr_number:
        raise HTTPException(
            status_code=400,
            detail="Missing repository name or PR number",
        )

    if action == "closed" and pull_request.get("merged"):

        async with AsyncSessionLocal() as session:

            result = await session.execute(
                select(PullRequest)
                .where(
                    PullRequest.repo_full_name == repo_full_name,
                    PullRequest.pr_number == pr_number,
                )
                .order_by(PullRequest.created_at.desc())
                .limit(1)
            )

            pr = result.scalar_one_or_none()

            if not pr:
                return {"status": "accepted"}

            queued_result = await session.execute(
                update(PullRequest)
                .where(
                    PullRequest.id == pr.id,
                    PullRequest.status.notin_(
                        ["learning_queued", "learned"]
                    ),
                )
                .values(status="learning_queued")
                .returning(PullRequest.id)
            )

            learning_pr_id = queued_result.scalar_one_or_none()

            await session.commit()

        if learning_pr_id is not None:
            try:
                trigger_learning.apply_async(
                    args=[
                        repo_full_name,
                        str(learning_pr_id),
                    ],
                    queue="learning",
                )
            except Exception as exc:
                await set_pr_status(
                    learning_pr_id,
                    "learning_queue_failed",
                )
                raise HTTPException(
                    status_code=503,
                    detail="Could not queue learning task",
                ) from exc

        return {"status": "accepted"}

    if action not in (
        "opened",
        "reopened",
        "synchronize",
    ):
        return {"status": "skipped"}

    head_sha = pull_request.get("head", {}).get("sha", "")

    installation_id = body.get(
        "installation", {}
    ).get("id", 0)

    if not head_sha or not installation_id:
        raise HTTPException(
            status_code=400,
            detail="Missing head SHA or installation ID",
        )

    async with AsyncSessionLocal() as session:

        stmt = (
            insert(PullRequest)
            .values(
                repo_full_name=repo_full_name,
                pr_number=pr_number,
                head_sha=head_sha,
                installation_id=installation_id,
                status="pending",
            )
            .on_conflict_do_nothing(
                index_elements=[
                    "repo_full_name",
                    "pr_number",
                    "head_sha",
                ]
            )
            .returning(PullRequest.id)
        )

        result = await session.execute(stmt)

        pr_id = result.scalar_one_or_none()

        if pr_id is None:
            result = await session.execute(
                select(PullRequest).where(
                    PullRequest.repo_full_name == repo_full_name,
                    PullRequest.pr_number == pr_number,
                    PullRequest.head_sha == head_sha,
                )
            )

            existing_pr = result.scalar_one_or_none()

            if not existing_pr or existing_pr.status != "queue_failed":
                return {"status": "already_processing"}

            pr_id = existing_pr.id

            await session.execute(
                update(PullRequest)
                .where(PullRequest.id == pr_id)
                .values(status="pending")
            )

        await session.commit()

        pr_id = str(pr_id)

    try:
        analyze_pr.apply_async(
            args=[
                pr_id,
                pr_number,
                repo_full_name,
                head_sha,
                installation_id,
            ],
            queue="webhook",
        )
    except Exception as exc:
        await set_pr_status(
            pr_id,
            "queue_failed",
        )
        raise HTTPException(
            status_code=503,
            detail="Could not queue analysis task",
        ) from exc

    return {"status": "accepted"}
