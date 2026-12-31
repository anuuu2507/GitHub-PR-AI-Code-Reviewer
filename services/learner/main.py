
from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from models import Settings, Finding, Pattern, PullRequest, LearnRequest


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


@app.post("/learn")
async def learn(request: LearnRequest):

    async with AsyncSessionLocal() as session:

        try:
            # Lock the PR row to prevent concurrent duplicate learning.
            result = await session.execute(
                select(PullRequest)
                .where(PullRequest.id == request.pr_id)
                .with_for_update()
            )

            pr = result.scalar_one_or_none()

            if not pr:
                raise HTTPException(
                    status_code=404,
                    detail="Pull request not found",
                )

            if pr.status == "learned":
                return {"status": "already_learned"}

            if pr.status != "learning_queued":
                raise HTTPException(
                    status_code=409,
                    detail=f"PR is not ready for learning: {pr.status}",
                )

            if pr.repo_full_name != request.repo_full_name:
                raise HTTPException(
                    status_code=400,
                    detail="Repository does not match pull request",
                )

            result = await session.execute(
                select(Finding).where(
                    Finding.pr_id == request.pr_id,
                    Finding.severity.in_(["warning", "error"]),
                    Finding.message.is_not(None),
                )
            )

            findings = result.scalars().all()

            for finding in findings:
                stmt = (
                    insert(Pattern)
                    .values(
                        repo_full_name=request.repo_full_name,
                        pattern_text=finding.message,
                        frequency=1,
                    )
                    .on_conflict_do_update(
                        index_elements=[
                            "repo_full_name",
                            "pattern_text",
                        ],
                        set_={
                            "frequency": Pattern.frequency + 1,
                        },
                    )
                )

                await session.execute(stmt)

            await session.execute(
                update(PullRequest)
                .where(PullRequest.id == request.pr_id)
                .values(status="learned")
            )

            await session.commit()

            return {
                "status": "ok",
                "patterns_updated": len(findings),
            }

        except Exception:
            await session.rollback()
            raise
