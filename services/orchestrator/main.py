import time
import traceback

import httpx
import jwt
from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from models import Settings, Finding, Pattern, PullRequest, AnalyzeRequest
from graph import build_graph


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


async def update_pr_status(pr_id, status: str):
    print(f"[STATUS] Updating PR {pr_id} to {status}", flush=True)

    async with AsyncSessionLocal() as session:
        await session.execute(
            update(PullRequest)
            .where(PullRequest.id == pr_id)
            .values(status=status)
        )
        await session.commit()

    print(f"[STATUS] Updated PR status to {status}", flush=True)


@app.post("/analyze")
async def analyze(request: AnalyzeRequest):
    start_time = time.time()

    print("=" * 60, flush=True)
    print("[STEP 1] /analyze endpoint reached", flush=True)
    print(f"[INFO] Repository: {request.repo_full_name}", flush=True)
    print(f"[INFO] PR Number: {request.pr_number}", flush=True)
    print(f"[INFO] PR ID: {request.pr_id}", flush=True)
    print("=" * 60, flush=True)

    try:
        # STEP 2: Update PR status
        print("[STEP 2] Updating PR status...", flush=True)

        await update_pr_status(request.pr_id, "analyzing")

        # STEP 3: Generate GitHub installation token
        print("[STEP 3] Generating GitHub installation token...", flush=True)

        token = await get_installation_token(request.installation_id)

        print("[STEP 3] GitHub token generated successfully", flush=True)

        # STEP 4: Fetch PR diff
        print("[STEP 4] Fetching GitHub PR diff...", flush=True)

        diff = await fetch_diff(
            request.repo_full_name,
            request.pr_number,
            token,
        )

        print(
            f"[STEP 4] Diff fetched successfully. Length: {len(diff)} characters",
            flush=True,
        )

        if not diff.strip():
            raise HTTPException(
                status_code=422,
                detail="Pull request diff is empty",
            )

        # STEP 5: Fetch repository patterns
        print("[STEP 5] Fetching learned patterns from database...", flush=True)

        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(Pattern)
                .where(
                    Pattern.repo_full_name == request.repo_full_name
                )
                .order_by(Pattern.frequency.desc())
                .limit(10)
            )

            patterns = [
                row.pattern_text
                for row in result.scalars().all()
            ]

        print(
            f"[STEP 5] Retrieved {len(patterns)} patterns",
            flush=True,
        )

        # STEP 6: Build LangGraph
        print("[STEP 6] Building review graph...", flush=True)

        graph = build_graph()

        print("[STEP 6] Review graph built successfully", flush=True)

        # STEP 7: Run AI review
        print("[STEP 7] Starting LangGraph AI review...", flush=True)
        print("[INFO] This step may take several minutes with local Ollama.", flush=True)

        graph_start = time.time()

        state = await graph.ainvoke(
            {
                "diff": diff,
                "patterns": patterns,
                "findings": [],
            }
        )

        graph_elapsed = round(time.time() - graph_start, 2)

        findings_data = state.get("findings", [])

        print(
            f"[STEP 7] AI review completed in {graph_elapsed} seconds",
            flush=True,
        )
        print(
            f"[STEP 7] Total findings: {len(findings_data)}",
            flush=True,
        )

        # STEP 8: Save findings
        print("[STEP 8] Saving findings to database...", flush=True)

        async with AsyncSessionLocal() as session:
            await session.execute(
                delete(Finding).where(
                    Finding.pr_id == request.pr_id
                )
            )

            for finding in findings_data:
                session.add(
                    Finding(
                        pr_id=request.pr_id,
                        file=finding.get("file"),
                        line=finding.get("line"),
                        severity=finding.get("severity"),
                        message=finding.get("message"),
                        agent=finding.get("agent"),
                    )
                )

            await session.commit()

        print("[STEP 8] Findings saved successfully", flush=True)

        # STEP 9: Post review to GitHub
        print("[STEP 9] Sending findings to reviewer service...", flush=True)

        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                "http://reviewer:8003/post-review",
                json={
                    "pr_id": str(request.pr_id),
                    "repo_full_name": request.repo_full_name,
                    "pr_number": request.pr_number,
                    "installation_id": request.installation_id,
                    "findings": findings_data,
                },
            )

            response.raise_for_status()

        print("[STEP 9] GitHub review posted successfully", flush=True)

        total_elapsed = round(time.time() - start_time, 2)

        print("=" * 60, flush=True)
        print("[SUCCESS] PR analysis completed", flush=True)
        print(f"[SUCCESS] Findings: {len(findings_data)}", flush=True)
        print(f"[SUCCESS] Total time: {total_elapsed} seconds", flush=True)
        print("=" * 60, flush=True)

        return {
            "status": "success",
            "findings_count": len(findings_data),
        }

    except Exception as exc:
        print("=" * 60, flush=True)
        print("[ERROR] PR analysis failed", flush=True)
        print(f"[ERROR] {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        print("=" * 60, flush=True)

        try:
            await update_pr_status(request.pr_id, "review_failed")
        except Exception:
            print("[ERROR] Could not update PR status", flush=True)
            traceback.print_exc()

        raise


async def get_installation_token(installation_id: int) -> str:
    print("[GITHUB] Creating installation JWT...", flush=True)

    now = int(time.time())

    payload = {
        "iat": now - 60,
        "exp": now + 600,
        "iss": settings.github_app_id,
    }

    private_key = settings.github_app_private_key.replace("\\n", "\n")

    encoded_jwt = jwt.encode(
        payload,
        private_key,
        algorithm="RS256",
    )

    print("[GITHUB] Requesting installation access token...", flush=True)

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            f"https://api.github.com/app/installations/{installation_id}/access_tokens",
            headers={
                "Authorization": f"Bearer {encoded_jwt}",
                "Accept": "application/vnd.github.v3+json",
            },
        )

        response.raise_for_status()

        token = response.json()["token"]

    print("[GITHUB] Installation access token received", flush=True)

    return token


async def fetch_diff(repo_full_name, pr_number, token):
    print(f"[GITHUB] Fetching diff for {repo_full_name} PR #{pr_number}", flush=True)

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.get(
            f"https://api.github.com/repos/{repo_full_name}/pulls/{pr_number}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github.v3.diff",
            },
        )

        response.raise_for_status()

        diff = response.text

    print(f"[GITHUB] Diff response received: {len(diff)} characters", flush=True)

    return diff