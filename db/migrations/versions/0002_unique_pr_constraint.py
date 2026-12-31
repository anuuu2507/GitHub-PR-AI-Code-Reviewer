"""Add unique constraint to pull requests

Revision ID: 0002
Revises: 0001
"""

from typing import Sequence, Union
from alembic import op

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_unique_constraint(
        "uq_pr_repo_number_sha",
        "pull_requests",
        ["repo_full_name", "pr_number", "head_sha"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "uq_pr_repo_number_sha",
        "pull_requests",
        type_="unique",
    )