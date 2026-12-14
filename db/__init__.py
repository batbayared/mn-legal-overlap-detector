"""Database storage backends for the Mongolian Legislative Overlap Detector."""

from db.postgres_store import CandidateOverlapWithSource, PostgresLegalStore

__all__ = ["PostgresLegalStore", "CandidateOverlapWithSource"]
