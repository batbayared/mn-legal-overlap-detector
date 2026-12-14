"""Legalinfo.mn corpus crawling, sector classification, extended parsing, and incremental sync."""

from corpus.crawler import (
    ACT_TYPES,
    CrawledActDocument,
    LegalinfoCatalogEntry,
    LegalinfoCrawler,
    canonical_legalinfo_url,
    compute_content_hash,
    detect_act_status,
    extract_adopted_date,
    extract_effective_date,
)
from corpus.extended_parser import (
    ExtendedMongolianLegalParser,
    ExtendedParsedActResult,
    ExtractedAnnexTable,
    annex_tables_to_provisions,
    extract_annex_tables_from_html,
    extract_annex_tables_from_text,
)
from corpus.incremental_sync import (
    IncrementalSyncEngine,
    SyncCandidateAct,
    SyncItemResult,
    SyncReport,
    estimate_bulk_indexing_cost,
)
from corpus.sector_classifier import LEGAL_SECTORS, classify_legal_sector

__all__ = [
    "ACT_TYPES",
    "CrawledActDocument",
    "ExtendedMongolianLegalParser",
    "ExtendedParsedActResult",
    "ExtractedAnnexTable",
    "IncrementalSyncEngine",
    "LEGAL_SECTORS",
    "LegalinfoCatalogEntry",
    "LegalinfoCrawler",
    "SyncCandidateAct",
    "SyncItemResult",
    "SyncReport",
    "annex_tables_to_provisions",
    "canonical_legalinfo_url",
    "classify_legal_sector",
    "compute_content_hash",
    "detect_act_status",
    "estimate_bulk_indexing_cost",
    "extract_adopted_date",
    "extract_annex_tables_from_html",
    "extract_annex_tables_from_text",
    "extract_effective_date",
]
