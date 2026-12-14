"""Automated Production UAT Smoke Suite (Matrix #1-#9) against a live FastAPI server."""

from __future__ import annotations

import argparse
import io
import json
import os
import secrets
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

import httpx
from docx import Document

ACTIVE_LAW_TITLE = "УАТ Ногоон хяналтын тухай хууль"
COMPANION_LAW_TITLE = "УАТ Салбар хоорондын уялдааны тухай хууль"
V1_DRAFT_TITLE = "УАТ Ногоон хөгжлийг дэмжих тухай хуулийн төсөл"
V2_DRAFT_TITLE = "УАТ Ногоон хөгжлийг дэмжих тухай хуулийн төсөл (v2)"

COMPANION_LAW_LINES = [
    "МОНГОЛ УЛСЫН ХУУЛЬ",
    COMPANION_LAW_TITLE,
    "1 дүгээр зүйл. Хууль хоорондын уялдаа",
    f"1.1. Хамтын хяналт, уялдааг {ACTIVE_LAW_TITLE[:-5]}хуулиар зохицуулна.",
]

ACTIVE_LAW_LINES = [
    "МОНГОЛ УЛСЫН ХУУЛЬ",
    ACTIVE_LAW_TITLE,
    "1 дүгээр зүйл. Хуулийн зорилт",
    "1.1. Энэ хуулийн зорилт нь байгаль орчинд нөлөөлөх байдлын үнэлгээ болон ногоон хөгжлийн хяналтын харилцааг зохицуулахад оршино.",
    "7 дугаар зүйл. Байгаль орчинд нөлөөлөх байдлын үнэлгээ",
    "7.1. Шинээр байгуулах болон ажиллаж байгаа үйлдвэр, үйлчилгээ, уул уурхай, барилга байгууламжийг шинэчлэх, өргөтгөх төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ.",
    "8 дугаар зүйл. Төрийн байгууллагын бүрэн эрх",
    "8.1. Засгийн газар нь байгаль орчны хяналт, зөвшөөрлийн нэгдсэн бодлогыг баталж, Байгаль орчин, уур амьсгалын өөрчлөлтийн яам хэрэгжүүлнэ.",
    "9 дүгээр зүйл. Зөвшөөрөлгүй үйл ажиллагааг хориглох",
    "9.1. Тусгай зөвшөөрөлгүйгээр уул уурхайн олборлолт эрхлэхийг хориглох бөгөөд өргөдлийг ажлын 10 өдрийн дотор шийдвэрлэнэ.",
]

V1_DRAFT_LINES = [
    "МОНГОЛ УЛСЫН ХУУЛЬ",
    V1_DRAFT_TITLE,
    "1 дүгээр зүйл. Хуулийн зорилт",
    "1.1. Энэ хуулийн зорилт нь байгаль орчинд ээлтэй ногоон хөрөнгө оруулалтыг дэмжихэд оршино.",
    "4 дүгээр зүйл. Байгаль орчны нөлөөллийн үнэлгээ",
    "4.1. Шинээр байгуулах болон ажиллаж байгаа үйлдвэр, үйлчилгээ, уул уурхай, барилга байгууламжийг шинэчлэх, өргөтгөх төсөл хэрэгжүүлэгч нь байгаль орчинд нөлөөлөх байдлын ерөнхий үнэлгээг заавал хийлгэнэ.",
    "5 дугаар зүйл. Зөвшөөрлийн хугацаа",
    "5.2. Тусгай зөвшөөрөлгүйгээр уул уурхайн олборлолт эрхлэхийг түр зөвшөөрөх бөгөөд өргөдлийг ажлын 5 өдрийн дотор шийдвэрлэнэ.",
    "6 дугаар зүйл. Төрийн байгууллагын хамтын ажиллагаа",
    f"6.1. Засгийн газар болон Байгаль орчин, уур амьсгалын өөрчлөлтийн яам нь {ACTIVE_LAW_TITLE}-ийн хэрэгжилтийг хангаж, хамтран ажиллана.",
]

V2_DRAFT_TEXT = "\n".join(
    [
        "1 дүгээр зүйл. Хуулийн зорилт",
        "1.1. Энэ хуулийн зорилт нь байгаль орчинд ээлтэй ногоон хөрөнгө оруулалтыг дэмжихэд оршино.",
        "4 дүгээр зүйл. Ишлэлийн зохицуулалт",
        f"4.1. Төсөл хэрэгжүүлэгчийн байгаль орчинд нөлөөлөх байдлын үнэлгээтэй холбогдсон харилцааг {ACTIVE_LAW_TITLE}ар зохицуулна.".replace(
            "хуульар", "хуулиар"
        ),
        "5 дугаар зүйл. Зөвшөөрлийн зохицуулалт",
        f"5.2. Тусгай зөвшөөрөл олгох болон хяналт тавих харилцааг {ACTIVE_LAW_TITLE}ар зохицуулна.".replace(
            "хуульар", "хуулиар"
        ),
    ]
)


@dataclass
class CheckStep:
    """Single UAT smoke check result."""

    name: str
    passed: bool
    detail: str
    elapsed_ms: float


def _build_docx_bytes(lines: Sequence[str]) -> bytes:
    doc = Document()
    for line in lines:
        doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _stream_job_until_done(client: httpx.Client, job_id: str, headers: dict[str, str]) -> dict[str, Any]:
    """Consume SSE frames from /api/v1/jobs/{job_id}/stream until completed or failed."""
    last_event: Optional[dict[str, Any]] = None
    with client.stream("GET", f"/api/v1/jobs/{job_id}/stream", headers=headers) as resp:
        _require(resp.status_code == 200, f"SSE stream returned HTTP {resp.status_code}")
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            payload_str = line[len("data:") :].strip()
            if not payload_str:
                continue
            event = json.loads(payload_str)
            last_event = event
            status = event.get("status")
            if status == "completed":
                return event
            if status == "failed":
                raise AssertionError(f"Async audit job {job_id} failed: {event.get('error_text') or event}")
    raise AssertionError(f"SSE stream closed before completion for job {job_id}: last={last_event}")


def run_uat_smoke(
    base_url: str,
    admin_user: str,
    admin_pass: str,
    keep_users: bool = False,
    use_llm: bool = False,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Execute UAT Matrix checks #1-#9 end-to-end against a live server."""
    checks: list[CheckStep] = []
    created_user_ids: dict[str, str] = {}
    admin_token: Optional[str] = None

    def _run_step(name: str, fn: Any) -> Any:
        t0 = time.perf_counter()
        try:
            res = fn()
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            detail = res if isinstance(res, str) else "ok"
            checks.append(CheckStep(name=name, passed=True, detail=detail, elapsed_ms=elapsed))
            return res
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            checks.append(CheckStep(name=name, passed=False, detail=str(exc), elapsed_ms=elapsed))
            raise

    failure_error: Optional[str] = None

    with httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout) as client:
        lawyer_pass = f"UatLawyer!{secrets.token_urlsafe(8)}"
        reader_pass = f"UatReader!{secrets.token_urlsafe(8)}"

        try:
            # 1. Health & unauthenticated guard
            def step_health_and_unauth() -> str:
                r_health = client.get("/health")
                _require(r_health.status_code == 200, f"/health returned {r_health.status_code}")
                body = r_health.json()
                _require(body.get("status") == "ok", f"/health status not ok: {body}")
                r_unauth = client.get("/api/v1/laws")
                _require(r_unauth.status_code == 401, f"Unauthenticated /api/v1/laws returned {r_unauth.status_code}")
                return f"backend={body.get('backend')} ai_mode={body.get('ai_mode')}"

            _run_step("1_health_and_unauth_401", step_health_and_unauth)

            # 2. Admin login + provision uat_lawyer & uat_reader
            def step_admin_and_users() -> dict[str, str]:
                nonlocal admin_token
                r_adm = client.post(
                    "/api/v1/auth/login",
                    json={"username": admin_user, "password": admin_pass},
                )
                _require(r_adm.status_code == 200, f"Admin login failed: {r_adm.status_code} {r_adm.text}")
                admin_token = r_adm.json()["access_token"]
                adm_hdr = _auth_header(admin_token)

                r_law_u = client.post(
                    "/api/v1/admin/users",
                    headers=adm_hdr,
                    json={
                        "username": "uat_lawyer",
                        "password": lawyer_pass,
                        "role": "lawyer",
                        "email": "uat_lawyer@example.mn",
                        "daily_quota": 100,
                        "is_active": True,
                    },
                )
                _require(r_law_u.status_code == 200, f"Create uat_lawyer failed: {r_law_u.status_code} {r_law_u.text}")
                created_user_ids["uat_lawyer"] = str(r_law_u.json()["user"]["id"])

                r_rdr_u = client.post(
                    "/api/v1/admin/users",
                    headers=adm_hdr,
                    json={
                        "username": "uat_reader",
                        "password": reader_pass,
                        "role": "reader",
                        "email": "uat_reader@example.mn",
                        "daily_quota": 100,
                        "is_active": True,
                    },
                )
                _require(r_rdr_u.status_code == 200, f"Create uat_reader failed: {r_rdr_u.status_code} {r_rdr_u.text}")
                created_user_ids["uat_reader"] = str(r_rdr_u.json()["user"]["id"])

                tok_l = client.post(
                    "/api/v1/auth/login",
                    json={"username": "uat_lawyer", "password": lawyer_pass},
                )
                _require(tok_l.status_code == 200, f"uat_lawyer login failed: {tok_l.status_code}")
                tok_r = client.post(
                    "/api/v1/auth/login",
                    json={"username": "uat_reader", "password": reader_pass},
                )
                _require(tok_r.status_code == 200, f"uat_reader login failed: {tok_r.status_code}")
                return {
                    "lawyer_token": tok_l.json()["access_token"],
                    "reader_token": tok_r.json()["access_token"],
                }

            tokens = _run_step("2_admin_login_and_user_provisioning", step_admin_and_users)
            lawyer_hdr = _auth_header(tokens["lawyer_token"])
            reader_hdr = _auth_header(tokens["reader_token"])

            # 3. Ingest active sample .docx laws & verify GET /api/v1/laws
            active_docx = _build_docx_bytes(ACTIVE_LAW_LINES)
            companion_docx = _build_docx_bytes(COMPANION_LAW_LINES)

            def step_ingest_active_law() -> str:
                r_ing = client.post(
                    "/api/v1/laws/ingest/docx",
                    headers=lawyer_hdr,
                    files={
                        "file": (
                            "uat_active_law.docx",
                            active_docx,
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        )
                    },
                    data={
                        "act_type": "Хууль",
                        "title_override": ACTIVE_LAW_TITLE,
                        "keep_tables": "false",
                    },
                )
                _require(r_ing.status_code == 200, f"Active law ingest failed: {r_ing.status_code} {r_ing.text}")
                r_comp = client.post(
                    "/api/v1/laws/ingest/docx",
                    headers=lawyer_hdr,
                    files={
                        "file": (
                            "uat_companion_law.docx",
                            companion_docx,
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        )
                    },
                    data={
                        "act_type": "Хууль",
                        "title_override": COMPANION_LAW_TITLE,
                        "keep_tables": "false",
                    },
                )
                _require(r_comp.status_code == 200, f"Companion law ingest failed: {r_comp.status_code} {r_comp.text}")
                r_laws = client.get("/api/v1/laws", headers=lawyer_hdr, params={"search": "УАТ"})
                _require(r_laws.status_code == 200, f"GET /api/v1/laws failed: {r_laws.status_code}")
                acts = r_laws.json().get("acts", [])
                _require(
                    any(a.get("title") == ACTIVE_LAW_TITLE for a in acts),
                    f"Ingested law '{ACTIVE_LAW_TITLE}' missing from GET /api/v1/laws",
                )
                _require(
                    all(not a.get("is_draft") for a in acts),
                    "GET /api/v1/laws leaked draft act(s)",
                )
                return f"ingested={ACTIVE_LAW_TITLE} acts_matched={len(acts)}"

            _run_step("3_ingest_active_docx_and_list_laws", step_ingest_active_law)

            # 4. Reader RBAC 403 checks
            def step_reader_rbac_403() -> str:
                r_adm = client.get("/api/v1/admin/users", headers=reader_hdr)
                _require(r_adm.status_code == 403, f"Reader GET /api/v1/admin/users expected 403, got {r_adm.status_code}")
                r_rev = client.patch(
                    "/api/v1/findings/00000000-0000-0000-0000-000000000001/review",
                    headers=reader_hdr,
                    json={"review_status": "confirmed", "review_note": "should fail"},
                )
                _require(r_rev.status_code == 403, f"Reader PATCH finding review expected 403, got {r_rev.status_code}")
                return "reader blocked with 403 on admin & review endpoints"

            _run_step("4_reader_rbac_403_enforcement", step_reader_rbac_403)

            # 5. Async audit job + SSE stream on v1 draft .docx
            v1_docx = _build_docx_bytes(V1_DRAFT_LINES)

            def step_async_audit_sse() -> dict[str, Any]:
                r_job = client.post(
                    "/api/v1/jobs/audit",
                    headers=lawyer_hdr,
                    files={
                        "file": (
                            "uat_draft_v1.docx",
                            v1_docx,
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        )
                    },
                    data={
                        "title": V1_DRAFT_TITLE,
                        "threshold": "0.52",
                        "top_k": "3",
                        "use_llm": "true" if use_llm else "false",
                    },
                )
                _require(r_job.status_code == 200, f"POST /api/v1/jobs/audit failed: {r_job.status_code} {r_job.text}")
                job_id = r_job.json()["job_id"]
                final_event = _stream_job_until_done(client, job_id, headers=lawyer_hdr)
                report = final_event.get("result_json")
                if not isinstance(report, dict):
                    raise AssertionError("Completed SSE event missing result_json")
                _require(bool(report.get("findings")), f"Expected non-empty findings, got {report.get('findings')}")
                _require(bool(report.get("gaps")), f"Expected non-empty gaps, got {report.get('gaps')}")
                _require(bool(report.get("kg_insights")), f"Expected non-empty kg_insights, got {report.get('kg_insights')}")
                _require(bool(report.get("zzs_proposals")), f"Expected non-empty zzs_proposals, got {report.get('zzs_proposals')}")
                _require(bool(report.get("disclaimer")), "Expected non-empty disclaimer")
                return report

            v1_report = _run_step("5_async_audit_job_and_sse_stream", step_async_audit_sse)
            v1_audit_id = str(v1_report["audit_id"])
            first_finding_id = str(v1_report["findings"][0]["id"])

            # 6. Review finding
            def step_review_finding() -> str:
                r_rev = client.patch(
                    f"/api/v1/findings/{first_finding_id}/review",
                    headers=lawyer_hdr,
                    json={"review_status": "confirmed", "review_note": "UAT smoke confirmed"},
                )
                _require(r_rev.status_code == 200, f"Review finding failed: {r_rev.status_code} {r_rev.text}")
                finding = r_rev.json().get("finding", {})
                _require(finding.get("review_status") == "confirmed", f"Unexpected review_status: {finding}")
                return f"finding_id={first_finding_id} status=confirmed"

            _run_step("6_review_finding_confirmed", step_review_finding)

            # 7. Export MNS 5140 DOCX, PDF & Redline DOCX
            def step_exports() -> str:
                r_docx = client.post("/api/v1/exports/mns5140/docx", headers=lawyer_hdr, json=v1_report)
                _require(r_docx.status_code == 200, f"MNS5140 DOCX failed: {r_docx.status_code}")
                _require(r_docx.content.startswith(b"PK"), "MNS5140 DOCX missing PK zip magic bytes")

                r_pdf = client.post("/api/v1/exports/mns5140/pdf", headers=lawyer_hdr, json=v1_report)
                _require(r_pdf.status_code == 200, f"MNS5140 PDF failed: {r_pdf.status_code}")
                _require(r_pdf.content.startswith(b"%PDF-"), "MNS5140 PDF missing %PDF- header")

                r_red = client.post(
                    "/api/v1/exports/redline/docx",
                    headers=lawyer_hdr,
                    files={
                        "file": (
                            "uat_draft_v1.docx",
                            v1_docx,
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        )
                    },
                    data={"findings_json": json.dumps(v1_report["findings"], ensure_ascii=False)},
                )
                _require(r_red.status_code == 200, f"Redline DOCX failed: {r_red.status_code} {r_red.text}")
                _require(r_red.content.startswith(b"PK"), "Redline DOCX missing PK zip magic bytes")
                return f"docx={len(r_docx.content)}B pdf={len(r_pdf.content)}B redline={len(r_red.content)}B"

            _run_step("7_mns5140_docx_pdf_and_redline_exports", step_exports)

            # 8. v2 draft audit + compare resolved_count >= 1
            def step_v2_and_compare() -> str:
                r_v2 = client.post(
                    "/api/v1/drafts/audit/text",
                    headers=lawyer_hdr,
                    json={
                        "title": V2_DRAFT_TITLE,
                        "raw_text": V2_DRAFT_TEXT,
                        "threshold": 0.52,
                        "top_k": 3,
                        "use_llm": use_llm,
                        "use_reranker": True,
                        "save_findings": True,
                    },
                )
                _require(r_v2.status_code == 200, f"v2 text audit failed: {r_v2.status_code} {r_v2.text}")
                v2_audit_id = str(r_v2.json()["audit_id"])
                r_cmp = client.get(
                    "/api/v1/audits/compare",
                    headers=lawyer_hdr,
                    params={"v1_id": v1_audit_id, "v2_id": v2_audit_id},
                )
                _require(r_cmp.status_code == 200, f"Audit compare failed: {r_cmp.status_code} {r_cmp.text}")
                cmp_data = r_cmp.json()
                _require(
                    int(cmp_data.get("resolved_count", 0)) >= 1,
                    f"Expected resolved_count >= 1, got {cmp_data}",
                )
                return v2_audit_id

            v2_audit_id = _run_step("8_v2_draft_audit_and_compare", step_v2_and_compare)

            # 9. Isolation, corrupted upload, cleanup, logout revocation & user deactivation
            def step_isolation_corrupt_cleanup() -> str:
                r_iso_cmp = client.get(
                    "/api/v1/audits/compare",
                    headers=reader_hdr,
                    params={"v1_id": v1_audit_id, "v2_id": v2_audit_id},
                )
                _require(r_iso_cmp.status_code == 403, f"Reader compare expected 403, got {r_iso_cmp.status_code}")
                r_iso_del = client.delete(f"/api/v1/audits/{v1_audit_id}", headers=reader_hdr)
                _require(r_iso_del.status_code == 403, f"Reader delete expected 403, got {r_iso_del.status_code}")

                r_bad = client.post(
                    "/api/v1/drafts/audit/docx",
                    headers=lawyer_hdr,
                    files={
                        "file": (
                            "bad.docx",
                            b"NOT_A_DOCX",
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        )
                    },
                )
                _require(
                    r_bad.status_code in (400, 415),
                    f"Corrupted upload expected 400/415 (never 500), got {r_bad.status_code}",
                )

                r_del_1 = client.delete(f"/api/v1/audits/{v1_audit_id}", headers=lawyer_hdr)
                _require(r_del_1.status_code == 200, f"Delete v1 audit failed: {r_del_1.status_code}")
                r_del_2 = client.delete(f"/api/v1/audits/{v2_audit_id}", headers=lawyer_hdr)
                _require(r_del_2.status_code == 200, f"Delete v2 audit failed: {r_del_2.status_code}")

                r_logout = client.post("/api/v1/auth/logout", headers=lawyer_hdr)
                _require(r_logout.status_code == 200, f"Logout failed: {r_logout.status_code}")
                r_after_logout = client.get("/api/v1/laws", headers=lawyer_hdr)
                _require(
                    r_after_logout.status_code == 401,
                    f"Token after logout expected 401, got {r_after_logout.status_code}",
                )
                return "isolation=403 corrupt_upload=rejected cleanup=200 logout=401"

            _run_step("9_isolation_corrupt_upload_cleanup_logout", step_isolation_corrupt_cleanup)
        except Exception as exc:
            failure_error = str(exc)
        finally:
            if not keep_users and admin_token and created_user_ids:
                adm_hdr = _auth_header(admin_token)
                deactivated: list[str] = []
                for uname, uid in created_user_ids.items():
                    try:
                        resp = client.delete(f"/api/v1/admin/users/{uid}", headers=adm_hdr)
                        if resp.status_code == 200:
                            deactivated.append(uname)
                    except Exception:
                        pass
                checks.append(
                    CheckStep(
                        name="10_deactivate_temp_uat_users",
                        passed=len(deactivated) == len(created_user_ids),
                        detail=f"deactivated={deactivated}",
                        elapsed_ms=0.0,
                    )
                )

    all_passed = all(c.passed for c in checks) and failure_error is None
    result: dict[str, Any] = {
        "status": "PASS" if all_passed else "FAIL",
        "target_url": base_url,
        "checks_passed": sum(1 for c in checks if c.passed),
        "checks_total": len(checks),
        "checks": [asdict(c) for c in checks],
    }
    if failure_error is not None:
        result["error"] = failure_error
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated UAT Matrix #1-#9 Smoke Suite for Mongolian Legal Overlap Detector."
    )
    parser.add_argument("--url", default="http://127.0.0.1:18092", help="Live FastAPI base URL")
    parser.add_argument("--admin-user", default="admin", help="Admin username (default: admin)")
    parser.add_argument(
        "--admin-pass",
        default=os.getenv("UAT_ADMIN_PASS") or os.getenv("DEV_SEED_PASSWORD") or "",
        help="Admin password (or set UAT_ADMIN_PASS / DEV_SEED_PASSWORD)",
    )
    parser.add_argument("--keep-users", action="store_true", help="Do not deactivate temporary UAT users")
    parser.add_argument("--use-llm", action="store_true", help="Enable LLM mode during UAT audit jobs")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP client timeout in seconds")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if not args.admin_pass:
        print("Error: --admin-pass (or UAT_ADMIN_PASS / DEV_SEED_PASSWORD) is required.", file=sys.stderr)
        return 2

    try:
        report = run_uat_smoke(
            base_url=args.url,
            admin_user=args.admin_user,
            admin_pass=args.admin_pass,
            keep_users=args.keep_users,
            use_llm=args.use_llm,
            timeout=args.timeout,
        )
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
