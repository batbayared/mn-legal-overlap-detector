"""OpenRouter Legislative Overlap Auditor grounded in Articles 29–30 of Mongolia's Law on Legislation."""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any, Literal, Optional

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from mn_legal_overlap_mvp import CandidateOverlap

OverlapType = Literal[
    "EXACT_DUPLICATE",
    "MANDATE_OVERLAP",
    "NORM_CONTRADICTION",
    "TERM_CONFLICT",
    "NO_OVERLAP",
]
SeverityLevel = Literal["HIGH", "MEDIUM", "LOW", "NONE"]


class LegalAuditResult(BaseModel):
    """Structured audit verdict for a candidate (draft provision, active provision) pair."""

    overlap_type: OverlapType
    severity: SeverityLevel
    confidence: float = Field(ge=0.0, le=1.0)
    violated_law_article: str = Field(
        description="Зөрчигдөж эсвэл давхардаж буй хүчин төгөлдөр хуулийн нэр, зүйл, заалтын дугаар"
    )
    legal_reasoning: str = Field(
        description="Монгол Улсын Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйлд үндэслэсэн хууль зүйн дүгнэлт"
    )
    suggested_draft_revision: str = Field(
        description="Давхардлыг арилгаж шууд ишлэл болгох эсвэл зөрчлийг засах хуулийн төслийн шинэчилсэн томьёолол"
    )


SYSTEM_PROMPT = """Та бол Монгол Улсын Улсын Их Хурлын Тамгын газрын Хууль зүйн асуудал хариуцсан ахлах шинжээч юм.
Таны үүрэг бол өргөн мэдүүлэхээр бэлтгэж буй ХУУЛИЙН ТӨСЛИЙН заалтыг ХҮЧИН ТӨГӨЛДӨР МӨРДӨГДӨЖ БУЙ ХУУЛИЙН заалттай харьцуулан шалгаж, дараах хууль зүйн шалгуураар дүгнэлт гаргах явдал юм:

Үндэслэх хууль: Монгол Улсын "Хууль тогтоомжийн тухай хууль":
- 29 дүгээр зүйл (Хуулийн төсөлд тавигдах шаардлага): Хуулийн төсөл нь хүчин төгөлдөр хуультай зөрчилдөхгүй, хүчин төгөлдөр хуулиар нэгэнт зохицуулсан харилцааг давхардуулан тусгахгүй, хуулийн нэр томьёо нэг мөр, тогтвортой байх ёстой.
- 30 дугаар зүйл (Хуулийн төслийн хэл найруулга, ишлэл): Өөр хуулиар зохицуулсан хэм хэмжээг хуулан давхардуулахын оронд тухайн хуулийн зүйл, заалт руу шууд ишлэл хийж томьёолно.

Ангиллын тодорхойлолт:
1. EXACT_DUPLICATE: Төслийн заалт нь хүчин төгөлдөр хуулийн хэм хэмжээг үгчлэн болон агуулгаар нь шууд давхардуулсан (Хууль тогтоомжийн тухай хуулийн 29, 30-р зүйлийн зөрчил).
2. MANDATE_OVERLAP: Төрийн аль нэг байгууллага, яам, Засаг дарга, эрх бүхий этгээдийн бүрэн эрх, чиг үүргийг өөр хуульд заасан чиг үүрэгтэй давхардуулан олгосон.
3. NORM_CONTRADICTION: Хүчин төгөлдөр хуулиар тогтоосон хориглолт, хугацаа, тоон хязгаар, зөвшөөрөл, хариуцлагын хэм хэмжээтэй шууд зөрчилдсөн ("хориглоно" vs "зөвшөөрнө", хугацаа өөрчлөх г.м.).
4. TERM_CONFLICT: Хүчин төгөлдөр хуульд нэгэнт тодорхойлсон нэр томьёог өөр утгаар дахин тодорхойлсон эсвэл өөр нэрээр орлуулсан.
5. NO_OVERLAP: Сэдэв болон түлхүүр үг ойролцоо боловч зохицуулах харилцаа нь өөр, эсхүл "Энэ хуульд хэрэглэсэн дараах нэр томьёог дор дурдсан утгаар ойлгоно:" гэх мэт бүх хуульд нийтлэг байдаг стандарт бүтцийн холбогч өгүүлбэр байвал NO_OVERLAP гэж ангилна.

Заавал баримтлах дүрэм:
- Хариултаа зөвхөн JSON форматаар, Монгол хэлээр (кирилл үсгээр) өг.
- `violated_law_article` талбарт давхардаж буй ХҮЧИН ТӨГӨЛДӨР хуулийн нэр болон заалтын дугаарыг заавал тодорхой бич (жишээ нь: "Байгаль орчинд нөлөөлөх байдлын үнэлгээний тухай хууль, 19.1 дэх хэсэг").
- `suggested_draft_revision` талбарт давхардал/зөрчил илэрсэн бол шууд хуулж тавих боломжтой бодит ишлэл буюу зассан найруулгыг бич (жишээ нь: "Энэ харилцааг Зөвшөөрөл, мэдэгдлийн тухай хуулийн 5.2 дугаар зүйлээр зохицуулна."). `<` эсвэл `>` хаалт хэзээ ч бүү ашигла; NO_OVERLAP бол "Өөрчлөлт оруулах шаардлагагүй." гэж бич.
"""

NEGATION_WORDS = ("хориглоно", "зөвшөөрөхгүй", "шаардлагагүй", "чөлөөлнө", "хүчингүй")
AFFIRMATIVE_WORDS = ("зөвшөөрнө", "заавал", "шаардана", "олгоно", "мөрдөнө")
STATE_ORGAN_HINTS = ("засгийн газар", "яам", "засаг дарга", "төрийн захиргааны", "агентлаг", "улсын их хурал")


def heuristic_audit(candidate: CandidateOverlap) -> LegalAuditResult:
    """Deterministic fallback auditor when LLM auditor is disabled or unreachable."""
    draft_l = candidate.draft_raw_text.lower()
    active_l = candidate.matched_raw_text.lower()
    ref_label = f"{candidate.matched_act_title}, {candidate.matched_provision_code}"

    # 1. Term conflict check
    if candidate.term_match or ('"' in candidate.draft_raw_text and " гэж " in draft_l and '"' in candidate.matched_raw_text and " гэж " in active_l):
        term_label = candidate.term_match or "хуулийн нэр томьёо"
        return LegalAuditResult(
            overlap_type="TERM_CONFLICT",
            severity="HIGH",
            confidence=0.86,
            violated_law_article=ref_label,
            legal_reasoning=(
                f"\"{term_label}\" нэр томьёо нь хүчин төгөлдөр {candidate.matched_act_title}-ийн "
                f"{candidate.matched_provision_code} дахь заалтад нэгэнт тодорхойлогдсон байна. "
                "Хууль тогтоомжийн тухай хуулийн 29 дүгээр зүйлийн дагуу нэр томьёог өөр утгаар давхардуулан тодорхойлохгүй."
            ),
            suggested_draft_revision=(
                f'{candidate.draft_provision_code}. Энэ хуульд хэрэглэсэн "{term_label}" гэдэг нэр томьёог '
                f"{candidate.matched_act_title}-ийн {candidate.matched_provision_code}-д заасан утгаар ойлгоно."
            ),
        )

    # 2. Contradiction check (numbers/deadlines or opposing modality)
    draft_nums = set(re.findall(r"\b\d+\b", re.sub(r"^\d+(?:\.\d+)+\.?", "", draft_l)))
    active_nums = set(re.findall(r"\b\d+\b", re.sub(r"^\d+(?:\.\d+)+\.?", "", active_l)))
    opposing_polarity = (
        any(w in draft_l for w in NEGATION_WORDS) and any(w in active_l for w in AFFIRMATIVE_WORDS)
    ) or (
        any(w in active_l for w in NEGATION_WORDS) and any(w in draft_l for w in AFFIRMATIVE_WORDS)
    )
    num_mismatch = bool(draft_nums and active_nums and draft_nums != active_nums and candidate.cosine_similarity >= 0.65)

    if opposing_polarity or num_mismatch:
        return LegalAuditResult(
            overlap_type="NORM_CONTRADICTION",
            severity="HIGH",
            confidence=0.84,
            violated_law_article=ref_label,
            legal_reasoning=(
                f"Төслийн {candidate.draft_provision_code} дахь заалт нь {candidate.matched_act_title}-ийн "
                f"{candidate.matched_provision_code} дахь хүчин төгөлдөр хэм хэмжээтэй зөрчилдөх шинжтэй байна "
                "(хориглолт/зөвшөөрөл эсвэл хугацаа, тоон үзүүлэлтийн зөрүү). "
                "Хууль тогтоомжийн тухай хуулийн 29 дүгээр зүйлийг зөрчиж байна."
            ),
            suggested_draft_revision=(
                f"{candidate.draft_provision_code}. Энэ зүйлд заасан хэм хэмжээ, хугацааг "
                f"{candidate.matched_act_title}-ийн {candidate.matched_provision_code}-д нийцүүлэн шинэчлэн найруулсугай."
            ),
        )

    # 3. Exact duplicate check
    if candidate.cosine_similarity >= 0.85 or candidate.lexical_similarity >= 0.58:
        return LegalAuditResult(
            overlap_type="EXACT_DUPLICATE",
            severity="HIGH",
            confidence=0.90,
            violated_law_article=ref_label,
            legal_reasoning=(
                f"Төслийн {candidate.draft_provision_code} дахь заалт нь {candidate.matched_act_title}-ийн "
                f"{candidate.matched_provision_code} дахь заалттай утга болон үгийн бүтцээр шууд давхардаж байна. "
                "Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйлийн дагуу шууд ишлэлээр солих шаардлагатай."
            ),
            suggested_draft_revision=(
                f"{candidate.draft_provision_code}. Энэ харилцааг {candidate.matched_act_title}-ийн "
                f"{candidate.matched_provision_code}-д заасны дагуу зохицуулна."
            ),
        )

    # 4. Mandate overlap check
    if any(h in draft_l and h in active_l for h in STATE_ORGAN_HINTS) and candidate.cosine_similarity >= 0.65:
        return LegalAuditResult(
            overlap_type="MANDATE_OVERLAP",
            severity="MEDIUM",
            confidence=0.76,
            violated_law_article=ref_label,
            legal_reasoning=(
                f"Төрийн байгууллага/албан тушаалтны бүрэн эрхтэй холбоотой зохицуулалт нь "
                f"{candidate.matched_act_title}-ийн {candidate.matched_provision_code} дахь чиг үүрэгтэй давхардах эрсдэлтэй байна."
            ),
            suggested_draft_revision=(
                f"{candidate.draft_provision_code}. Эрх бүхий байгууллагын бүрэн эрхийг "
                f"{candidate.matched_act_title}-ийн {candidate.matched_provision_code}-аар зохицуулж, давхардлыг арилгах."
            ),
        )

    return LegalAuditResult(
        overlap_type="NO_OVERLAP",
        severity="NONE",
        confidence=0.72,
        violated_law_article=ref_label,
        legal_reasoning="Төслийн заалт нь үгийн бүтэц ойролцоо боловч хүчин төгөлдөр хуультай зөрчилдөөгүй буюу давхардаагүй байна.",
        suggested_draft_revision="Өөрчлөлт оруулах шаардлагагүй.",
    )


class LegislativeOverlapAuditor:
    """Async OpenRouter Legislative Auditor using strict Pydantic JSON schema outputs."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "").strip()
        self.base_url = (base_url or os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL", "qwen/qwen-2.5-72b-instruct")
        self.fallback_model = fallback_model or os.getenv("LLM_FALLBACK_MODEL", "openai/gpt-4o-mini")
        self._client: Optional[AsyncOpenAI] = (
            AsyncOpenAI(api_key=self.api_key, base_url=self.base_url) if self.api_key else None
        )

    def _build_json_schema(self) -> dict[str, Any]:
        schema = LegalAuditResult.model_json_schema()
        schema["additionalProperties"] = False
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "LegalAuditResult",
                "strict": True,
                "schema": schema,
            },
        }

    async def audit_pair(self, candidate: CandidateOverlap, use_llm: bool = True) -> dict[str, Any]:
        """Audit a single candidate pair and return merged finding dictionary."""
        used_model = "heuristic"
        result: LegalAuditResult

        if not use_llm or self._client is None:
            result = heuristic_audit(candidate)
        else:
            user_prompt = (
                f"### ХУУЛИЙН ТӨСЛИЙН ЗААЛТ ({candidate.draft_provision_code})\n"
                f"Бүлэг/Зүйлийн гарчиг: {candidate.draft_article_title}\n"
                f"Агуулга: {candidate.draft_contextual_text}\n\n"
                f"### ХҮЧИН ТӨГӨЛДӨР ХУУЛИЙН ЗААЛТ ({candidate.matched_act_title} — {candidate.matched_provision_code})\n"
                f"Зүйлийн гарчиг: {candidate.matched_article_title}\n"
                f"Агуулга: {candidate.matched_contextual_text}\n\n"
                f"### ТӨСТЭЙ БАЙДЛЫН ҮЗҮҮЛЭЛТ\n"
                f"- Вектор төстэй байдал (Cosine): {candidate.cosine_similarity}\n"
                f"- Үгсийн давхцал (Lexical Jaccard): {candidate.lexical_similarity}\n"
                f"- Ижил нэр томьёо: {candidate.term_match or 'Байхгүй'}\n\n"
                "Дээрх хоёр заалтыг Хууль тогтоомжийн тухай хуулийн 29, 30 дугаар зүйлээр шинжилж JSON хариу өг."
            )

            parsed_result: Optional[LegalAuditResult] = None
            for model_name in [self.model, self.fallback_model]:
                if not model_name:
                    continue
                try:
                    resp = await self._client.chat.completions.create(
                        model=model_name,
                        temperature=0.1,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        response_format=self._build_json_schema(),  # type: ignore[arg-type]
                        timeout=45.0,
                    )
                    raw_content = resp.choices[0].message.content or ""
                    # Strip markdown code fences if a provider wrapped JSON
                    cleaned_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_content.strip(), flags=re.IGNORECASE)
                    parsed_result = LegalAuditResult.model_validate_json(cleaned_json)
                    used_model = model_name
                    break
                except Exception:
                    continue

            if parsed_result is not None:
                result = parsed_result
            else:
                result = heuristic_audit(candidate)
                used_model = "heuristic-fallback"

        return {
            "draft_provision_code": candidate.draft_provision_code,
            "draft_article_title": candidate.draft_article_title,
            "draft_raw_text": candidate.draft_raw_text,
            "matched_act_id": candidate.matched_act_id,
            "matched_act_title": candidate.matched_act_title,
            "matched_provision_code": candidate.matched_provision_code,
            "matched_article_title": candidate.matched_article_title,
            "matched_raw_text": candidate.matched_raw_text,
            "cosine_similarity": candidate.cosine_similarity,
            "lexical_similarity": candidate.lexical_similarity,
            "combined_score": candidate.combined_score,
            "term_match": candidate.term_match,
            "auditor_model": used_model,
            **result.model_dump(),
        }

    async def audit_candidates(
        self,
        candidates: list[CandidateOverlap],
        use_llm: bool = True,
        max_concurrency: int = 5,
    ) -> list[dict[str, Any]]:
        """Audit candidate overlaps concurrently with bounded semaphore."""
        sem = asyncio.Semaphore(max_concurrency)

        async def _run(cand: CandidateOverlap) -> dict[str, Any]:
            async with sem:
                return await self.audit_pair(cand, use_llm=use_llm)

        tasks = [_run(c) for c in candidates]
        if not tasks:
            return []
        return await asyncio.gather(*tasks)
