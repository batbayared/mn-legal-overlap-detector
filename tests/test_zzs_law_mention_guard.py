from ai.zzs_generator import _ANY_LAW_MENTION_RE, _law_mention_in_context

CTX = "нисгэгчгүй агаарын хөлгийн тухай хууль зөрчлийн тухай хууль монгол улсын их хурлын тухай хууль"


def _ok(text: str) -> bool:
    return all(_law_mention_in_context(m, CTX) for m in _ANY_LAW_MENTION_RE.findall(text))


def test_known_law_after_sentence_words_is_allowed():
    # Regression: leading words used to be part of the stem, so a real citation was rejected.
    assert _ok("Энэ харилцааг Зөрчлийн тухай хуулиар зохицуулна.")
    assert _ok("Хариуцлагыг Зөрчлийн тухай хуульд заасны дагуу хүлээлгэнэ.")


def test_multi_capital_law_name_is_allowed():
    assert _ok("Монгол Улсын Их Хурлын тухай хуулийн 36 дугаар зүйл.")


def test_unknown_law_is_rejected():
    assert not _ok("Энэ харилцааг Нисэхийн аюулгүй байдлын тухай хуулиар зохицуулна.")
