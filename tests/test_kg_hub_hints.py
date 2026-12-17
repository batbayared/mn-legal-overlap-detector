from ai.kg_analyzer import _HUB_LAW_HINTS_NORM, _canonicalize_law_name


def test_hub_hint_matches_title_with_comma() -> None:
    # normalize_term strips commas from law titles, so hints must be normalized the same way.
    norm_title = _canonicalize_law_name("Зөвшөөрөл, мэдэгдлийн тухай хууль")
    assert any(hub in norm_title for hub in _HUB_LAW_HINTS_NORM)
