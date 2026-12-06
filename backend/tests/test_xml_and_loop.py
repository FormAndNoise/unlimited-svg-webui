from __future__ import annotations

from backend.loop_detector import LoopDetector
from backend.xml_utils import extract_and_validate_svg


def test_extract_valid_svg_with_surrounding_text() -> None:
    raw = (
        "Here is your SVG:\n"
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">\n'
        '  <circle cx="50" cy="50" r="40" fill="#ff0000"/>\n'
        "</svg>\n"
        "Done."
    )
    res = extract_and_validate_svg(raw)
    assert res.valid_xml is True
    assert res.parse_error is None
    assert res.svg_text is not None
    assert res.svg_text.startswith("<svg ")
    assert res.svg_text.endswith("</svg>")


def test_extract_malformed_xml_reports_exact_line_and_col() -> None:
    # Line 1: prefix text
    # Line 2: <svg ...>
    # Line 3:   <path d="M0 0"/>
    # Line 4:   <rect width="10" height="10"></circle>   <-- mismatched tag on line 4
    raw = (
        "prefix line\n"
        '<svg xmlns="http://www.w3.org/2000/svg">\n'
        '  <path d="M0 0"/>\n'
        '  <rect width="10" height="10"></circle>\n'
        "</svg>"
    )
    res = extract_and_validate_svg(raw)
    assert res.valid_xml is False
    assert res.svg_text is None
    assert res.parse_error is not None
    assert res.parse_error.line == 4
    assert res.parse_error.col >= 30
    assert "mismatched tag" in res.parse_error.message.lower()


def test_extract_truncated_svg_reports_parse_error() -> None:
    raw = '<svg xmlns="http://www.w3.org/2000/svg">\n  <path d="M10 10 L20 20"/>\n  <g><circle cx="5"'
    res = extract_and_validate_svg(raw)
    assert res.valid_xml is False
    assert res.svg_text is None
    assert res.parse_error is not None
    assert res.parse_error.line == 3
    assert res.parse_error.col >= 1
    assert res.parse_error.message


def test_extract_missing_svg_returns_error() -> None:
    res = extract_and_validate_svg("no vector markup here")
    assert res.valid_xml is False
    assert res.parse_error is not None
    assert res.parse_error.line == 1
    assert res.parse_error.col == 1


def test_rejects_xxe_entity_and_doctype_declarations() -> None:
    attack = (
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
        "<text>&lol2;</text></svg>"
    )
    res = extract_and_validate_svg(attack)
    assert res.valid_xml is False
    assert res.svg_text is None
    assert res.parse_error is not None
    assert "forbidden" in res.parse_error.message.lower()


def test_loop_detector_no_false_positive_on_normal_svg() -> None:
    det = LoopDetector()
    chunks = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048">\n',
    ] + [
        f'  <path d="M{i * 10} {i * 7} L{i * 10 + 15} {i * 7 + 9} Z" fill="#{i % 9}a{i % 7}b{(i + 3) % 9}c"/>\n'
        for i in range(40)
    ] + ["</svg>"]
    for c in chunks:
        assert det.feed(c) is False


def test_loop_detector_catches_repeated_path_block() -> None:
    det = LoopDetector()
    det.feed('<svg xmlns="http://www.w3.org/2000/svg">')
    repeated = '<path d="M100 200 L300 400 Z" fill="#123456"/>'
    flagged = False
    for _ in range(6):
        if det.feed(repeated):
            flagged = True
    assert flagged is True


def test_loop_detector_catches_short_coordinate_loop() -> None:
    det = LoopDetector()
    det.feed('<svg><path d="M0 0 ')
    flagged = False
    for _ in range(16):
        if det.feed("L10 10 "):
            flagged = True
    assert flagged is True
