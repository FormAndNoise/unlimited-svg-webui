from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional
from xml.etree import ElementTree

from .schemas import ParseErrorInfo

SVG_COMPLETE_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL | re.IGNORECASE)
SVG_OPEN_RE = re.compile(r"<svg\b", re.IGNORECASE)
FORBIDDEN_XML_DECL_RE = re.compile(r"<!\s*(ENTITY|DOCTYPE)\b", re.IGNORECASE)


@dataclass(frozen=True)
class SvgValidationResult:
    valid_xml: bool
    svg_text: Optional[str]
    parse_error: Optional[ParseErrorInfo]


def _offset_to_line_col(text: str, char_offset: int) -> tuple[int, int]:
    """Return 1-based (line, col) for a 0-based character offset in text."""
    prefix = text[:char_offset]
    line = prefix.count("\n") + 1
    last_nl = prefix.rfind("\n")
    col = (len(prefix) - last_nl) if last_nl != -1 else (len(prefix) + 1)
    return line, col


def _map_parse_error_position(
    raw_text: str,
    svg_start_offset: int,
    err_line: int,
    err_col_zero_based: int,
) -> tuple[int, int]:
    """Map ElementTree.ParseError (1-based line, 0-based col) inside slice back to raw_text 1-based (line, col)."""
    prefix = raw_text[:svg_start_offset]
    prefix_newlines = prefix.count("\n")
    mapped_line = prefix_newlines + err_line
    if err_line == 1:
        last_nl = prefix.rfind("\n")
        prefix_col_offset = len(prefix) - (last_nl + 1) if last_nl != -1 else len(prefix)
        mapped_col = prefix_col_offset + err_col_zero_based + 1
    else:
        mapped_col = err_col_zero_based + 1
    return max(1, mapped_line), max(1, mapped_col)


def extract_and_validate_svg(raw_text: str) -> SvgValidationResult:
    """
    Extract <svg>...</svg> from model output and validate with ElementTree without trusting or executing XML.
    Returns exact 1-based (line, col) and message on ParseError.
    """
    if not raw_text:
        return SvgValidationResult(
            valid_xml=False,
            svg_text=None,
            parse_error=ParseErrorInfo(line=1, col=1, message="Model output is empty; no <svg> element found."),
        )

    complete_match = SVG_COMPLETE_RE.search(raw_text)
    if complete_match is not None:
        candidate = complete_match.group(0)
        start_offset = complete_match.start()
    else:
        open_match = SVG_OPEN_RE.search(raw_text)
        if open_match is None:
            return SvgValidationResult(
                valid_xml=False,
                svg_text=None,
                parse_error=ParseErrorInfo(line=1, col=1, message="No <svg> root element found in output."),
            )
        start_offset = open_match.start()
        candidate = raw_text[start_offset:]

    # Defense-in-depth: never allow DTD / ENTITY declarations in untrusted model XML
    forbidden = FORBIDDEN_XML_DECL_RE.search(candidate)
    if forbidden is not None:
        line, col = _offset_to_line_col(raw_text, start_offset + forbidden.start())
        return SvgValidationResult(
            valid_xml=False,
            svg_text=None,
            parse_error=ParseErrorInfo(
                line=line,
                col=col,
                message=f"Forbidden XML declaration '<!{forbidden.group(1).upper()}' rejected for security.",
            ),
        )

    try:
        root = ElementTree.fromstring(candidate)
    except ElementTree.ParseError as exc:
        err_line, err_col0 = exc.position
        mapped_line, mapped_col = _map_parse_error_position(raw_text, start_offset, err_line, err_col0)
        return SvgValidationResult(
            valid_xml=False,
            svg_text=None,
            parse_error=ParseErrorInfo(
                line=mapped_line,
                col=mapped_col,
                message=str(exc),
            ),
        )

    # Ensure root local tag name is 'svg' (handles optional XML namespace like {http://www.w3.org/2000/svg}svg)
    tag_local = root.tag.rsplit("}", 1)[-1].lower() if isinstance(root.tag, str) else ""
    if tag_local != "svg":
        line, col = _offset_to_line_col(raw_text, start_offset)
        return SvgValidationResult(
            valid_xml=False,
            svg_text=None,
            parse_error=ParseErrorInfo(
                line=line,
                col=col,
                message=f"Expected <svg> root element, got <{tag_local or 'unknown'}>.",
            ),
        )

    # Only accept complete <svg>...</svg> as valid_xml=True
    if complete_match is None:
        line, col = _offset_to_line_col(raw_text, len(raw_text))
        return SvgValidationResult(
            valid_xml=False,
            svg_text=None,
            parse_error=ParseErrorInfo(
                line=line,
                col=col,
                message="Incomplete <svg> element: missing closing </svg> tag.",
            ),
        )

    return SvgValidationResult(valid_xml=True, svg_text=candidate, parse_error=None)
