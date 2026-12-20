from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Tracked Markdown files rendered directly on GitHub.
MARKDOWN_FILES = [
    ROOT / "README.md",
    *sorted((ROOT / "docs").glob("*.md")),
    *sorted((ROOT / "results").glob("*.md")),
]

# Prose docs checked for vertical layout, compact tables, and diagram line width.
LAYOUT_DOCS = [
    ROOT / "README.md",
    *sorted((ROOT / "docs").glob("*.md")),
]

# Maximum readable paragraph width before content should use shorter blocks or bullet lists.
MAX_PARAGRAPH_CHARS = 440

# Maximum width for a single Markdown table cell so tables remain scannable without column crush.
MAX_TABLE_CELL_CHARS = 180

# Maximum line width for unlabeled or plain-text fenced blocks (such as repository trees).
MAX_TEXT_FENCE_LINE_CHARS = 96

# GitHub Markdown inline math pattern for plain $...$ (excluding $$...$$ and $`...`$ forms).
PLAIN_INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)(?!`)([^\n$]+?)(?<!`)\$(?!\$)")

# GitHub Markdown backtick-fenced inline math pattern: $`...`$.
BACKTICK_INLINE_MATH_RE = re.compile(r"\$`([^`\n]+?)`\$")

# Markdown relative link pattern: [label](target) excluding http/https/mailto/anchor links.
REL_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)#\s]+)\)")

# Bare Markdown image syntax ![alt](src), disallowed for non-badge figures on GitHub.
BARE_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")

# Centered HTML figure block with <img ...> and an italicized or figcaption label below.
CENTERED_BLOCK_RE = re.compile(r"<(?:p|div)\s+align=\"center\"[^>]*>(.*?)</(?:p|div)>", re.DOTALL | re.IGNORECASE)
HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
IMG_SRC_RE = re.compile(r'\bsrc="([^"]+)"')
IMG_ALT_RE = re.compile(r'\balt="([^"]+)"')
IMG_WIDTH_RE = re.compile(r'\bwidth="([^"]+)"')
CAPTION_RE = re.compile(r"<(?:em|figcaption)\b[^>]*>.+?</(?:em|figcaption)>", re.DOTALL | re.IGNORECASE)

# Badge URLs (CI/coverage/license shields) stay inline without figure captions.
BADGE_URL_MARKERS = ("img.shields.io", "/actions/workflows/", "codecov.io")

# Raw ASCII math expressions that should be rendered with LaTeX math notation instead.
RAW_ASCII_MATH_PATTERNS = (
    re.compile(r"\b100\s*\*\s*softmax\("),
)


def iter_non_code_lines(text: str) -> list[tuple[int, str]]:
    """Return 1-indexed (line_no, line) pairs outside fenced code blocks."""
    lines: list[tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(text.splitlines(), start=1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            lines.append((idx, line))
    return lines


def strip_inline_code_outside_math(line: str) -> str:
    """Remove standard inline code spans (`...`) while keeping GitHub $`...`$ math spans intact."""
    result: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if line[i] == "$" and i + 1 < n and line[i + 1] == "`":
            end = line.find("`$", i + 2)
            if end != -1:
                result.append(line[i : end + 2])
                i = end + 2
                continue
        if line[i] == "`":
            end = line.find("`", i + 1)
            if end != -1:
                i = end + 1
                continue
        result.append(line[i])
        i += 1
    return "".join(result)


def has_balanced_braces(expr: str) -> bool:
    depth = 0
    escaped = False
    for ch in expr:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def test_github_safe_math_delimiters_and_syntax() -> None:
    """Ensure every LaTeX formula renders cleanly under GitHub Flavored Markdown + MathJax.

    GitHub parses Markdown emphasis and escapes inside plain single-dollar $...$ spans before
    MathJax runs, which strips underscores (e.g. \\theta_{\\text{fresh}} -> \\theta{\\text{fresh}})
    and turns \\| into |. Formulas containing _, *, or \\| must use GitHub's $`...`$ inline
    syntax or $$...$$ display blocks, and norms must use \\lVert ... \\rVert instead of \\|.
    """
    violations: list[str] = []

    for path in MARKDOWN_FILES:
        rel = path.relative_to(ROOT)
        text = path.read_text(encoding="utf-8")

        in_display_math = False
        display_buf: list[str] = []
        display_start_line = 0

        for line_no, raw_line in iter_non_code_lines(text):
            stripped = raw_line.strip()
            if stripped == "$$":
                if not in_display_math:
                    in_display_math = True
                    display_buf = []
                    display_start_line = line_no
                else:
                    in_display_math = False
                    block = "\n".join(display_buf)
                    if r"\|" in block:
                        violations.append(
                            f"{rel}:{display_start_line}: display math uses \\| instead of \\lVert/\\rVert"
                        )
                    if not has_balanced_braces(block):
                        violations.append(f"{rel}:{display_start_line}: display math has unbalanced braces")
                continue

            if in_display_math:
                display_buf.append(raw_line)
                continue

            for pattern in RAW_ASCII_MATH_PATTERNS:
                if pattern.search(raw_line):
                    violations.append(f"{rel}:{line_no}: raw ASCII math should use LaTeX math formatting: {stripped}")

            cleaned = strip_inline_code_outside_math(raw_line)

            for match in PLAIN_INLINE_MATH_RE.finditer(cleaned):
                expr = match.group(1)
                if any(token in expr for token in ("_", r"\|", "*")):
                    violations.append(
                        f"{rel}:{line_no}: plain $...$ contains Markdown-unsafe syntax ({expr!r}); use $`...`$ or $$ block"
                    )
                if not has_balanced_braces(expr):
                    violations.append(f"{rel}:{line_no}: inline math has unbalanced braces ({expr!r})")

            for match in BACKTICK_INLINE_MATH_RE.finditer(cleaned):
                expr = match.group(1)
                if r"\|" in expr:
                    violations.append(
                        f"{rel}:{line_no}: inline math uses \\| instead of \\lVert/\\rVert ({expr!r})"
                    )
                if not has_balanced_braces(expr):
                    violations.append(f"{rel}:{line_no}: inline math has unbalanced braces ({expr!r})")

    assert not violations, "GitHub Markdown math rendering violations:\n" + "\n".join(violations)


def check_layout_violations(path: Path) -> list[str]:
    rel = path.relative_to(ROOT)
    text = path.read_text(encoding="utf-8")
    violations: list[str] = []

    in_fence = False
    fence_lang = ""
    in_display_math = False
    para_lines: list[str] = []
    para_start = 0

    def flush_paragraph() -> None:
        if not para_lines:
            return
        joined = " ".join(part.strip() for part in para_lines)
        if len(joined) > MAX_PARAGRAPH_CHARS:
            violations.append(
                f"{rel}:{para_start}: paragraph is {len(joined)} chars (> {MAX_PARAGRAPH_CHARS}); split or use bullets"
            )
        para_lines.clear()

    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_paragraph()
            if not in_fence:
                in_fence = True
                fence_lang = stripped[3:].strip().lower()
            else:
                in_fence = False
                fence_lang = ""
            continue

        if in_fence:
            if fence_lang in ("", "text", "txt") and len(line) > MAX_TEXT_FENCE_LINE_CHARS:
                violations.append(
                    f"{rel}:{line_no}: text/ASCII fence line is {len(line)} chars (> {MAX_TEXT_FENCE_LINE_CHARS})"
                )
            continue

        if stripped == "$$":
            flush_paragraph()
            in_display_math = not in_display_math
            continue
        if in_display_math:
            continue

        if not stripped:
            flush_paragraph()
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            for cell in cells:
                if len(cell) > MAX_TABLE_CELL_CHARS:
                    violations.append(
                        f"{rel}:{line_no}: table cell is {len(cell)} chars (> {MAX_TABLE_CELL_CHARS}); use a vertical list"
                    )
            continue

        if (
            stripped.startswith("#")
            or stripped.startswith("- ")
            or stripped.startswith("* ")
            or stripped.startswith("> ")
            or stripped.startswith("![")
            or re.match(r"^\d+\.\s+", stripped)
        ):
            flush_paragraph()
            continue

        if not para_lines:
            para_start = line_no
        para_lines.append(stripped)

    flush_paragraph()
    return violations


def test_markdown_vertical_scannability_and_compact_tables() -> None:
    """Keep README and docs vertically scannable with concise paragraphs and compact table cells."""
    violations: list[str] = []
    for path in LAYOUT_DOCS:
        violations.extend(check_layout_violations(path))

    assert not violations, "Markdown vertical layout violations:\n" + "\n".join(violations)


def test_markdown_relative_links_exist() -> None:
    """Ensure every local file linked from README.md or docs/*.md exists in the repository."""
    missing: list[str] = []
    for path in LAYOUT_DOCS:
        text = path.read_text(encoding="utf-8")
        for line_no, line in iter_non_code_lines(text):
            for match in REL_LINK_RE.finditer(line):
                target = match.group(1)
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                resolved = (path.parent / target).resolve()
                if not resolved.exists():
                    missing.append(f"{path.relative_to(ROOT)}:{line_no}: broken link target {target!r}")
        for match in HTML_IMG_RE.finditer(text):
            src_match = IMG_SRC_RE.search(match.group(0))
            if not src_match:
                continue
            src = src_match.group(1)
            if src.startswith(("http://", "https://")):
                continue
            resolved = (path.parent / src).resolve()
            if not resolved.exists():
                missing.append(f"{path.relative_to(ROOT)}: broken img src {src!r}")
    assert not missing, "Broken relative Markdown links:\n" + "\n".join(missing)


# Glued hyphen modifiers before nouns that should be unpacked into plain spoken English.
GLUED_HYPHEN_MODIFIER_RE = re.compile(
    r"\b(?:"
    r"Zod-validated|content-hashed|restart-safe|demand-sized|drift-aware|"
    r"shelf-filling|capacity-filling|cold-start|built-output|pixel-art|"
    r"cross-discipline|domain-specific|once-used|"
    r"\d+-(?:seed|worker|scenario|season|SKU|tab|tick|line|row|step|head|point|anchor|channel|bottle|week)"
    r")\b",
    re.IGNORECASE,
)

# Specialist acronyms that cause cognitive overload when 3+ are stacked in a single sentence.
SPECIALIST_ACRONYM_RE = re.compile(
    r"\b(?:MWAC|TWAI|DIO|CCC|GMROI|MNL|BOM|MRP|COGS|PSI|ECE|TTD|GP/V|EWMA)\b"
)

# Parenthetical wall-clock duration estimates on setup/CLI docs like "(~20s)" or "(takes ~2 min)".
DOC_DURATION_ETA_RE = re.compile(
    r"\(\s*(?:(?:takes?|about|approx\.?|under|around)\s+)?(?:~\s*)?"
    r"\d{1,3}(?:\.\d+)?(?:\s*(?:-|\u2013|to)\s*\d{1,3}(?:\.\d+)?)?\s*"
    r"(?:s|sec|secs|second|seconds|min|mins|minute|minutes|hr|hrs|hour|hours)\s*\)"
)


def test_markdown_avoids_glued_hyphens_and_stacked_acronyms() -> None:
    """Keep docs in plain spoken engineering English without glued hyphen modifiers or alphabet soup."""
    violations: list[str] = []
    for path in LAYOUT_DOCS:
        rel = path.relative_to(ROOT)
        text = path.read_text(encoding="utf-8")
        for line_no, raw_line in iter_non_code_lines(text):
            stripped = raw_line.strip()
            if not stripped or (stripped.startswith("|") and stripped.endswith("|")):
                continue
            cleaned = strip_inline_code_outside_math(raw_line)
            for match in GLUED_HYPHEN_MODIFIER_RE.finditer(cleaned):
                violations.append(f"{rel}:{line_no}: unpack glued hyphen modifier {match.group(0)!r}")
            for match in DOC_DURATION_ETA_RE.finditer(cleaned):
                violations.append(
                    f"{rel}:{line_no}: remove wall-clock duration ETA {match.group(0)!r} from instructions"
                )
            for sentence in re.split(r"(?<=[.!?])\s+", raw_line):
                acronyms = set(SPECIALIST_ACRONYM_RE.findall(sentence))
                if len(acronyms) >= 3:
                    violations.append(
                        f"{rel}:{line_no}: stacked specialist acronyms ({', '.join(sorted(acronyms))}) in one sentence"
                    )
    assert not violations, "Prose readability violations:\n" + "\n".join(violations)


def test_markdown_figures_are_centered_with_captions() -> None:
    """Require non-badge figures in README and docs to be centered with alt, width, and caption."""
    violations: list[str] = []
    for path in LAYOUT_DOCS:
        rel = path.relative_to(ROOT)
        text = path.read_text(encoding="utf-8")

        for line_no, line in iter_non_code_lines(text):
            for match in BARE_MD_IMAGE_RE.finditer(line):
                src = match.group(2)
                if any(marker in src for marker in BADGE_URL_MARKERS):
                    continue
                violations.append(
                    f"{rel}:{line_no}: bare Markdown figure ({src}) must use <p align=\"center\"> with caption"
                )

        centered_spans = [m.span() for m in CENTERED_BLOCK_RE.finditer(text)]
        for img_match in HTML_IMG_RE.finditer(text):
            tag = img_match.group(0)
            if any(marker in tag for marker in BADGE_URL_MARKERS):
                continue
            pos = img_match.start()
            if not any(start <= pos <= end for start, end in centered_spans):
                violations.append(f"{rel}: uncentered <img> tag must be wrapped in <p align=\"center\"> with caption")

        for block_match in CENTERED_BLOCK_RE.finditer(text):
            inner = block_match.group(1)
            img_tags = HTML_IMG_RE.findall(inner)
            if not img_tags:
                continue
            non_badge_imgs = [
                tag
                for tag in img_tags
                if not any(marker in tag for marker in BADGE_URL_MARKERS)
            ]
            if not non_badge_imgs:
                continue
            for tag in non_badge_imgs:
                if not IMG_ALT_RE.search(tag):
                    violations.append(f"{rel}: centered figure <img> missing alt attribute")
                if not IMG_WIDTH_RE.search(tag):
                    violations.append(f"{rel}: centered figure <img> missing explicit width attribute")
            if not CAPTION_RE.search(inner):
                violations.append(f"{rel}: centered figure missing <em> or <figcaption> caption below image")

    assert not violations, "Markdown figure layout violations:\n" + "\n".join(violations)

