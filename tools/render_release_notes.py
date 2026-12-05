#!/usr/bin/env python3
"""GitHub Release Notes Relative-Link & Image URL Rewriter (`tools/render_release_notes.py`, Issue #515).

Rewrites repository-relative Markdown links and image embeds inside release reports
(e.g. `docs/releases/v2.9.0_report.md`) into immutable tag-pinned GitHub URLs so
GitHub Releases UI never produces broken images or 404 relative links:
  - Image embeds `![alt](../benchmarks/foo.svg)` and image links (`.svg/.png/.jpg/.jpeg/.gif/.webp`)
    -> `https://raw.githubusercontent.com/<repo>/<tag>/<repo_rel_path>`
  - Directory links `[dir](../../kernels/include/qwen4/)`
    -> `https://github.com/<repo>/tree/<tag>/<repo_rel_path>`
  - File/doc links `[doc](../benchmarks/foo.md#sec)`
    -> `https://github.com/<repo>/blob/<tag>/<repo_rel_path>#sec`

Fenced code blocks, inline code spans, anchors (`#...`), and absolute URLs (`https://...`)
are preserved untouched.
"""

from __future__ import annotations

import argparse
import pathlib
import posixpath
import re
import sys

DEFAULT_REPO = "tjm8874/LeanSonic"
IMAGE_EXTENSIONS = {".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp"}

# Matches inline code spans (`` `...` ``) first so links inside backticks are never rewritten,
# or Markdown image/link tokens `![label](target)` / `[label](target)`.
RE_TOKEN = re.compile(
    r"(`+[^`\n]*?`+)"
    r"|(!?\[(?:\\.|[^\[\]\n])*?\])\(([^)\s]+)\)"
)
RE_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def is_external_or_anchor(target: str) -> bool:
    lower = target.lower()
    return (
        target.startswith("#")
        or lower.startswith("http://")
        or lower.startswith("https://")
        or lower.startswith("mailto:")
        or lower.startswith("data:")
    )


def rewrite_target(
    target: str,
    source_rel_dir: str,
    repo: str,
    tag: str,
    is_image_embed: bool,
) -> str:
    if is_external_or_anchor(target):
        return target

    if "#" in target:
        path_part, frag = target.split("#", 1)
        frag_suffix = f"#{frag}"
    else:
        path_part, frag_suffix = target, ""

    if not path_part:
        return target

    is_dir = path_part.endswith("/")
    joined = posixpath.join(source_rel_dir, path_part) if source_rel_dir else path_part
    norm = posixpath.normpath(joined).lstrip("/")
    if norm == "." or norm.startswith("../"):
        raise ValueError(
            f"relative link `{target}` from `{source_rel_dir}` escapes repository root (`{norm}`)"
        )

    ext = posixpath.splitext(norm)[1].lower()
    if is_image_embed or ext in IMAGE_EXTENSIONS:
        return f"https://raw.githubusercontent.com/{repo}/{tag}/{norm}{frag_suffix}"
    if is_dir:
        return f"https://github.com/{repo}/tree/{tag}/{norm}{frag_suffix}"
    return f"https://github.com/{repo}/blob/{tag}/{norm}{frag_suffix}"


def render_markdown(
    markdown_text: str,
    source_rel_path: str,
    repo: str = DEFAULT_REPO,
    tag: str = "main",
) -> str:
    norm_src = source_rel_path.strip().removeprefix("./").replace("\\", "/")
    source_rel_dir = posixpath.dirname(norm_src)

    out_lines: list[str] = []
    fence_marker: str | None = None

    for line in markdown_text.splitlines(keepends=True):
        m_fence = RE_FENCE.match(line)
        if m_fence:
            marker = m_fence.group(1)
            if fence_marker is None:
                fence_marker = marker[0] * len(marker)
            elif line.lstrip().startswith(fence_marker):
                fence_marker = None
            out_lines.append(line)
            continue

        if fence_marker is not None:
            out_lines.append(line)
            continue

        def _replace(m: re.Match[str]) -> str:
            if m.group(1) is not None:
                return m.group(1)
            bracket = m.group(2)
            raw_target = m.group(3)
            is_img = bracket.startswith("!")
            new_target = rewrite_target(
                raw_target,
                source_rel_dir=source_rel_dir,
                repo=repo,
                tag=tag,
                is_image_embed=is_img,
            )
            return f"{bracket}({new_target})"

        out_lines.append(RE_TOKEN.sub(_replace, line))

    return "".join(out_lines)


def run_self_test() -> int:
    sample = (
        "# LeanSonic `v2.8.0` Report\n\n"
        "![Chart](../benchmarks/pro5000_3model_16k_2k_step4.svg)\n"
        "- Doc: [`step4.md`](../benchmarks/pro5000_3model_16k_2k_step4.md#summary)\n"
        "- JA: [日本語](./v2.8.0_report.ja.md)\n"
        "- Dir: [`qwen4_gpu/`](../../crates/leansonic-core/src/qwen4_gpu/)\n"
        "- Code span untouched: `[keep](../local.md)`\n"
        "- External untouched: [GH](https://github.com/tjm8874/LeanSonic/issues/515)\n"
        "```markdown\n"
        "![FenceUntouched](../benchmarks/not_rewritten.svg)\n"
        "```\n"
    )
    rendered = render_markdown(
        sample,
        source_rel_path="docs/releases/v2.8.0_report.md",
        repo="tjm8874/LeanSonic",
        tag="v2.8.0",
    )
    assert (
        "![Chart](https://raw.githubusercontent.com/tjm8874/LeanSonic/v2.8.0/docs/benchmarks/pro5000_3model_16k_2k_step4.svg)"
        in rendered
    ), rendered
    assert (
        "[`step4.md`](https://github.com/tjm8874/LeanSonic/blob/v2.8.0/docs/benchmarks/pro5000_3model_16k_2k_step4.md#summary)"
        in rendered
    ), rendered
    assert (
        "[日本語](https://github.com/tjm8874/LeanSonic/blob/v2.8.0/docs/releases/v2.8.0_report.ja.md)"
        in rendered
    ), rendered
    assert (
        "[`qwen4_gpu/`](https://github.com/tjm8874/LeanSonic/tree/v2.8.0/crates/leansonic-core/src/qwen4_gpu)"
        in rendered
    ), rendered
    assert "`[keep](../local.md)`" in rendered, rendered
    assert "![FenceUntouched](../benchmarks/not_rewritten.svg)" in rendered, rendered

    # Negative check: escaping repo root must raise ValueError.
    escaped = False
    try:
        render_markdown("[bad](../../../outside.md)", "docs/releases/v2.8.0_report.md")
    except ValueError:
        escaped = True
    assert escaped, "expected ValueError on path escaping repository root"

    print("[PASS] render_release_notes.py self-test passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rewrite relative Markdown links/images for GitHub Releases."
    )
    parser.add_argument("--input", help="Input Markdown file path")
    parser.add_argument(
        "--source-rel",
        help="Repo-relative path of --input (auto-inferred from repo root if omitted)",
    )
    parser.add_argument("--tag", help="Git tag (e.g. v2.9.0)")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo")
    parser.add_argument("--output", help="Output file path (stdout if omitted)")
    parser.add_argument("--self-test", action="store_true", help="Run unit self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.input or not args.tag:
        parser.error("--input and --tag are required unless --self-test is passed")

    in_path = pathlib.Path(args.input).resolve()
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    if args.source_rel:
        src_rel = args.source_rel
    else:
        try:
            src_rel = in_path.relative_to(repo_root).as_posix()
        except ValueError:
            src_rel = in_path.name

    raw = in_path.read_text(encoding="utf-8")
    rendered = render_markdown(raw, source_rel_path=src_rel, repo=args.repo, tag=args.tag)
    if args.output:
        pathlib.Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
