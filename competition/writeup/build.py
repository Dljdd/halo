"""Build the static writeup from its single Markdown source."""

import argparse
import hashlib
import html
import os
import re
import sys
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPOSITORY_URL = "https://github.com/Dljdd/halo-private/blob/work"
STYLE = """
:root{color-scheme:light;--ink:#162b36;--muted:#536570;--accent:#08766b;--line:#dce5e7;--paper:#fff;--canvas:#f4f7f7}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:2rem}body{margin:0;background:var(--canvas);color:var(--ink);font:17px/1.75 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
a{color:var(--accent);text-underline-offset:.2em;text-decoration-thickness:1px}a:hover{text-decoration-thickness:2px}a:focus-visible,summary:focus-visible{outline:3px solid #bd7f17;outline-offset:5px;border-radius:3px}
.skip-link{position:absolute;top:1rem;left:1rem;transform:translateY(-200%);z-index:3;background:var(--ink);color:white;padding:.6rem 1rem}.skip-link:focus{transform:none}
.site-header{max-width:1240px;margin:auto;padding:2.4rem 2rem;display:flex;align-items:center;justify-content:space-between;gap:1rem}.brand{font-size:1.45rem;font-weight:760;letter-spacing:-.06em;color:var(--ink);text-decoration:none;display:flex;align-items:center;gap:.7rem}
.brand-mark{display:inline-grid;gap:3px;width:24px;transform:skewY(-10deg)}.brand-mark i{display:block;height:5px;background:var(--accent);border-radius:1px}.brand-mark i:nth-child(2){width:17px}.brand-mark i:nth-child(3){width:21px}
.header-links{display:flex;align-items:center;gap:1.4rem;font-size:.82rem}.source-link{font-weight:650;text-decoration:none}.badge{display:inline-block;background:#fff4d6;border:1px solid #ead59d;color:#735019;font-size:.7rem;font-weight:700;letter-spacing:.06em;padding:.24rem .65rem;border-radius:99px;text-transform:uppercase;white-space:nowrap}
.layout{max-width:1240px;margin:0 auto;display:grid;grid-template-columns:220px minmax(0,1fr);gap:2.8rem;padding:0 2rem 4rem;align-items:start}.sidebar{position:sticky;top:2rem;padding-top:1.3rem}.eyebrow{font-size:.68rem;font-weight:750;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);margin:0 0 1.1rem}
.toc{list-style:none;padding:0;margin:0;counter-reset:sections}.toc li{counter-increment:sections;margin:.5rem 0}.toc a{display:flex;gap:.75rem;font-size:.81rem;line-height:1.5;color:var(--muted);text-decoration:none;padding:.4rem 0}.toc a:before{content:counter(sections,decimal-leading-zero);font-size:.64rem;line-height:1.9;color:var(--accent);font-variant-numeric:tabular-nums}.toc a:hover{color:var(--accent)}
.sidebar-note{border-top:1px solid var(--line);margin-top:1.6rem;padding-top:1.1rem;font-size:.74rem;line-height:1.65;color:var(--muted)}.sidebar-note a{display:inline-block;margin-top:.35rem}.mobile-toc{display:none}
article{min-width:0;background:var(--paper);border:1px solid var(--line);border-radius:20px;padding:clamp(1.4rem,4vw,3.7rem);box-shadow:0 16px 45px #183b4410}article h1{font-size:clamp(2.3rem,4.3vw,3.55rem);line-height:1.08;letter-spacing:-.055em;font-weight:750;margin:0 0 1.6rem;max-width:15ch}article h1+p{font-size:1.08rem;line-height:1.7;color:var(--muted);padding-bottom:1.3rem;border-bottom:1px solid var(--line)}
article h2{font-size:1.5rem;letter-spacing:-.025em;line-height:1.3;margin:3rem 0 1rem;padding-top:1rem;border-top:1px solid var(--line)}article h3{font-size:1.12rem;line-height:1.4;margin:2rem 0 .6rem}article p{margin:0 0 1.2rem}article ul,article ol{padding-left:1.4rem}article li{margin:.4rem 0}article strong{font-weight:700}
code{font-family:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace;font-size:.82em;background:#edf3f3;border-radius:4px;padding:.12em .3em;overflow-wrap:anywhere}pre{background:#142d38;color:#edf6f6;border:1px solid #29444e;border-radius:10px;padding:1.25rem;line-height:1.7;font-size:.85rem;overflow:auto;margin:1.5rem 0}pre code{font-size:inherit;background:none;border-radius:0;padding:0;overflow-wrap:normal}
blockquote{margin:1.5rem 0;padding:.3rem 1.3rem;border-left:3px solid var(--accent);color:var(--muted)}.table-scroll{overflow:auto;margin:1.5rem 0}table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{padding:.7rem .8rem;text-align:left;border-bottom:1px solid var(--line)}th{font-weight:700;background:#f1f6f5}
.site-footer{max-width:1240px;margin:0 auto;padding:0 2rem 2.5rem;display:flex;justify-content:space-between;gap:1rem;font-size:.72rem;color:var(--muted)}.site-footer a{color:inherit}main:focus{outline:none}
@media(max-width:800px){.site-header{padding:1.4rem 1.2rem}.header-links{gap:.7rem}.source-link{display:none}.layout{display:block;padding:0 1rem 2.5rem}.sidebar{display:none}.mobile-toc{display:block;background:#eaf1f0;border:1px solid var(--line);border-radius:10px;margin-bottom:1rem;padding:.7rem 1rem;font-size:.85rem}.mobile-toc summary{cursor:pointer;font-weight:650}.mobile-toc .toc{display:grid;grid-template-columns:1fr 1fr;column-gap:1rem;margin-top:.6rem}.mobile-toc .toc li{margin:.1rem 0}article{border-radius:14px;padding:1.6rem 1.25rem;font-size:1rem}article h1{font-size:2.35rem}article h2{font-size:1.35rem;margin-top:2.3rem}pre{font-size:.75rem;padding:1rem}.site-footer{padding:0 1.2rem 2rem;flex-direction:column;gap:.25rem}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
@media print{body{background:white;font-size:11pt}.site-header,.sidebar,.mobile-toc,.site-footer{display:none}.layout{display:block;padding:0}article{border:0;box-shadow:none;padding:0}article h1{max-width:none}h2,h3{break-after:avoid}pre{white-space:pre-wrap;background:#f1f5f5;color:#132c36;break-inside:avoid}a{color:inherit}}
"""


def _plain_text(token) -> str:
    return "".join(child.content for child in token.children or [] if child.type in ("text", "code_inline"))


def _link_target(href: str, source: Path, root: Path, repository_url: str) -> str:
    parsed = urlsplit(href)
    if not parsed.path and parsed.fragment:
        return href
    if parsed.scheme or parsed.netloc:
        if parsed.scheme not in ("https", "http", "mailto") or parsed.username or parsed.password:
            raise ValueError("Writeup links must use ordinary web or email addresses")
        return href
    target = (
        root / unquote(parsed.path).lstrip("/")
        if parsed.path.startswith("/")
        else source.parent / unquote(parsed.path)
    ).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError("Writeup contains a missing or outside-repository file link")
    result = repository_url + "/" + quote(target.relative_to(root).as_posix(), safe="/")
    return result + ("?" + parsed.query if parsed.query else "") + ("#" + parsed.fragment if parsed.fragment else "")


def build_page(
    source: Path, repository_url: str = DEFAULT_REPOSITORY_URL, root: Path = ROOT, *, release: bool = False
) -> str:
    """Render safe Markdown and resolve repository links; raise for invalid sources or link bases."""
    root, source = root.resolve(), source.resolve()
    parsed = urlsplit(repository_url)
    if (
        parsed.scheme != "https"
        or parsed.netloc != "github.com"
        or parsed.query
        or parsed.fragment
        or not re.fullmatch(r"/[^/]+/[^/]+/blob/.+", parsed.path.rstrip("/"))
    ):
        raise ValueError(
            "CODE_REPOSITORY_URL must be an HTTPS GitHub blob URL without credentials or query parameters"
        )
    repository_url = repository_url.rstrip("/")
    if release and repository_url != "https://github.com/Dljdd/halo/blob/work":
        raise ValueError("Release rendering requires the reviewed public work-branch URL")
    if not source.is_relative_to(root):
        raise ValueError("The writeup source must be inside the repository")
    raw = source.read_bytes()
    markdown = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = markdown.parse(raw.decode())
    sections, seen, title = [], set(), "LedgerPe writeup"
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            label = _plain_text(tokens[index + 1])
            slug = re.sub(r"\s+", "-", re.sub(r"[^\w\s-]", "", label.lower())).strip("-") or "section"
            anchor, suffix = slug, 2
            while anchor in seen:
                anchor, suffix = f"{slug}-{suffix}", suffix + 1
            seen.add(anchor)
            token.attrSet("id", anchor)
            if token.tag == "h1":
                title = label
            if token.tag == "h2":
                sections.append((anchor, label))
        for child in token.children or []:
            for attribute in ("href", "src"):
                if child.attrGet(attribute):
                    child.attrSet(attribute, _link_target(child.attrGet(attribute), source, root, repository_url))
    for token in tokens:
        for child in token.children or []:
            href = child.attrGet("href") or ""
            if href.startswith("#") and unquote(href[1:]) not in seen:
                raise ValueError("Writeup contains an unresolved local heading link")
    markdown.add_render_rule(
        "image",
        lambda self,
        items,
        index,
        options,
        env: f'<a href="{html.escape(items[index].attrGet("src") or "", quote=True)}">{html.escape(items[index].content or "View figure")}</a>',
    )
    markdown.add_render_rule(
        "table_open", lambda self, items, index, options, env: '<div class="table-scroll"><table>\n'
    )
    markdown.add_render_rule("table_close", lambda self, items, index, options, env: "</table></div>\n")
    body = markdown.renderer.render(tokens, markdown.options, {})
    toc = (
        '<ol class="toc">'
        + "".join(f'<li><a href="#{anchor}">{html.escape(label)}</a></li>' for anchor, label in sections)
        + "</ol>"
    )
    source_url = repository_url + "/" + quote(source.relative_to(root).as_posix(), safe="/")
    robots = "" if release else '<meta name="robots" content="noindex, nofollow">'
    description = (
        "LedgerPe competition research prototype."
        if release
        else "LedgerPe competition writeup. Draft for participant review."
    )
    badge = "Research prototype" if release else "Draft preview"
    sidebar_note = "Competition writeup" if release else "Participant review"
    return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{robots}
<meta name="referrer" content="no-referrer">
<meta name="source-sha256" content="{hashlib.sha256(raw).hexdigest()}">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="description" content="{description}">
<title>{html.escape(title)} | Halo Competition</title>
<style>{STYLE}</style>
</head>
<body>
<a class="skip-link" href="#writeup">Skip to writeup</a>
<header class="site-header">
<a class="brand" href="#writeup" aria-label="LedgerPe writeup"><span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span>LedgerPe</a>
<div class="header-links"><a class="source-link" href="{html.escape(source_url, quote=True)}">View source</a><span class="badge">{badge}</span></div>
</header>
<main id="writeup" class="layout" tabindex="-1">
<aside class="sidebar"><p class="eyebrow">Halo Competition</p><nav aria-label="Writeup sections">{toc}</nav><p class="sidebar-note">{sidebar_note}<br><a href="{html.escape(source_url, quote=True)}">Markdown source</a></p></aside>
<details class="mobile-toc"><summary>On this page</summary><nav aria-label="Writeup sections on mobile">{toc}</nav></details>
<article>{body}</article>
</main>
<footer class="site-footer"><span>LedgerPe · Halo Competition</span><a href="{html.escape(source_url, quote=True)}">Source writeup</a></footer>
</body>
</html>
'''


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "competition/WRITEUP.md")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("index.html"))
    parser.add_argument("--code-repository-url", default=os.environ.get("CODE_REPOSITORY_URL", DEFAULT_REPOSITORY_URL))
    parser.add_argument("--check", action="store_true", help="Fail when the generated page is missing or stale")
    parser.add_argument("--release", action="store_true", help="Render the approved public research writeup")
    args = parser.parse_args(argv)
    try:
        page = build_page(args.source, args.code_repository_url, release=args.release)
        if args.check:
            return 0 if args.output.is_file() and args.output.read_text() == page else 1
        args.output.write_text(page)
        return 0
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"Writeup build failed: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
