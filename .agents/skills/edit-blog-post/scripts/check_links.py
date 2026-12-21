"""Audit local links in a built Bounded Rationality post without modifying it."""

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

from lxml import html


def audit(path):
    page = html.fromstring(path.read_bytes(), parser=html.HTMLParser(encoding="utf-8"))
    bodies = page.find_class("entry-content")
    if len(bodies) != 1:
        raise SystemExit(f"Expected one post body in {path}, found {len(bodies)}")
    body = bodies[0]
    ids = Counter(page.xpath("//*[@id]/@id"))
    targets = set(ids).union(page.xpath("//a[@name]/@name"))
    errors = []
    for target, count in ids.items():
        if count > 1:
            errors.append(f"Duplicate HTML id #{target} ({count} occurrences)")

    # MathJax builds its links after page load, so also inspect the TeX source.
    links = [
        (a.sourceline, a.get("href"))
        for a in body.xpath('.//a[starts-with(@href, "#") and @href != "#"]')
    ]
    tags = defaultdict(list)
    for node in body.find_class("math"):
        tex = node.text_content()
        for tag in re.findall(r"\\tag\*?\{([^}]+)\}", tex):
            tags[tag].append(node.sourceline)
        for href in re.findall(r"\\href\{(#[^}]+)\}", tex):
            links.append((node.sourceline, href))

    for line, href in sorted(links):
        fragment = href[1:]
        if fragment not in targets and unquote(fragment) not in targets:
            errors.append(f"HTML line {line} links to missing {href}")
    for node in body.find_class("problematic"):
        errors.append(f"HTML line {node.sourceline} has unresolved markup {node.text_content()!r}")

    print(f"Checked {len(links)} local links and {len(tags)} distinct equation tags.")
    for tag, lines in tags.items():
        if len(lines) > 1:
            print(f"Review repeated equation tag {tag} on HTML lines {', '.join(map(str, lines))}")
    for error in errors:
        print(error)
    return int(bool(errors))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: check_links.py output/posts/<slug>/index.html")
    sys.exit(audit(Path(sys.argv[1])))
