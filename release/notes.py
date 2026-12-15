"""Prints a release's notes: its section of the change log.

usage: python3 release/notes.py <tag> [changelog]

The change log (docs/changelog.md) has a section for each release,
"# v1.0.3 (December 14, 2026)", written before the release is tagged (the
release-notes skill). The release workflow publishes the section as the
release's description, and refuses a release tag without one, so that no
release ships without notes; the app shows the same sections. A preview
(v1.1.0-rc.1) needs no section of its own: it uses one if there is one.
Exits 1, saying why, if a release has no section or an empty one.
"""

import re
import sys


def section(log, tag):
    """The notes under "# <tag>", up to the next "# " heading, or None."""
    lines = log.split("\n")
    head = re.compile(r"^# " + re.escape(tag) + r"(\s|$)")
    for i, line in enumerate(lines):
        if head.match(line):
            body = []
            for rest in lines[i + 1 :]:
                if rest.startswith("# "):
                    break
                body.append(rest)
            return "\n".join(body).strip()
    return None


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    tag = sys.argv[1]
    path = sys.argv[2] if len(sys.argv) > 2 else "docs/changelog.md"
    with open(path, encoding="utf-8") as f:
        notes = section(f.read(), tag)
    preview = "-" in tag
    if not notes:
        if preview:
            return
        why = "is empty" if notes == "" else "is missing"
        sys.exit(
            f"The change log's section for {tag} {why}: write it with the "
            f"release-notes skill, merge it, then tag."
        )
    print(notes)


if __name__ == "__main__":
    main()
