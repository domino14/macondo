---
name: release-notes
description: Write a Macondo release's notes before it is tagged. Gathers the pull requests merged since the last release, writes the version's section of docs/changelog.md (what users see, grouped by area), and opens a pull request with it. Use when asked to write release notes or a changelog for a version, or to prepare a release. Never tags.
---

# Release notes

A release's notes are its section of `docs/changelog.md`: the website's
change log, which the app also shows ("See what changed in v1.0.3", and
About → Release notes). The release workflow refuses to publish a release
tag whose section is missing (`release/notes.py`), and uses the section as
the GitHub release's description. So the notes are written, reviewed and
merged **before** the tag:

1. this skill writes the section and opens a pull request with it;
2. the maintainer reads it, edits it if they like, and merges it;
3. the maintainer tags master (`git tag v1.0.3 origin/master && git push
   origin v1.0.3`), which builds and publishes the release.

You do steps 1 only. Never create or push a tag, and never merge the pull
request: pushing a tag publishes a release to everyone.

## Arguments

The version to write, `v1.0.3` (a preview, `v1.1.0-rc.1`, needs no section
of its own; write one only if asked). If none is given, suggest the next
patch version after the last release and ask.

## 1. The changes since the last release

```bash
git fetch origin --tags
# The last release (previews skipped):
last=$(git tag --list 'v*' --sort=-v:refname | sed '/-/d' | head -1)
# The pull requests merged into master since then:
git log --first-parent --merges --format='%s' "$last"..origin/master \
  | sed -n 's/^Merge pull request #\([0-9]*\).*/\1/p'
```

Read each one: its title and description, and every commit message in it.

```bash
gh pr view <n> --json title,body,files
gh pr view <n> --json commits --jq '.commits[] | .messageHeadline + "\n" + .messageBody + "\n"'
```

A pull request often carries several separate fixes, one commit each
(each commit's headline says what it changed), while its title names only
one or none: treat every commit as a possible entry of its own, not the
pull request as one. Where the messages and the description don't say what
a user would notice, read that commit's diff (`git show <sha>`) or the
pull request's (`gh pr diff <n>`). Also read `git log --first-parent
--no-merges "$last"..origin/master` for changes pushed to master directly.

## 2. What goes in

Only what a user of the app or the shell would notice: new features,
changed behavior, fixes of things they could hit, speed they would feel,
platforms or installs that now work. Leave out tests, CI, refactors,
internal tooling, and docs-only changes (but a new or much changed page
of the manual or website can be one line).

One pull request can give several entries, in different groups (a
volunteering fix and a Windows fix merged together are two entries), and
several commits can make one entry (a feature, then its follow-up fix).
A commit that only fixes something earlier in the same release is no
entry of its own: users never saw what it fixed.

`docs/changelog.md` may already have a `# Unreleased` section that pull
requests wrote as they went. Keep its entries (tighten them if they're
long), and add an entry for each user-visible change that has none.

## 3. How it reads

Follow the change log's own style (read its last few releases first):

- Each entry is a bullet that starts with a **bold sentence saying what
  is better now**, then a sentence or two: what was wrong or missing, and
  what happens now. Plain words, the user's view: name buttons and panels
  as the app shows them, and shell commands as typed.
- No pull request numbers, commit hashes, file names or internal names
  (packages, functions, options the user never sees).
- Say what was measured as measured ("up to three times faster"); don't
  round up.
- Don't assume pronouns for people named in a change.

Group the entries by area once there are more than about five, each group
a `## ` heading, the groups in this order, skipping empty ones:

- `## Analysis` (game analysis, the library, the explainer)
- `## Sims, reads, endgames and pre-endgames`
- `## The board and the app` (the board, editing games, settings, the guide)
- `## Volunteering`
- `## The shell`
- `## Installing and updating` (installs, updates, platforms)

## 4. The section

Replace `# Unreleased` (or add the section at the top, above the last
release's) with:

```markdown
# v1.0.3 (December 2026)

## Analysis

- **…**
```

The heading is `# <version> (<Month> <Year>)`, the month of the release.
Then check it:

```bash
python3 release/notes.py v1.0.3
```

It must print the section and exit 0.

## 5. The pull request

```bash
git checkout -b release-notes-v1.0.3 origin/master
git add docs/changelog.md
git commit -m "Release notes for v1.0.3"
git push -u origin release-notes-v1.0.3
gh pr create --base master --title "Release notes for v1.0.3" --body "…"
```

The description lists the pull requests read (the ones left out too,
in a line, so the maintainer can check nothing user-visible was missed),
then the notes as written. End with the next steps: merge, then tag master
with `git tag v1.0.3 origin/master && git push origin v1.0.3`.

Then tell the user the pull request's link, what you left out and why, and
that tagging is theirs to do after it's merged.
