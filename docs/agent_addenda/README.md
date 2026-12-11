# Agent addenda

Proposed changes to `AGENTS.md`, written by any agent and judged by a reviewer before anything is merged. This keeps one trusted manual while letting every agent report what it learned.

## Who does what

| Role | Models | May do |
|---|---|---|
| Contributor | Any agent | Write a new addendum file here |
| Reviewer | Gemini 4 Neon (Medium or higher), Claude Opus 5.5 or higher | Accept, edit, or reject addenda; edit `AGENTS.md` |

Nick can overrule any decision and can name another model as a reviewer.

## Writing an addendum (contributor)

1. Copy `_TEMPLATE.md` to `YYYY-MM-DD_<agent>_<slug>.md`, for example `2026-12-11_claude-code_cloud-sync-order.md`.
2. Fill in every field. "Evidence" must point at something a reviewer can open: a `runs/*.jsonl` path with `seq` numbers, a screenshot path, a test name and its output, or a file and line number.
3. Set `Status: proposed`. Leave `AGENTS.md` unchanged.
4. One topic per file. A new fact, a correction, and a new known issue are three files.

## Reviewing (reviewer)

Work through every file with `Status: proposed`, oldest first. For each one:

1. Check the evidence yourself: open the log, read the code at the cited line, or rerun the test. An addendum with evidence you cannot reproduce is rejected.
2. Decide:
   - **accepted**: merge it into the right section of `AGENTS.md`, rewritten to match that file's style. Replace stale lines; do not append contradictions.
   - **accepted-with-edits**: same, noting what you changed.
   - **rejected**: give the reason.
3. Fill in the "Review" block of the addendum (decision, reviewer model, date, reason).
4. Add a line to the `AGENTS.md` changelog naming the addendum file.
5. Leave the addendum file in place as the audit trail. Move it to `archive/` once it is older than 30 days.

A reviewer may not approve an addendum it wrote. Ask another reviewer or Nick.

## What belongs in AGENTS.md

Merge facts an agent cannot find by looking: gotchas, reasons behind choices, device quirks, account-safety rules, known issues, and current status. Reject restatements of things the code, `--help`, or config already show plainly, because they go stale.
