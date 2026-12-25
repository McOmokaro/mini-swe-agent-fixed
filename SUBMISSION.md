# Submission context (this fork is part of a challenge entry)

This repository is one artifact of an entry for the **DEV.to Sentry Agent Tracing
Challenge**: <https://dev.to/challenges/sentry-2026-12-02>

- **Submission deadline: December 27, 2026, 11:59 PM PST** (America/Los_Angeles).
- **Traces:** the harness was traced with **Sentry Agent Tracing** (external tracer;
  spans for model calls, tool calls, token usage and conversation ids). Before/after
  evidence — including the two defects this fork fixes — is summarized in
  [`FIXES.md`](FIXES.md).
- **Screentraces:** Sentry screenshots of the traces (conversations, span waterfalls,
  attribute details) are included in the submission post.
- **Demo:** a walkthrough video of the agent running is linked here when published
  (in production at the time of writing).

Verification for reviewers: the fixes ship with tests (`tests/models/`, 10/10 passing),
and the traced runs' raw evidence is described in FIXES.md with the exact commands.
