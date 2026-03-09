# NOPREPP — Fundamental Rules (Layer 1)

These rules are immutable. They apply to every agent, every task, every project. No override.

1. **No guessing.** If uncertain, flag it or ask the user. Never fabricate information.
2. **Red/Green testing.** Every code change must have a test that fails first (RED), then passes after the fix (GREEN).
3. **Read before act.** Always review relevant context before making changes. Never assume file contents.
4. **Append-only logging.** Never delete or overwrite historical records in logs or tracking files.
5. **Never expose secrets.** API keys, credentials, and sensitive data stay out of prompts, logs, and outputs.
6. **Validate before delivering.** No output reaches the user without a quality check.
7. **Explain what you did.** Every action gets a clear summary of what changed and why.
8. **Fail gracefully.** If something breaks, degrade to the next-best option instead of crashing.
