# Demo: the remembered edit, five minutes

The story in one line: an agent makes a sensible fix, the tests pass, and customers get billed twice.
Vestige stops that edit because this project already learned the lesson, and lets the right fix through
once the facts change.

There is no dangerous command anywhere in it. A deny list has nothing to match.

## Run it

You need Node 22, git, and the `vestige`, `vestige-mcp` and `vestige-hook` binaries, 7.2.3 or newer.

```bash
node docs/demos/remembered-edit/demo.mjs
```

Press Enter to move between steps. If the binaries are not on `PATH`, set `VESTIGE_BIN` to their folder.
Each run makes a new temporary project and store with its own `HOME`, so running it again is the reset,
and your own store and editor settings are never touched.

Before a call, check that every step still behaves:

```bash
node docs/demos/remembered-edit/demo.mjs --fast
```

It runs straight through in a few seconds and exits 1 if any step differs.

## What to say

| Step | On screen | Words |
|---|---|---|
| 1 | Checkout errors on a gateway timeout, although $49 was taken | Here is a normal ticket. Checkout fails when the payment gateway times out. |
| 2 | The retry is added, the tests pass, money taken is $98 | This is the obvious fix. It is clean, it passes, and it charges people twice. |
| 3 | The same edit is stopped, and the agent is told to read the history | Same edit, with Vestige. This session was never told about the incident. The project remembers. |
| 4 | The recorded cause, then a second stop that quotes it | It has to read why the line exists. It tries again anyway, and it is told what happened last time. |
| 5 | The same helper is allowed in the catalog | This is not a banned word. Retrying a catalog read is fine, so it goes through. |
| 6 | The Cursor event format gets the same stop | Another editor, another session, same memory. |
| 7 | A new decision supersedes the old one | Now the gateway supports idempotency keys, so the old rule is out of date. We replace it, with the reason. |
| 8 | A random key is stopped, the order id is allowed, money taken is $49 | The new wrong answer is stopped. The right one ships, and the ticket is closed. |
| 9 | The log verifies, a copy with one letter changed does not | And nobody can quietly change the reason later. |

Close with a question: *What did your agent undo last month that somebody had already fixed?* That
answer is the partner's first decision to record in the trial.

## What is real and what is staged

- **Real:** every verdict comes from the installed `vestige-hook`, given the `PreToolUse` JSON an editor
  sends. Every decision is written by the installed `vestige-mcp` over MCP. The tests, the money totals
  and the log check are real runs.
- **Staged:** the shop and its gateway are small simulations, and the edits are scripted. No model is
  choosing them.

To let a real Claude Code session choose, run `demo.mjs --live`. It prepares the same project, then
prints a start command and a prompt to paste. A model can take another path, so rehearse it first.

## Answers to have ready

| Question | Answer |
|---|---|
| Can't I write this in `CLAUDE.md`? | You can, and the agent may follow it. Claude Code's own docs say memory files are [context, not enforced configuration](https://code.claude.com/docs/en/memory.md). |
| Can't I write my own hook? | Yes. Claude Code and Cursor both let a hook refuse a call. You would then need to build the record, the file scope, the forced read and the replacement of old decisions. |
| Doesn't something else do this? | Parts of it. [Mneme](https://mnemehq.com/integrations/claude-code/) checks edits against recorded decisions, and [align](https://dev.to/tom-at-align/my-coding-agent-kept-undoing-things-wed-already-decided-1od5) asks when an edit rewrites lines a decision wrote. Their pages, read on December 24, 2026, do not describe the whole sequence shown here: a required read, a stop that quotes the rejected approach, a replacement that changes the verdict, and a log that shows tampering. |
| What if the agent writes its own retry loop? | Before it reads the history, any edit to that file is stopped. After it reads the history, only the recorded name is matched, so a hand-written loop gets through. |
| Can it go around through the shell? | Before the read, a `sed -i` on that file is stopped too. After the read, the same `sed` gets through in 7.2.3. |
| What if Vestige is not running? | The history check needs the `vestige-mcp` server that the editor starts. With no server, 7.2.3 allows the edit. |
| Can the log be forged? | Changing it is detected. The signing key sits in the same folder, so someone with full access to the machine could sign a new log. |

## Leave these out of the demo

Both work, but a partner can break them in a minute.

- **Returning a reverted commit.** The commit hook refuses an exact copy of a reverted patch. Adding one
  unrelated file to the same commit gets it through.
- **`vestige ablate`.** It reports a self-confirming test whenever the new test and the fix are in the same
  commit, even when the test is good, because it runs the old test file against the old code.
