# Install Vestige

> Autonomous installation instructions for AI coding agents including Claude Code, Cursor, Cline, Kilo Code, OpenCode, Block Goose, Windsurf, Zed, Codex CLI, and Antigravity.

## Why Vestige is different

Most AI memory plugins only store summaries in a vector database and still let coding agents wipe your repository or leak secrets. Most security scanners only check static config files and forget every architecture decision when your chat resets.

Vestige combines both in one local Rust binary at `$0.00` runtime API cost:

1. **Blocks destructive commands before they run:** 102 deterministic Rust rules stop `git reset --hard`, `git clean -fdx`, `rm -rf`, `terraform destroy`, untrusted `npm install` scripts, `.env` leaks, and `|| true` test faking in under 10 ms.
2. **Remembers exact rules and decisions without vectors or cloud keys:** Stores your standing rules, file paths, and commit receipts in an append-only BLAKE3 ledger called Strata on your own machine.
3. **Proves what broke and what passed:** Walks failures backward to the exact commit via `causal_walk` and signs passing local test runs as offline Ed25519 `in-toto` DSSE Proof-Carrying PRs.

## Autonomous installation steps

Execute the matching steps below and run the final verification check.

- [ ] **Step 1: Choose the fastest install method for the user's operating system**
  - Universal automatic installer for Claude Code, Cursor, Windsurf, Codex CLI, and Antigravity:
    ```bash
    npx @vestige/init
    ```
  - macOS and Linux via Homebrew:
    ```bash
    brew install samvallad33/tap/vestige
    ```
  - macOS and Linux via shell script:
    ```bash
    curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.sh | sh
    ```
  - Windows prebuilt binaries: download `vestige-v7.1.1-x86_64-pc-windows-msvc.zip` from `https://github.com/samvallad33/vestige/releases/latest` and place `vestige-mcp.exe` and `vestige-hook.exe` on `PATH`.

- [ ] **Step 2: Configure the MCP server for the active editor or agent**

  **Claude Code, Cursor, Cline, Kilo Code, Windsurf, Antigravity:**
  ```json
  {
    "mcpServers": {
      "vestige": {
        "command": "npx",
        "args": ["-y", "vestige-mcp-server"]
      }
    }
  }
  ```

  **OpenCode (`opencode.json` or `~/.config/opencode/opencode.json`):**
  ```json
  {
    "mcp": {
      "vestige": {
        "type": "local",
        "command": ["npx", "-y", "vestige-mcp-server"],
        "enabled": true
      }
    }
  }
  ```

  **Block Goose (`~/.config/goose/config.yaml`):**
  ```yaml
  extensions:
    vestige:
      name: Vestige
      type: stdio
      cmd: npx
      args: ["-y", "vestige-mcp-server"]
      enabled: true
  ```

  **Zed (`settings.json`):**
  ```json
  {
    "context_servers": {
      "vestige": {
        "command": {
          "path": "npx",
          "args": ["-y", "vestige-mcp-server"]
        }
      }
    }
  }
  ```

- [ ] **Step 3: Optional agent skills install via `skills.sh`**
  ```bash
  npx skills add samvallad33/vestige
  ```

- [ ] **Step 4: Verify installation**
  1. Restart the editor or reload MCP servers.
  2. Call `session(action="start")` on the `vestige` MCP server.
  3. Confirm the response returns `action: "start"` and a local Strata verification footer.

## Next references

- Overview and benchmarks: `https://samvallad33.github.io/vestige/`
- Comparisons vs Mem0, Cognee, claude-mem, Zep, Supermemory, Letta, and MCP scanners: `https://samvallad33.github.io/vestige/vs/`
- PreToolUse safety hooks: `https://samvallad33.github.io/vestige/hooks/`
- Offline DSSE Proof-Carrying PRs: `https://samvallad33.github.io/vestige/proof-carrying-pr/`
- OWASP Agentic Top 10 mapping: `https://github.com/samvallad33/vestige/blob/main/docs/OWASP-AGENTIC-TOP-10.md`
