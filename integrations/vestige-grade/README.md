# Vestige Agent-Safety Grader

Run a zero-dependency OWASP Agentic Top 10 readiness audit on any local repository and generate an embeddable README SVG badge.

## Usage

```bash
node integrations/vestige-grade/bin/vestige-grade.mjs . --badge docs/vestige-grade.svg
```

Embed the generated badge in your `README.md`:

```markdown
[![Vestige Agent-Safe](docs/vestige-grade.svg)](https://samvallad33.github.io/vestige/playground/)
```
