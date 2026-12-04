# Cloud Sandbox & One-Click Blueprint Distribution

## 1. Render Blueprint
Uses root `render.yaml`. Embed in README or docs:

```markdown
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/samvallad33/vestige)
```

## 2. Fly.io
Uses root `fly.toml`:

```bash
fly launch --copy-config
```

## 3. Coder Registry (`coder/registry`)
Submit `integrations/coder-module/main.tf` via PR to `coder/registry` so remote VS Code, Cursor, and JetBrains cloud workspaces boot with Vestige pre-installed.

## 4. Railway Template Marketplace
Create a template from `samvallad33/vestige` `Dockerfile` in Railway workspace settings to publish on Railway Template Marketplace with up to 25% OSS usage kickbacks.

## 5. E2B & Daytona Sandboxes
- **E2B:** Build a pre-warmed snapshot running `curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.sh | sh`.
- **Daytona:** Run `samvallad33/vestige` `Dockerfile` as an OCI sandbox image for `<90ms` secure coding-agent environments.
