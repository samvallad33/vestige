# Vestige Dev Container Feature

This directory contains a ready-to-publish `containers.dev/features` bundle for VS Code Dev Containers and GitHub Codespaces.

## Usage in `.devcontainer/devcontainer.json`

Once published to GHCR at `ghcr.io/samvallad33/devcontainer-features/vestige`:

```json
{
  "features": {
    "ghcr.io/samvallad33/devcontainer-features/vestige:7": {
      "version": "7.2.0"
    }
  }
}
```

## Publishing to `containers.dev/features`

Publish from a dedicated `samvallad33/devcontainer-features` repository using `devcontainers-community/publish-feature@v1` with `base-path-to-features: "./src"`. Once published with public GHCR visibility and the `devcontainer-features` repository topic, `containers.dev/features` indexes the feature automatically.
