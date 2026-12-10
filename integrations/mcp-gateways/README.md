# Enterprise MCP Gateway & Registry Submissions

This folder holds ready-to-submit catalog manifests for enterprise MCP control planes and asymmetric distribution channels.

## 1. Stacklok ToolHive (`stacklok/toolhive`)
Submit `toolhive-registry-entry.json` via Pull Request to `stacklok/toolhive` so platform teams using ToolHive can provision Vestige with zero outbound network permissions.

## 2. Obot Kubernetes MCP Gateway (`obot-platform/obot`)
Submit `obot-catalog-entry.yaml` to the Obot MCP catalog so Kubernetes platform engineering teams can offer Vestige as an approved internal security and causal memory server.

## 3. Lasso MCP Gateway (`lasso-security/mcp-gateway`)
Configure Vestige behind Lasso or alongside Lasso telemetry using the local `stdio` binary (`vestige-mcp`) and verify zero external egress.

## 4. Aqua & Mise Registry (`aquaproj/aqua-registry`)
Open a Pull Request in `aquaproj/aqua-registry` adding `integrations/aqua-registry/pkgs/samvallad33/vestige/registry.yaml` under `pkgs/samvallad33/vestige/registry.yaml`. Once merged, developers install Vestige directly via `mise use aqua:samvallad33/vestige`.

## 5. Sovereign EU Public Catalogue (`opencode.de`)
Submit `https://github.com/samvallad33/vestige` to Germany's `opencode.de` and the EU Open Source Solutions Catalogue using the root `publiccode.yml` already verified at `v7.2.1`.

## 6. Academic & Deep Research Indexes (Zenodo, OpenAlex, Google Scholar)
1. Enable `samvallad33/vestige` inside Zenodo GitHub integration so `CITATION.cff` mints a DataCite DOI on every release and flows into OpenAlex and Google Dataset Search.
2. Export `docs/research/VESTIGE-TECHNICAL-REPORT.md` to PDF and upload to OSF Preprints or arXiv so Google Scholar and Semantic Scholar index Vestige's reproducible benchmarks.
