terraform {
  required_version = ">= 1.0"
  required_providers {
    coder = {
      source  = "coder/coder"
      version = ">= 2.0"
    }
  }
}

variable "agent_id" {
  type        = string
  description = "The ID of a Coder agent."
}

variable "vestige_version" {
  type        = string
  default     = "7.2.1"
  description = "Vestige GitHub release version to install."
}

resource "coder_script" "vestige" {
  agent_id     = var.agent_id
  display_name = "Install Vestige Safety Kernel & MCP"
  icon         = "https://samvallad33.github.io/vestige/favicon.svg"
  run_on_start = true
  script       = <<-EOT
    #!/bin/sh
    set -eu
    curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.sh | sh
  EOT
}
