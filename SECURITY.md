# Security Policy

## Supported versions

Only the latest release receives security updates. The project is early-stage
(0.x), so please upgrade to the newest version when a fix is published.

| Version | Supported          |
| ------- | ------------------ |
| latest  | :white_check_mark: |
| < 0.1.0 | :x:                |

## Reporting a vulnerability

Please **do not open a public issue** for security vulnerabilities.

Report them privately by email to the maintainer (see the repository owner's
profile for contact details) or via GitHub's private vulnerability reporting
when enabled. Include:

- A short description of the issue.
- Steps to reproduce.
- Affected version(s).
- Any proposed mitigation.

We will acknowledge receipt within a few days and aim to publish a fix before
disclosing details publicly.

## Security model

- **No network egress to the cloud.** local-rag talks only to the Ollama base
  URL you configure (default `http://127.0.0.1:11434`) and reads/writes only the
  SQLite database path you configure. Proxy environment variables are ignored
  for Ollama requests.
- **No API keys.** Everything runs against a local Ollama instance.
- **Snippets are plain text.** Search results are never rendered as HTML, so
  there is no HTML/script-injection surface.
- **File handling is defensive.** Symlinks and junctions are skipped, files over
  500 KB and binaries are ignored, and per-file errors never abort a run.
