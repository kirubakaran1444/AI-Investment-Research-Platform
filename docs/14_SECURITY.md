# 14 — Security Architecture

## Implemented Controls
1. **Authentication:** PBKDF2-HMAC-SHA256 password hashing (120k iterations, random 16-byte salt) + HMAC-SHA256 signed JWT tokens with expiration.
2. **Authorization (RBAC):** Hierarchical role enforcement (`viewer < researcher < admin`) applied directly in FastAPI dependencies (`require_role`), not just the UI.
3. **Upload & Filesystem Hardening:** Extension allowlist (`.pdf`, `.md`, `.txt`, `.csv`), max size limit (`25 MB`), filename sanitization, and `ensure_within_directory()` path traversal prevention.
4. **Prompt Injection Defense:** Heuristic scanner flags override/exfiltration attempts (`ignore_prior`, `disregard_system`, `exfil`, `role_override`) and wraps every retrieved passage in `<untrusted_evidence>` XML delimiters while escaping closing tags.
5. **Audit Trail:** SQLite `audit_events` logs user registration, document ingestion/deletion, research queries, evaluation runs, and Obsidian syncs.
6. **Secret Management:** `.env` is gitignored; `.env.example` contains placeholders only.

## Known Production Gaps (Documented Honestly)
- Multi-tenant row-level data isolation requires PostgreSQL + tenant_id scoping in a production deployment.
- Use a secrets manager (e.g., AWS Secrets Manager / Azure Key Vault) and HTTPS reverse proxy in shared environments.
- Prompt delimiters reduce risk but do not provide 100% mathematical immunity against indirect prompt injection.
