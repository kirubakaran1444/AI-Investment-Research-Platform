# 03 — Obsidian Second Brain Architecture

## Vault Structure
```
Investment-Research-Vault/
├── 00-Inbox/
├── 01-Companies/
├── 02-Industries/
├── 03-Research-Reports/
├── 04-Earnings-Calls/
├── 05-Financial-Statements/
├── 06-Investment-Theses/
├── 07-Evidence/
├── 08-Events/
├── 09-Concepts/
├── 10-Templates/
└── 99-Archive/
```

## Synchronization Rules
1. **Preview before write:** `/api/v1/obsidian/preview` renders exact Markdown and target path without touching disk.
2. **Idempotent note IDs:** Generated filenames use deterministic slugs/IDs so re-syncing updates cleanly without creating duplicates.
3. **Protect user-authored notes:** Existing notes without `generated_by: ai-investment-research-synthesis` frontmatter are **never overwritten** unless `allow_overwrite=true` is explicitly requested.
4. **Source separation:** Raw PDFs remain in `data/uploads/`; Obsidian stores structured Markdown knowledge notes with YAML frontmatter and `[[wikilinks]]`.
