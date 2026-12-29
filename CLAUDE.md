# CLAUDE.md

Instructions for Claude when working in **TerraSculpt**. Follow these rules together with [AGENTS.md](AGENTS.md).

## Core Rules

1. **No AI-Assisted Tags or Attribution:**
   - **Never** add `Co-Authored-By:` trailers for Claude or any AI tool to commits.
   - **Never** add "AI-assisted", "Generated with Claude", or similar tags/footers in commit messages, PR bodies, comments, or docs.
2. **Branch & PR Workflow:**
   - Never push directly to `main`. Always work on a feature/fix/chore branch and open a Pull Request.
   - Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).
   - Follow `.github/PULL_REQUEST_TEMPLATE.md` when opening or updating PRs.
3. **Scope & Quality:**
   - TerraSculpt focuses specifically on **ground/earth creation and sculpting** (especially easy elevation and digging), keeping workflows clean and CPU-friendly.
   - Keep changes minimal, modular, well-tested, and verified locally before pushing.
   - Ensure `.github/workflows/ci.yml` checks pass on every PR.
   - All contributions fall under the **Apache License 2.0** (`LICENSE`).

See [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md) for the complete repository guidelines.
