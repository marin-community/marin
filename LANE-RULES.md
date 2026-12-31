# #155 shared worktree

Use `~/Documents/marin-worktrees/155-unified` on `benfeuer/155-unified` for new #155 work and replacement launches. Running Iris roots keep the bundles submitted with their original launches. Driver-widen continues its replacements at claim boundaries.

- Run `git status --short` before editing. Coordinate with the owner of any file that has uncommitted edits before touching it.
- Keep commits small and stage only files you own. Check `git diff --cached --name-only` before committing.
- Run `git pull --rebase` before committing. If the shared tree has pending edits that prevent a pull, coordinate with the lane that owns them. Push every commit to `origin benfeuer/155-unified`.
- Never run `git reset --hard`, `git stash`, `git checkout -- .`, or force-push in this worktree.
- Treat prior worktrees as read-only. Keep them on disk until every root launched from them has ended, then list them for cleanup.
- Keep the #162 hold on new RNO2A GPU jobs and leave existing Iris roots running.
