#!/bin/bash
# Copy the committed tree at HEAD to $WORK/mfu-hillclimb/code-<sha> on Vultr and print that directory.
# Run from the local checkout root. Only tracked files are sent (rsync's .gitignore filter misses negations).
set -euo pipefail
sha=$(git rev-parse --short=10 HEAD)
dest=/work/openathena-ihodes/asartran/mfu-hillclimb/code-$sha
git diff --quiet HEAD || { echo "uncommitted changes; commit first" >&2; exit 1; }
ssh amd-vultr "mkdir -p $dest"
git ls-files -z | rsync -a --from0 --files-from=- . "amd-vultr:$dest/"
ssh amd-vultr "echo $sha > $dest/COMMIT && mkdir -p $dest/logs/mfu_hillclimb"
echo "$dest"
