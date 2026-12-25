#!/usr/bin/env bash
# Fails if the repo is not safe to publish. Searches tracked files only, so git add first.
cd "$(git rev-parse --show-toplevel)" || exit 1
fail=0
chk() { if [ -n "$2" ]; then echo "FAIL: $1"; echo "$2" | head -20; fail=1; fi; }

chk "absolute or personal paths" \
  "$(git grep -nI -E '/Users/|/home/[a-z]|bhavyabansal|CMU Learning' -- . ':!scripts/check_release.sh')"
# data/ is anchored: src/gnnsparse/data/ is the loader package, not a dataset.
chk "tracked binaries or datasets" \
  "$(git ls-files | grep -E '\.(so|o|dylib|pyc|npz|npy|zip|gz|parquet)$|^data/|^_porting/')"
chk "files over 5 MB" \
  "$(git ls-files -z | xargs -0 ls -l 2>/dev/null | awk '$5 > 5000000 {print $9, $5}')"
chk "possible secrets" \
  "$(git grep -nI -i -E '(api[_-]?key|secret|token|passwd|password)["'\'']?[[:space:]]*[=:][[:space:]]*["'\'']?[A-Za-z0-9_-]{12,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}' -- . ':!scripts/check_release.sh')"
[ -f LICENSE ] || { echo "FAIL: LICENSE missing"; fail=1; }
[ "$fail" = 0 ] && echo "release check passed"
exit $fail
