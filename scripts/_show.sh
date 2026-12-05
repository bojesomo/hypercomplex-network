# Sourced by the run_*.sh scripts: `show <cmd> [args...]` prints the exact command (shell-quoted, so it
# can be copied and re-run) with a timestamp and a running step number, then executes it.
SHOW_STEP=0
show() {
  SHOW_STEP=$((SHOW_STEP + 1))
  printf '\n\033[1;36m[%s] step %d $' "$(date '+%Y-%m-%d %H:%M:%S')" "$SHOW_STEP" >&2
  printf ' %q' "$@" >&2
  printf '\033[0m\n' >&2
  "$@"
}
