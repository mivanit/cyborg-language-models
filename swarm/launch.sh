# Start N swarm workers, each a coding agent in its own window of one tmux
# session, `swarm`.
#   bash swarm/launch.sh 4                              four Claude Code workers
#   bash swarm/launch.sh 4 codex                        four Codex workers
#   bash swarm/launch.sh 4 claude http://10.0.0.5:8765  workers told where the server is
# Start the scoring server first: cyborg-lm serve <config.toml>
# Watch the workers with: tmux attach -t swarm   (Ctrl-b n for the next one)
# Stop them all with:     tmux kill-session -t swarm
# Run it again to add workers, of another kind if you like: numbering goes on
# from the windows that exist.
#
# The second argument is the command that starts an agent, and may carry flags.
# A worker runs curl and python3 many times an hour and, as agents ship, stops
# to ask before each: allow those two commands in the agent's settings, or pass
# its flag for that here.
set -euo pipefail
N="${1:?usage: launch.sh N [agent command] [server address]}"
CLI="${2:-claude}"
SERVER="${3:-http://127.0.0.1:8765}"
PROMPT_FILE="$(cd "$(dirname "$0")" && pwd)/WORKER.md"
SESSION=swarm
i=0
for _ in $(seq 1 "$N"); do
  # the next number no window has, so a second launch adds workers to the first
  taken="$(tmux list-windows -t "=$SESSION" -F '#{window_name}' 2>/dev/null || true)"
  i=$((i + 1))
  while grep -qx "worker$i" <<<"$taken"; do i=$((i + 1)); done
  if tmux has-session -t "=$SESSION" 2>/dev/null; then
    window="$(tmux new-window -d -P -F '#{window_id}' -t "=$SESSION:" -n "worker$i")"
  else
    window="$(tmux new-session -d -P -F '#{window_id}' -s "$SESSION" -n "worker$i")"
  fi
  tmux send-keys -t "$window" \
    "$CLI 'You are swarm worker worker$i. The scoring server is at $SERVER. Read $PROMPT_FILE and follow it.'" Enter
  echo "worker$i: $CLI (window worker$i of session $SESSION)"
done
