#!/usr/bin/env bash
# Qwen4-35B-A3B (NVIDIA FP4-Local + the original BF16 n-gram table + the DFlash2 drafter) on ONE DGX Spark: download if needed, wait for memory, evict stale
# page cache, serve, wait healthy.
# Everything is configured in recipe.yaml (or the yaml given: ./run.sh other.yaml). OpenAI API on :$PORT. ./stop.sh stops, ./view.sh logs.
set -euo pipefail
cd "$(dirname "$0")"
command -v docker >/dev/null || { echo "docker is required"; exit 1; }
RECIPE="${1:-recipe.yaml}"; [ -f "$RECIPE" ] || { echo "✗ no $RECIPE here"; exit 1; }

# --- tiny recipe.yaml reader (two-level: section -> key: value; strips quotes/comments) ---------
rkey() {  # rkey <section> <key>
  awk -v s="$1" -v k="$2" '
    /^[A-Za-z_]/ { sec=$1; sub(":$","",sec) }
    sec==s && $1==k":" {
      sub(/^[ ]*[^:]*:[ ]*/,""); sub(/[ ]+#.*$/,"")
      gsub(/^["\x27]|["\x27]$/,""); print; exit
    }' "$RECIPE"
}
rsection() {  # all key/value lines of a section, "key<TAB>value" (quotes/comments stripped)
  awk -v s="$1" '
    /^[A-Za-z_]/ { sec=$1; sub(":$","",sec); next }
    sec==s && $1 ~ /^[A-Za-z0-9_-]+:$/ || (sec==s && /^[ ]+[A-Za-z0-9_.-]+:[ ]/) {
      line=$0; sub(/^[ ]+/,"",line)
      key=line; sub(/:.*/,"",key)
      val=line; sub(/^[^:]*:[ ]*/,"",val); sub(/[ ]+#.*$/,"",val)
      gsub(/^["\x27]|["\x27]$/,"",val)
      if (key != "") print key "\t" val
    }' "$RECIPE"
}

IMAGE="$(rkey server image)";       PORT="$(rkey server port)"
HF_REPO="$(rkey server model)";     DRAFT_REPO="$(rkey server drafter)"
MODELS_DIR="$(rkey server models_dir)"; CACHE_DIR="$(rkey server cache_dir)"
CPUSET="$(rkey server cpuset)"
NAME="qwen4-35b-a3b"
mkdir -p "$MODELS_DIR" "$CACHE_DIR"
MODELS_ABS="$(cd "$MODELS_DIR" && pwd)"; CACHE_ABS="$(cd "$CACHE_DIR" && pwd)"
LOCAL_NAME="$(basename "$HF_REPO")";  MODEL_DIR="$MODELS_ABS/$LOCAL_NAME"
DRAFT_NAME="$(basename "$DRAFT_REPO")"; DRAFT_DIR="$MODELS_ABS/$DRAFT_NAME"
PLE_REPO="$(rkey server ple_model)"
PLE_NAME="$(basename "${PLE_REPO:-}")"; PLE_DIR="${PLE_REPO:+$MODELS_ABS/$PLE_NAME}"
EVICT_DIRS=("$(readlink -m "$MODEL_DIR")" "$(readlink -m "$DRAFT_DIR")")
[ -n "$PLE_REPO" ] && EVICT_DIRS+=("$(readlink -m "$PLE_DIR")")

# --- Hugging Face access ------------------------------------------------------------------------------
# Anonymous downloads are rate-limited. Token order: $HF_TOKEN → ~/.cache/huggingface/token (from `hf auth login`) → ask,
# when interactive. Nothing is stored by this script; `hf auth login` is how a token is kept.
hf_access() {  # hf_access <hf-repo>   — exports HF_TOKEN when one is found or entered; returns 1 when the download cannot work
  local repo="$1" meta gated code who
  if [ -z "${HF_TOKEN:-}" ] && [ -s "$HOME/.cache/huggingface/token" ]; then
    HF_TOKEN="$(tr -d '\n' < "$HOME/.cache/huggingface/token")"; export HF_TOKEN
  fi
  meta="$(curl -s --max-time 15 "https://huggingface.co/api/models/$repo" || true)"
  case "$meta" in
    *'"gated":"auto"'*|*'"gated":"manual"'*|*'"gated":true'*) gated=yes ;;
    *'"gated":false'*) gated=no ;;
    "") echo "  (huggingface.co not reachable — skipping the access check)"; return 0 ;;
    *) echo "✗ $repo: not found on Hugging Face (or private)"; return 1 ;;
  esac
  if [ -z "${HF_TOKEN:-}" ]; then
    if [ "$gated" = yes ]; then
      echo "· $repo is a GATED model — accept its agreement at https://huggingface.co/$repo, create a READ token at"
      echo "  https://huggingface.co/settings/tokens, then export HF_TOKEN=hf_...  or  hf auth login, and rerun"
      if [ -t 0 ]; then
        read -rsp "  paste the token now to continue (input hidden; Enter aborts): " HF_TOKEN; echo
        [ -n "$HF_TOKEN" ] || return 1
        export HF_TOKEN
      else
        return 1
      fi
    else
      echo "· no Hugging Face token (HF_TOKEN unset, no hf auth login) — anonymous downloads are rate-limited; a free READ token"
      echo "  from https://huggingface.co/settings/tokens is faster:  export HF_TOKEN=hf_...   or   hf auth login"
      if [ -t 0 ]; then
        read -rsp "  paste a token to use it now, or Enter to continue anonymously: " HF_TOKEN; echo
        if [ -n "$HF_TOKEN" ]; then export HF_TOKEN; else unset HF_TOKEN; fi
      fi
      [ -n "${HF_TOKEN:-}" ] || return 0
    fi
  fi
  who="$(curl -s --max-time 15 -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/api/whoami-v2 | sed -n 's/.*"name":"\([^"]*\)".*/\1/p' | head -1)"
  [ -n "$who" ] || { echo "✗ the Hugging Face token is not valid (whoami failed) — check HF_TOKEN / hf auth login"; return 1; }
  code="$(curl -s -o /dev/null -w '%{http_code}' -L --max-time 30 -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/$repo/resolve/main/config.json")"
  case "$code" in
    200) echo "· Hugging Face: $who" ;;
    401|403) echo "✗ $who has no access to $repo — accept its agreement at https://huggingface.co/$repo, then rerun"; return 1 ;;
    *) echo "  (access check returned HTTP $code — continuing)" ;;
  esac
}

# --- weights: FP4-Local ~33G + the 42G BF16 n-gram table (only its 11 PLE shards) + 0.8G drafter; resumable (rerun on interruption) ---
# "complete" = the marker file is there AND no partial blob is left behind by an interrupted download (huggingface_hub keeps
# them under .cache/huggingface/download/*.incomplete and resumes them).
fetch() {  # fetch <hf-repo> <local dir> <marker file>
  local repo="$1" dir="$2" marker="$3" name; name="$(basename "$dir")"
  if [ ! -f "$dir/$marker" ] || [ -n "$(find "$dir/.cache" -name '*.incomplete' -print -quit 2>/dev/null)" ]; then
    hf_access "$repo" || exit 1
    echo "· downloading $repo -> $dir"
    if command -v hf >/dev/null; then
      hf download "$repo" --local-dir "$dir"
    else
      # -t gives tqdm a TTY so per-file progress bars actually render; HF_TOKEN passes through if exported
      TTY=""; [ -t 1 ] && TTY="-t"
      # the container runs as root — hand the files back to the host user afterwards
      docker run --rm $TTY -e HF_TOKEN -v "$MODELS_ABS:/dl" --entrypoint python3 "$IMAGE" \
        -c "from huggingface_hub import snapshot_download; import subprocess; snapshot_download('$repo', local_dir='/dl/$name'); subprocess.run(['chown', '-R', '$(id -u):$(id -g)', '/dl/$name'], check=False)"
    fi
  fi
}
fetch "$HF_REPO" "$MODEL_DIR" model.safetensors.index.json
fetch "$DRAFT_REPO" "$DRAFT_DIR" model.safetensors

# --- the BF16 n-gram (PLE) table source: only the files that hold its 128 shards (~42G), not the whole 113G model ---
# (the mbx loader takes the ngram_embedding shards from here instead of the checkpoint's FP8 table; MBX_PLE_BF16)
fetch_files() {  # fetch_files <hf-repo> <local dir> <file>...
  local repo="$1" dir="$2"; shift 2; local f files=("$@") name miss=0; name="$(basename "$dir")"
  for f in "${files[@]}"; do [ -f "$dir/$f" ] || miss=1; done
  [ "$miss" = 0 ] && [ -z "$(find "$dir/.cache" -name '*.incomplete' -print -quit 2>/dev/null)" ] && return 0
  hf_access "$repo" || exit 1
  echo "· downloading $repo: ${#files[@]} file(s) -> $dir"
  if command -v hf >/dev/null; then
    hf download "$repo" "${files[@]}" --local-dir "$dir"
  else
    local pat; pat=$(printf "'%s'," "${files[@]}"); pat="[${pat%,}]"
    TTY=""; [ -t 1 ] && TTY="-t"
    docker run --rm $TTY -e HF_TOKEN -v "$MODELS_ABS:/dl" --entrypoint python3 "$IMAGE" \
      -c "from huggingface_hub import snapshot_download; import subprocess; snapshot_download('$repo', local_dir='/dl/$name', allow_patterns=$pat); subprocess.run(['chown', '-R', '$(id -u):$(id -g)', '/dl/$name'], check=False)"
  fi
}
if [ -n "$PLE_REPO" ]; then
  mkdir -p "$PLE_DIR"
  fetch_files "$PLE_REPO" "$PLE_DIR" model.safetensors.index.json config.json
  mapfile -t PLE_FILES < <(python3 - "$PLE_DIR/model.safetensors.index.json" <<'PY'
import json, sys
wm = json.load(open(sys.argv[1]))["weight_map"]
print("\n".join(sorted({f for k, f in wm.items() if ".ple_embedding.ngram_embedding." in k and ".shard_" in k})))
PY
)
  [ "${#PLE_FILES[@]}" -gt 0 ] || { echo "✗ $PLE_REPO: no ngram_embedding shards in its index"; exit 1; }
  fetch_files "$PLE_REPO" "$PLE_DIR" "${PLE_FILES[@]}"
fi

# --- assemble docker env + vllm flags straight from the recipe ----------------------------------
ENVS=()
while IFS=$'\t' read -r k v; do [ -n "$k" ] || continue; [ "$k" = MBX_PLE_BF16 ] && [ -z "$PLE_REPO" ] && continue; ENVS+=(-e "$k=$v"); done < <(rsection env)
FLAGS=()
while IFS=$'\t' read -r k v; do
  case "$v" in
    true)        FLAGS+=("--$k");;
    false|null|"") ;;
    *)           FLAGS+=("--$k" "$v");;
  esac
done < <(rsection vllm)

# kernel page compaction — read-only check (the fix needs root → ./tune-host.sh). On a Spark the GPU's memory is
# ordinary pages; the kernel's proactive compactor migrating them measured as 4-5 s stalls every ~37 s (~10 %).
cp_now=$(cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo "?")
if [ "$cp_now" != 0 ]; then
  echo "  ⚠ vm.compaction_proactiveness is $cp_now (want 0): expect ~10 % lower throughput and periodic 4-5 s stalls"
  echo "    under load. One-time fix, needs sudo, shows what it runs first:  ./tune-host.sh"
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true

# memory gate (unified memory: a serve relaunched seconds after a teardown gets a PHANTOM "CUDA out of memory" — the
# previous container's GPU pages take 30-60 s to come back). The serve takes ~96G (weights 44G, KV, graphs).
t=0; while :; do
  avail=$(free -g | awk '/^Mem:/{print $7}')
  [ "${avail:-0}" -ge 100 ] && { echo "  ✓ memory: ${avail}G available"; break; }
  [ "$t" -ge 120 ] && { echo "  ✗ only ${avail}G available after 120 s (need ~100G) — another container on the box? (docker ps)"; exit 1; }
  [ "$t" = 0 ] && echo "  · waiting for memory to come back (${avail}G available, need 100G)…"
  sleep 5; t=$((t+5))
done
# evict our own checkpoint files from the page cache (no root: POSIX_FADV_DONTNEED via dd) — the GPU driver wants pages
# that are FREE, and a large stale shard cache during the load has stalled it
find "${EVICT_DIRS[@]}" -type f -name "*.safetensors" -exec dd if={} iflag=nocache count=0 status=none \; 2>/dev/null || true
echo "  · page cache: checkpoint files evicted — MemFree $(awk '/^MemFree/{printf "%d", $2/1048576}' /proc/meminfo)G"
[ "$(rkey env MBX_DEPTH_MODE)" = dynamic ] && echo "  · draft depth: dynamic $(rkey env MBX_DEPTH_MIN)-7, ceiling $(rkey env MBX_DEPTH_CEIL) (recipe.yaml env)"
echo "· starting $NAME  ($IMAGE)  on :$PORT — healthy in ~3 min; the very first boot on a box also compiles kernels (a few minutes, once)"
docker run -d --name "$NAME" --gpus all --ipc=host \
  ${CPUSET:+--cpuset-cpus "$CPUSET"} \
  -p "$PORT:8000" \
  -v "$MODELS_ABS:/models" -v "$CACHE_ABS:/cache" \
  -v "$(readlink -f "$MODEL_DIR"):/models/$LOCAL_NAME" \
  -v "$(readlink -f "$DRAFT_DIR"):/models/$DRAFT_NAME" \
  ${PLE_REPO:+-v "$(readlink -f "$PLE_DIR"):/models/$PLE_NAME"} \
  ${PLE_REPO:+-e MBX_PLE_BF16=/models/$PLE_NAME} \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer-workspace \
  -e VLLM_CACHE_ROOT=/cache/vllm-cache \
  "${ENVS[@]}" \
  --entrypoint vllm "$IMAGE" serve "/models/$LOCAL_NAME" --port 8000 "${FLAGS[@]}" >/dev/null

echo "· streaming engine logs until healthy (Ctrl-C detaches; the container keeps booting)"
docker logs -f "$NAME" 2>&1 &
LOGS=$!
trap 'kill "$LOGS" 2>/dev/null || true' EXIT INT TERM
WMODEL="$(rkey vllm served-model-name)"; WMODEL="${WMODEL:-Qwen/Qwen4-35B-A3B}"
# keep the checkpoint out of the page cache while the serve boots: loading reads ~47G of shards into it, and the KV cache
# is allocated AFTER the load — on a Spark the GPU driver needs FREE pages, and a full page cache there fails the
# allocation silently (NVRM NV_ERR_NO_MEMORY) and hangs the first request. No root: POSIX_FADV_DONTNEED via dd.
evict() { find "${EVICT_DIRS[@]}" -type f -name "*.safetensors" -exec dd if={} iflag=nocache count=0 status=none \; 2>/dev/null || true; }
for i in $(seq 1 480); do
  evict
  if curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    kill "$LOGS" 2>/dev/null || true; wait "$LOGS" 2>/dev/null || true
    # warm-up + self-check: one short thinking-on request. The first real request then hits a warm engine, and the
    # answer (OAK, middle letter A) shows thinking and output both work.
    python3 - "$PORT" "$WMODEL" <<'WARMUP' || echo "· warm-up skipped"
import json, re, sys, time, urllib.request
port, model = sys.argv[1], sys.argv[2]
q = "What is the word starting with O ending with K and that word has less then 4 letters. And what is his middle letter?"
body = {"model": model, "max_tokens": 8000, "messages": [{"role": "user", "content": q}]}
t0 = time.time()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
m = json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]
ans = " ".join((m.get("content") or "").split())
ok = bool(re.search(r"\b(OAK|OK)\b", ans.upper()))   # OAK (middle A) or OK (no middle letter)
print(f"{'✓' if ok else '⚠'} warm-up: {time.time() - t0:.1f} s · {ans[:90]}")
WARMUP
    echo
    echo "──────────────────────────────────────────────────────────"
    echo "✓ server booted — OpenAI-compatible API is live"
    echo "    endpoint : http://127.0.0.1:$PORT/v1      model: $WMODEL"
    echo "    monitor  : ./view.sh          (throughput, KV, acceptance)"
    echo "    stop     : ./stop.sh"
    echo "──────────────────────────────────────────────────────────"
    exit 0
  fi
  if ! docker ps -q --filter "name=$NAME" | grep -q .; then
    kill "$LOGS" 2>/dev/null || true; wait "$LOGS" 2>/dev/null || true
    echo "✗ container exited — see above"; exit 1
  fi
  sleep 5
done
echo "✗ not healthy after 40 min — still booting? watch: docker logs -f $NAME"; exit 1
