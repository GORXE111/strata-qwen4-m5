#!/bin/bash
# strata-qwen4-m5 installer: Qwen4-35B-A3B (full Balanced 22.6 GB experts) at 192K context + vision on a 16 GB Apple Silicon Mac.
#
#   ./scripts/install.sh                 # download weights from Hugging Face, install the v16 engine, write configs
#   ./scripts/install.sh --no-download   # weights are already in MODEL_DIR
#
# Env (optional):
#   MODEL_DIR     where the weights live   (default ~/.local/share/strata/Strata-data/models/qwen4-35b-a3b)
#   ENGINE_DIR    where the engine goes    (default ~/strata-qwen4-m5)
#   STRATA_HOME   the upstream Strata install with the serve runtime and the vision component (default ~/.local/share/strata)
#   HF_REPO       the weights repo          (default Linyang787878/Qwen4-35B-A3B-Strata-M5-16GB)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-$HOME/.local/share/strata/Strata-data/models/qwen4-35b-a3b}"
ENGINE_DIR="${ENGINE_DIR:-$HOME/strata-qwen4-m5}"
STRATA_HOME="${STRATA_HOME:-$HOME/.local/share/strata}"
HF_REPO="${HF_REPO:-Linyang787878/Qwen4-35B-A3B-Strata-M5-16GB}"
DOWNLOAD=1
[[ "${1:-}" == "--no-download" ]] && DOWNLOAD=0

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || { echo "Apple Silicon macOS only." >&2; exit 1; }
SERVE="$STRATA_HOME/terminal/0.1.75.2/serve/server.py"
VISION="$STRATA_HOME/components/shapes/q4_lite/engine/0.1.75.1-macos-arm64-metal/strata-vision"
if [[ ! -f "$SERVE" || ! -x "$VISION" ]]; then
  cat >&2 <<EOF
The upstream Strata runtime (terminal 0.1.75.2 + the q4_lite vision component 0.1.75.1) was not found under $STRATA_HOME.
Install Strata first (https://github.com/Niko1221/Strata, MIT) and set it up once for Qwen4-35B-A3B, then re-run this script.
EOF
  exit 1
fi

if [[ "$DOWNLOAD" -eq 1 ]]; then
  command -v hf >/dev/null || { echo "Install the Hugging Face CLI first: brew install huggingface-cli" >&2; exit 1; }
  mkdir -p "$MODEL_DIR"
  echo "Downloading $HF_REPO (~50 GB) into $MODEL_DIR ..."
  hf download "$HF_REPO" --local-dir "$MODEL_DIR" --exclude "README.md" ".gitattributes"
fi
for f in Qwen4-35B-A3B-Balanced.strata Qwen4-35B-A3B-PLE-Q8_0.gguf metal/balanced/Balanced-rot-q5_0.gguf metal/balanced/Balanced.gguf \
         metal/balanced/pack/dense.bin metal/balanced/profile.bin metal/balanced/vision/mmproj-Qwen4-35B-A3B-Vision.gguf \
         dflash2/qwen4-dflash2-q4_0.pack dflash2/qwen4_draft_vocab_40k.bin; do
  [[ -f "$MODEL_DIR/$f" ]] || { echo "missing $MODEL_DIR/$f" >&2; exit 1; }
done

mkdir -p "$ENGINE_DIR"
cp "$REPO_DIR/bin/strata" "$ENGINE_DIR/strata" && chmod +x "$ENGINE_DIR/strata"
rm -rf "$ENGINE_DIR/metal" && cp -R "$REPO_DIR/runtime/metal" "$ENGINE_DIR/metal"
for n in qwen4-balanced-192k-df2.json qwen4-balanced-192k.json qwen4-balanced-192k-high.json; do
  sed -e "s#__MODEL_DIR__#$MODEL_DIR#g" -e "s#__STRATA_HOME__#$STRATA_HOME#g" -e "s#__ENGINE_DIR__#$ENGINE_DIR#g" \
      "$REPO_DIR/configs/$n" > "$ENGINE_DIR/$n"
done
sed -e "s#__ENGINE_DIR__#$ENGINE_DIR#g" -e "s#__STRATA_HOME__#$STRATA_HOME#g" "$REPO_DIR/scripts/run-qwen4.sh" > "$ENGINE_DIR/run-qwen4.sh"
chmod +x "$ENGINE_DIR/run-qwen4.sh"
echo "Installed. Start with:  $ENGINE_DIR/run-qwen4.sh        (OpenAI API at http://127.0.0.1:8080/v1, model qwen4-35b-a3b-balanced)"
