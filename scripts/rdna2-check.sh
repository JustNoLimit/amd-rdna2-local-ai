#!/usr/bin/env bash
# rdna2-check.sh - read-only check of an AMD RDNA2 (RX 6000) Linux box for local AI.
# Changes nothing. Usage: bash rdna2-check.sh [extra python venv or ROCm dir ...]
set -u

ok()   { printf '  [ok]   %s\n' "$*"; }
warn() { printf '  [warn] %s\n' "$*"; }
info() { printf '  [info] %s\n' "$*"; }

echo "== System"
info "kernel $(uname -r)"
[ -r /etc/os-release ] && info "$(. /etc/os-release; echo "$PRETTY_NAME")"

echo "== GPU (from the kernel, no ROCm needed)"
targets=()
for p in /sys/class/kfd/kfd/topology/nodes/*/properties; do
  [ -r "$p" ] || continue
  v=$(awk '$1=="gfx_target_version"{print $2}' "$p")
  [ -n "$v" ] && [ "$v" != 0 ] || continue
  t=$(printf 'gfx%d%d%x' $((v/10000)) $((v/100%100)) $((v%100)))
  targets+=("$t")
  info "compute node: $t"
done
[ ${#targets[@]} -eq 0 ] && warn "no GPU in /sys/class/kfd (amdgpu not loaded, or no compute support)"
for f in /sys/class/drm/card*/device/mem_info_vram_total; do
  [ -r "$f" ] && info "VRAM $(( $(cat "$f") / 1024 / 1024 )) MiB ($(dirname "$f"))"
done

echo "== Access"
[ -r /dev/kfd ] && [ -w /dev/kfd ] && ok "/dev/kfd usable" || warn "/dev/kfd not usable: add yourself to the render group, then log in again"
id -nG | grep -qw render && ok "in group render" || warn "not in group render"
id -nG | grep -qw video  && ok "in group video"  || info "not in group video (some distros need it)"

echo "== HSA_OVERRIDE_GFX_VERSION"
if [ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]; then
  info "set to $HSA_OVERRIDE_GFX_VERSION (ROCm will treat the card as that target)"
else
  info "not set"
fi

echo "== rocBLAS kernels for your card"
found_native=0
# system ROCm, distro packages, and pip ROCm SDKs (TheRock) in venvs under $HOME or given as arguments
dirs=$(ls -d /opt/rocm*/lib/rocblas/library /usr/lib/*/rocblas/*/library 2>/dev/null
       for s in $(find "$HOME" "$@" -maxdepth 6 -type d -name '_rocm_sdk_*' 2>/dev/null); do
         [ -d "$s/lib/rocblas/library" ] && echo "$s/lib/rocblas/library"
       done)
for d in $dirs; do
  have=$(ls "$d" | grep -o 'gfx[0-9a-f]*' | sort -u | tr '\n' ' ')
  for t in "${targets[@]}"; do
    if echo " $have" | grep -qw "$t"; then ok "$t native: $d"; found_native=1
    else info "$t missing in $d (has: $have)"; fi
  done
done
[ -z "$dirs" ] && info "no rocBLAS found (fine if you only use Vulkan)"

echo "== Vulkan"
if command -v vulkaninfo >/dev/null; then
  vulkaninfo --summary 2>/dev/null | awk -F= '/deviceName/{gsub(/^ +/,"",$2); if ($2 !~ /llvmpipe/) print "  [info] Vulkan device: " $2}'
else
  warn "vulkaninfo not found (Debian/Ubuntu: vulkan-tools)"
fi

echo "== Pinned host memory limit (TTM)"
if [ -r /sys/module/ttm/parameters/pages_limit ]; then
  pl=$(cat /sys/module/ttm/parameters/pages_limit)
  info "ttm pages_limit $pl pages = $(( pl * 4 / 1024 / 1024 )) GiB (engines that pin RAM for MoE experts are capped by this)"
fi
info "system RAM $(awk '/MemTotal/{printf "%d", $2/1024/1024}' /proc/meminfo) GiB"

echo "== Summary"
for t in "${targets[@]}"; do
  case "$t" in
    gfx1030) ok "$t: the RDNA2 target that ROCm builds and most wheels ship" ;;
    gfx103[1-6])
      if [ $found_native = 1 ]; then ok "$t: native rocBLAS found (software using it needs no override; PyTorch and Ollama wheels still do)"
      else warn "$t: no native rocBLAS. Use Vulkan, or HSA_OVERRIDE_GFX_VERSION=10.3.0, or the TheRock gfx103X-all wheels"; fi ;;
    *) info "$t: not RDNA2, this guide may not apply" ;;
  esac
done
