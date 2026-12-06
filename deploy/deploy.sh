#!/usr/bin/env bash
# 서버에서 root로 실행한다: sudo bash deploy/deploy.sh <릴리스 디렉터리> [커밋 SHA]
# 릴리스 디렉터리 구성 (GitHub Actions가 만든다):
#   app/, pyproject.toml, poetry.lock, requirements.txt (poetry.lock에서 뽑은 해시 고정 목록, dev 제외)
#   deploy/{deploy.sh,sync-insight-core.service}
# 처음 실행하면 서버 준비(uv·Python 3.11·서비스 계정·systemd)까지 한다. 이후에는 이미 된 단계를 건너뛴다.
# 헬스체크에 실패하면 직전 릴리스로 되돌리고 실패로 끝난다.
set -euo pipefail
# Backend·Core 저장소 배포가 동시에 돌면 스왑·apt 설치가 겹치므로 서버에서 한 번에 하나씩 돌린다
exec 9>/run/lock/sync-insight-deploy.lock
flock 9

STAGE=$(realpath "$1")
RELEASE_SHA=${2:-manual}
BASE=/opt/sync-insight/core
APP_USER=syncinsight-core
UNIT=sync-insight-core.service
KEEP_RELEASES=3
PYTHON_VERSION=3.11
# 서비스 계정이 읽을 수 있도록 Python과 캐시를 /root 밖에 둔다
export UV_PYTHON_INSTALL_DIR=/opt/sync-insight/python
export UV_CACHE_DIR=/var/cache/sync-insight/uv

log() { echo "[deploy:core] $*"; }

# 메모리 1GB 서버를 여러 명이 같이 쓰므로(VS Code Server 등) 스왑이 없으면 apt·venv 설치 중 메모리가 바닥난다.
# Backend 저장소의 deploy.sh도 같은 /swapfile을 확인한다.
ensure_swap() {
  swapon --show=NAME --noheadings | grep -qx /swapfile && return
  if [[ ! -f /swapfile ]]; then
    log "2GB 스왑 파일 생성"
    fallocate -l 2G /swapfile
    chmod 600 /swapfile
    mkswap /swapfile >/dev/null
  fi
  swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
}

setup_server() {
  ensure_swap
  if ! command -v curl >/dev/null || ! command -v openssl >/dev/null; then
    apt-get -o DPkg::Lock::Timeout=300 update -q
    DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y -q --no-install-recommends curl ca-certificates openssl
  fi
  if ! command -v uv >/dev/null; then
    log "uv 설치"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
  fi
  id "$APP_USER" >/dev/null 2>&1 || useradd --system --home-dir /var/lib/sync-insight-agentmem --shell /usr/sbin/nologin "$APP_USER"
  install -d -m 700 -o "$APP_USER" -g "$APP_USER" /var/lib/sync-insight-agentmem
  # DB and credentials live outside individual releases.
  install -d -m 755 /opt/sync-insight "$BASE" "$BASE/releases" "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR"
  install -d -m 750 /etc/sync-insight
  if [[ ! -s /etc/sync-insight/core-token ]]; then
    local credential
    credential=$(mktemp /etc/sync-insight/.core-token.XXXXXX)
    openssl rand -hex 32 > "$credential"
    mv -T "$credential" /etc/sync-insight/core-token
  fi
  # Ubuntu 24.04 기본 python3는 3.12라서 가이드 기준(3.11.x)을 uv로 따로 둔다
  uv python install --quiet "$PYTHON_VERSION"
  install -m 644 "$STAGE/deploy/$UNIT" /etc/systemd/system/
  systemctl daemon-reload
  systemctl enable "$UNIT" >/dev/null
}

health_check() {
  local deadline=$((SECONDS + 120)) body
  until body=$(curl --max-time 2 -fsS http://127.0.0.1:810/health 2>/dev/null) \
      && grep -q '"status":"UP"' <<<"$body"; do
    ((SECONDS < deadline)) || { log "헬스체크 실패: ${body:-응답 없음}"; return 1; }
    sleep 3
  done
  log "Core 정상: $body"
}

switch_to() {
  ln -sfn "$1" "$BASE/current.new" && mv -T "$BASE/current.new" "$BASE/current"
  systemctl restart "$UNIT"
}

setup_server

RELEASE=$BASE/releases/$(date +%Y%m%d%H%M%S)-$RELEASE_SHA
log "릴리스 $RELEASE 준비"
install -d -m 755 "$RELEASE"
cp -r "$STAGE"/app "$STAGE"/pyproject.toml "$STAGE"/poetry.lock "$STAGE"/requirements.txt "$RELEASE"/
uv venv --quiet --python "$PYTHON_VERSION" "$RELEASE/.venv"
uv pip install --quiet --python "$RELEASE/.venv/bin/python" -r "$RELEASE/requirements.txt"
chown -R root:root "$RELEASE"

PREVIOUS=$(readlink -f "$BASE/current" 2>/dev/null || true)
switch_to "$RELEASE"

if ! health_check; then
  journalctl -u "$UNIT" -n 80 --no-pager || true
  if [[ -n "$PREVIOUS" && -d "$PREVIOUS" ]]; then
    log "직전 릴리스로 되돌림: $PREVIOUS"
    switch_to "$PREVIOUS"
  fi
  rm -rf "$RELEASE"
  exit 1
fi

# 현재 릴리스를 포함해 최근 KEEP_RELEASES개만 남긴다
ls -1dt "$BASE"/releases/*/ | tail -n +$((KEEP_RELEASES + 1)) | while read -r old; do
  [[ "$(realpath "$old")" == "$(readlink -f "$BASE/current")" ]] || rm -rf "$old"
done
log "배포 완료: $(readlink -f "$BASE/current")"
