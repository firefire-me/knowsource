#!/usr/bin/env bash
# KnowSource 一键部署脚本（Linux 服务器，root 或具备 sudo 权限）
# 用法：curl -fsSL https://raw.githubusercontent.com/firefire-me/knowsource/main/deploy.sh | bash
# 或克隆仓库后执行：sudo bash deploy.sh
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/knowsource}"
REPO_URL="${REPO_URL:-https://github.com/firefire-me/knowsource.git}"
# 国内服务器可指定 PyPI 镜像加速，例如：sudo PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ bash deploy.sh
PIP_INDEX_URL="${PIP_INDEX_URL:-}"

echo "==> [1/5] 检查 Docker 环境"
if ! command -v docker >/dev/null 2>&1; then
  echo "未检测到 Docker，使用 get.docker.com 官方脚本安装"
  curl -fsSL https://get.docker.com | sh
fi
systemctl enable --now docker
docker --version
docker compose version

echo "==> [2/5] 拉取或更新代码到 ${APP_DIR}"
if [ -d "${APP_DIR}/.git" ]; then
  # 国内网络访问 GitHub 偶发抖动：HTTP/1.1 + 低速超时 + 最多 3 次退避重试
  pull_ok=0
  for attempt in 1 2 3; do
    if GIT_HTTP_LOW_SPEED_LIMIT=1000 GIT_HTTP_LOW_SPEED_TIME=20 \
      git -C "${APP_DIR}" -c http.version=HTTP/1.1 pull --ff-only; then
      pull_ok=1
      break
    fi
    echo "git pull 第 ${attempt}/3 次失败，10 秒后重试..." >&2
    sleep 10
  done
  if [ "$pull_ok" -ne 1 ]; then
    echo "代码拉取连续失败，请稍后检查服务器到 GitHub 的网络" >&2
    exit 1
  fi
else
  git clone "${REPO_URL}" "${APP_DIR}"
fi
cd "${APP_DIR}"

echo "==> [3/5] 构建镜像并后台启动（离线模式，无需 API Key）"
BUILD_ARGS=()
if [ -n "$PIP_INDEX_URL" ]; then
  echo "使用 PyPI 镜像：${PIP_INDEX_URL}"
  BUILD_ARGS=(--build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}")
fi
# up 子命令不接受 --build-arg，先显式 build 再 up，缓存命中时 build 秒退
docker compose build "${BUILD_ARGS[@]}"
docker compose up -d

echo "==> [4/5] 本地健康检查（最多等待 60 秒）"
ok=0
for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    ok=1
    break
  fi
  sleep 2
done

echo "==> [5/5] 容器状态与健康响应"
docker compose ps
curl -s http://127.0.0.1:8000/api/health && echo

if [ "${ok}" -eq 1 ]; then
  echo
  echo "部署成功。请在云控制台防火墙/安全组放行 TCP 8000 端口，然后访问："
  echo "  http://<服务器公网IP>:8000"
else
  echo "健康检查未通过，请执行：docker compose logs --tail=100 排查" >&2
  exit 1
fi
