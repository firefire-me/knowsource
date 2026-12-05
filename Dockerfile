# syntax=docker/dockerfile:1
# KnowSource 生产镜像：多阶段构建，离线模式运行，无需任何 API Key 与外部服务。

##############################
# Stage 1: 前端生产构建
##############################
FROM node:20-bookworm-slim AS frontend-builder

WORKDIR /app/frontend

# 先拷贝依赖清单，充分利用 Build Cache
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

# 构建 TypeScript 类型检查 + Vite 产物到 /app/frontend/dist
COPY frontend/ ./
RUN npm run build

##############################
# Stage 2: Python 运行时（最终镜像）
##############################
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # 离线确定性内核：不请求任何 LM/搜索 API，面试演示可复现
    KNOWSOURCE_OFFLINE=true \
    KNOWSOURCE_BROWSER_HEADLESS=true \
    KNOWSOURCE_RUNTIME_DIR=data/runtime

WORKDIR /app

# 先装依赖，代码变更不会使该层缓存失效
# 国内网络构建可传：--build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ARG PIP_INDEX_URL=""
COPY requirements.txt ./
RUN if [ -n "$PIP_INDEX_URL" ]; then \
      pip install --no-cache-dir --index-url "$PIP_INDEX_URL" -r requirements.txt; \
    else \
      pip install --no-cache-dir -r requirements.txt; \
    fi

# 后端代码、语料/评测集、冻结网络回放与沙箱素材
COPY backend/ ./backend/
COPY data/ ./data/
COPY fixtures/ ./fixtures/
COPY sandbox/ ./sandbox/

# 前端构建产物（FastAPI 同端口静态托管）
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# 运行时数据目录占位（容器临时盘，重启清空，仅用于演示）
RUN mkdir -p data/runtime/artifacts data/runtime/experiments

# 非 root 运行
RUN groupadd --system --gid 10001 appuser \
    && useradd --system --uid 10001 --gid appuser --home-dir /home/appuser --create-home appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=8s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5).status == 200 else 1)"

# Render 等平台通过 PORT 环境变量指定端口；自有服务器默认 8000
CMD ["sh", "-c", "uvicorn backend.app.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
