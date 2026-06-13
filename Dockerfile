# Hugging Face Spaces (Docker) 用。uv で依存を入れて FastAPI サーバを起動する。
FROM python:3.12-slim

# uv バイナリをコピー(公式イメージから)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# HF Spaces はコンテナを非 root ユーザ (uid 1000) で実行する
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1
WORKDIR /app

# 依存だけ先に解決してレイヤキャッシュを効かせる(matplotlib は不要なので除外)
COPY --chown=user pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project

# アプリ本体
COPY --chown=user . .
RUN uv sync --frozen --no-default-groups

# HF Docker Space の既定ポート
ENV PORT=7860
EXPOSE 7860

# --no-sync: 起動時に再同期せず、ビルド済み venv をそのまま使う
CMD ["uv", "run", "--no-sync", "python", "server.py"]
