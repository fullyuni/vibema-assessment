FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install dependencies in a layer that only busts when pyproject.toml changes.
# We create a stub `src/` so `pip install -e .` resolves, then drop it — real
# source mounts in via volume at runtime.
COPY pyproject.toml ./
RUN mkdir -p src \
 && touch src/__init__.py \
 && pip install --no-cache-dir -e ".[dev]" \
 && rm -rf src

# Source, config, and data dirs come in via -v mount from the host.
CMD ["python", "-m", "src.generate"]
