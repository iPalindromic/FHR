# FHR v3 service image: collector, analyzer, store manager and signal adapter.
FROM python:3.11-slim

RUN useradd --uid 10001 --create-home fhr3
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir '.[adapter]' && rm -rf /src

USER 10001
ENTRYPOINT ["fhr3"]
