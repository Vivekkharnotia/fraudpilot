FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MALLOC_ARENA_MAX=2
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY pyproject.toml params.yaml ./
COPY src ./src
COPY models/production ./models/production
RUN pip install --no-deps -e . \
 # The reference sample the monitor compares against is rebuilt from the same seed used in training.
 && python -c "import yaml,pandas as pd; from fraudpilot.simulate import generate; d=yaml.safe_load(open('params.yaml'))['data']; import os; os.makedirs('data',exist_ok=True); generate(d['n_train'],d['seed']).sample(d['n_reference'],random_state=0).to_parquet('data/reference.parquet',index=False)"
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
CMD ["sh", "-c", "uvicorn fraudpilot.serve.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
