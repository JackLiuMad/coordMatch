FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml .
COPY src/ src/
COPY README.md .
COPY LICENSE .

COPY coordmatch-data/pyproject.toml coordmatch-data/
COPY coordmatch-data/src/ coordmatch-data/src/

RUN pip install --no-cache-dir -e ".[pg]" -e ./coordmatch-data

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "coordmatch.service.api.app:app", "--host", "0.0.0.0", "--port", "8000"]