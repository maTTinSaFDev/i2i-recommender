FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install -r requirements.txt

COPY pyproject.toml README.md main.py ./
COPY src ./src
RUN python -m pip install --no-deps .

RUN mkdir -p /app/data /app/artifacts /app/output

ENTRYPOINT ["python", "main.py"]
CMD ["run"]
