# Starts from a small official Python image for a predictable runtime.
FROM python:3.12-slim

# Keeps Python output visible in Docker logs and avoids bytecode cache files.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Sets the application directory used by the image commands.
WORKDIR /app

# Installs dependencies before copying frequently changed application code.
COPY requirements.txt /app/requirements.txt

# Installs the declared application dependencies without pip's download cache.
RUN python -m pip install --no-cache-dir -r /app/requirements.txt

# Copies the MVC application package into the image.
COPY app /app/app

# Includes the root documents so the image works even without development mounts.
COPY Requisitos.md ROADMAP.md /app/

# Includes versioned database migrations and their Alembic configuration.
COPY migrations /app/migrations
COPY alembic.ini /app/alembic.ini
COPY tests /app/tests

# Documents the port served by the FastAPI container.
EXPOSE 8000

# Provides a production-safe default command; Compose can override it for development.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
