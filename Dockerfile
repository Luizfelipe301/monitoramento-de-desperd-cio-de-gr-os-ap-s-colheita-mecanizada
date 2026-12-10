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
RUN python -m pip install --no-cache-dir --retries 5 --timeout 120 \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    "torch==2.15.0+cpu" "torchvision==0.29.2+cpu"

RUN python -m pip install --no-cache-dir --retries 5 --timeout 120 -r /app/requirements.txt

# Provides the system libraries required by OpenCV in the slim Python image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libxcb1 \
    && rm -rf /var/lib/apt/lists/*

# Copies the MVC application package into the image.
COPY app /app/app
COPY models/production/soybean_unet_4class.pt /app/models/production/soybean_unet_4class.pt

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
