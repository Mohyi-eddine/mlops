FROM python:3.13-slim

WORKDIR /app

# Install dependencies first (better cache)
COPY requirements.txt .
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements.txt

# Copy project
COPY . .

# Default command (we will override in docker-compose later)
CMD ["python", "src/data/validate_data.py"]