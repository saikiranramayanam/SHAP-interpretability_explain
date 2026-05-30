FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Create required directories
RUN mkdir -p data/processed
RUN mkdir -p models
RUN mkdir -p results

# Healthcheck
HEALTHCHECK CMD python --version || exit 1

# Run full pipeline
CMD ["sh", "-c", "\
python src/prepare_data.py && \
python src/train_model.py && \
python src/generate_explanation.py && \
python src/evaluate_explanations.py"]