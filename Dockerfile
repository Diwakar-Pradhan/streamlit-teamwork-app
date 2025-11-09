# Minimal Dockerfile for running the Streamlit app
FROM python:3.11-slim

# Set workdir
WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy app files
COPY . /app

# Expose Streamlit port
EXPOSE 8501

# Streamlit config: listen on 0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=true

# Default command
CMD ["streamlit", "run", "ml.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
