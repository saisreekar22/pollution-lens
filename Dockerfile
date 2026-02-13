
# Use Python 3.11 which includes the 'audioop' module natively,
# solving the Py3.13 compatibility issue.
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    ffmpeg \
    micro \ 
    && rm -rf /var/lib/apt/lists/*
    
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Set permissions for Hugging Face Spaces
RUN chmod -R 777 /app

EXPOSE 7860

CMD ["python", "app.py"]
