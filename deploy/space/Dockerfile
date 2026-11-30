# Hugging Face Space (Docker SDK) for the Comment Perception Monitor.
# The Space builds this file; the app code itself comes from the GitHub repository.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN git clone --depth 1 https://github.com/abdulloh006/comment-perception-monitor.git .

# CPU-only PyTorch keeps the image small; the free Space has no GPU.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Models are downloaded on first use into a writable cache.
ENV HF_HOME=/tmp/hf-cache \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 7860
CMD ["streamlit", "run", "app/app.py", "--server.port", "7860", "--server.address", "0.0.0.0", \
     "--server.headless", "true", "--server.enableCORS", "false", "--server.enableXsrfProtection", "false"]
