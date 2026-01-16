FROM python:3.12-slim

WORKDIR /app

# System deps (optional but helps some wheels)
RUN pip install --no-cache-dir --upgrade pip

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY task1.py /app/task1.py
COPY system_prompt.txt /app/system_prompt.txt

ENV PORT=7860
EXPOSE 7860

# Make Python output unbuffered so Gradio URLs show up immediately in `docker compose up`
ENV PYTHONUNBUFFERED=1

# By default, don't create public tunnels from inside Docker.
# For this lab we default to share=true; override with env if needed.
ENV GRADIO_SHARE=true

CMD ["python", "-u", "task1.py"]




