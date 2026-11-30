FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# In containers the process must listen on the container interface so Render and
# Docker port forwarding can reach it. The app detects container environments and
# binds 0.0.0.0 by default; without a valid AEGIS_PIN, operator controls stay locked.
EXPOSE 8080

HEALTHCHECK --interval=5m --timeout=10s --start-period=40s \
  CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=8).status==200 else 1)"

CMD ["python3", "run_cockpit.py"]
