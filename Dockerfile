FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# v3.0: default local bind. Override AEGIS_HOST=0.0.0.0 and set AEGIS_PIN
# in the container environment or the app will refuse to start.
ENV AEGIS_HOST=127.0.0.1
EXPOSE 8080

HEALTHCHECK --interval=5m --timeout=10s --start-period=40s \
  CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=8).status==200 else 1)"

CMD ["python3", "run_cockpit.py"]
