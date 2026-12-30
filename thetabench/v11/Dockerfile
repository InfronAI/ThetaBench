FROM python:3.12-slim-bookworm
COPY *.whl /wheels/
RUN python -m pip install --no-cache-dir --no-index --find-links=/wheels wasmtime==51.0.0 && rm -rf /wheels
COPY worker.py /opt/diagnose/worker.py
USER 65534:65534
ENTRYPOINT ["python", "-I", "-B", "-u", "/opt/diagnose/worker.py"]
