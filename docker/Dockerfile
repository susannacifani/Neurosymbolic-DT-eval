# Ambiente del progetto: Python 3.12, torch 2.10.0 con CUDA 12.8 e le stesse versioni dei pacchetti del
# venv locale (requirements.lock.txt). Il codice e i dati non sono nell'immagine: la cartella NRM viene montata
# in /workspace da run.sh, quindi i risultati restano sul disco del server.
# Sul server servono solo Docker, il driver NVIDIA (>= 570, per CUDA 12.8) e il NVIDIA Container Toolkit.
# Build (dalla cartella NRM): docker build -t nrm-dt docker/
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    USER=nrm \
    LOGNAME=nrm \
    MPLCONFIGDIR=/tmp/matplotlib \
    MPLBACKEND=Agg \
    SDL_VIDEODRIVER=dummy

RUN pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128

COPY requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install -r /tmp/requirements.lock.txt

WORKDIR /workspace
CMD ["bash"]
