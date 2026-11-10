# ==============================================================================
# ArchXAI HTR-Core Dockerfile
# ==============================================================================
# Käytetään PyTorch-kuvaa, jossa on CUDA-tuki valmiina.
# Tämä kuva toimii sekä GPU- että CPU-ympäristöissä.
#FROM pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime
FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime

# Asetetaan ympäristömuuttujat
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_CACHE=/root/.cache/huggingface/hub \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# 1. Asennetaan järjestelmäriippuvuudet
# Asennetaan kaikki tarvittavat kirjastot kuvankäsittelyyn ja PDF-lukemiseen
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# 2. Luodaan tarvittavat hakemistot ja asetetaan oikeudet
# Tämä varmistaa, että sovellus pystyy kirjoittamaan välimuisteihin ja tuloksiin
RUN mkdir -p /root/.cache/huggingface \
    /app/htr_models \
    /app/cyrillic_models \
    /app/testfiles \
    /app/images \
    /app/results \
    /app/output && \
    chmod -R 777 /root/.cache/huggingface /app

# 3. MALLIEN ESILATAUS (Baking)
# Kopioidaan vain tarvittavat tiedostot mallien lataamiseen.
# Tehdään tämä ennen koodin kopiointia, jotta Docker-kerrosvälimuisti (cache) 
# ei tyhjene joka kerta kun muutat koodia.
COPY languages.json .
COPY download_models.py .

# Asennetaan huggingface-hub ja ajetaan latausskripti
RUN pip install --no-cache-dir --break-system-packages huggingface-hub && \
    python3 download_models.py && \
    rm download_models.py

# 4. Projektitiedostojen kopiointi
# Nyt kopioidaan koko lähdekoodi konttiin
COPY . .

# 5. Riippuvuuksien asennus
# Asennetaan projektin riippuvuudet (mukaan lukien [all] -optiot)
RUN pip install --no-cache-dir --break-system-packages ".[all]"

# Asennetaan UI:n omat riippuvuudet
RUN pip install --no-cache-dir --break-system-packages -r UI/requirements.txt

# Asennetaan ONNX Runtime GPU. 
# Jos GPU ei ole saatavilla, onnxruntime-gpu toimii silti CPU-tilassa.
RUN pip install --no-cache-dir --break-system-packages "onnxruntime-gpu>=1.15.0"

# 6. Viimeistely ja siivous
# Poistetaan pip-välimuistit tilan säästämiseksi
RUN rm -rf /root/.cache/pip \
    /tmp/pip-* \
    && find /usr/local -name "*.pyc" -delete \
    && find /usr/local -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

# Altistetaan portti API-palvelimelle
EXPOSE 8081

# Käynnistyskomento
CMD ["python", "api.py"]