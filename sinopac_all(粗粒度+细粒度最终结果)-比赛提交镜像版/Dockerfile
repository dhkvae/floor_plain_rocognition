# FROM python:3.11.13
# #Python 3.11.13 (main, Jun  5 2025, 13:12:00) [GCC 11.2.0] on linux
# # Ubuntu 18.04.5 LTS 
# #  cuda_11.6.r11.6/compiler.31057947_0
# WORKDIR /app

# COPY . .

# RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# RUN chmod +x run.sh

# ENTRYPOINT ["/bin/bash", "run.sh"]
FROM python:3.11.13

WORKDIR /app


RUN apt-get update && \
    apt-get install -y \
        ffmpeg \
        libsm6 \
        libxext6 \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY . .


RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

RUN chmod +x run.sh

ENTRYPOINT ["/bin/bash", "run.sh"]