FROM vllm/vllm-openai:latest

USER root

RUN sed -i 's@http://.*.ubuntu.com@https://mirrors.tuna.tsinghua.edu.cn@g' /etc/apt/sources.list

RUN apt-get update && apt-get install -y ninja-build && rm -rf /var/lib/apt/lists/*

RUN sed -i 's/if not is_uva_available():/if False:/g' /usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/buffer_utils.py

USER vllm