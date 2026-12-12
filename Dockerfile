FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime@sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    HF_HOME=/code/weights/hf \
    DATA_DIR=/data \
    RESULT_DIR=/result \
    LLM_MODEL=/code/weights/Qwen3.5-4B-AOD2 \
    LIFEMATE_RUNTIME=shared \
    V9_PRESET=aod2 \
    V9_RULES=v2us_en2_aod2 \
    ASR_SPEECH_FORMAT=agree_or_dual_v1 \
    ASR_WHISPER_DTYPE=fp32 \
    V9_SPEECH_PLACEBO=0 \
    V9_ASR_POST=off \
    V9_ASR_RULE_SAFETY=0 \
    V9_TEMPORAL_IR_EXT=1 \
    ASR_PROVIDER=modules.asr.provider:EnsembleASRProvider

WORKDIR /code

COPY requirements.txt constraints-docker.txt ./
RUN python -m pip uninstall -y --break-system-packages torch triton \
 && python -m pip install --no-cache-dir --break-system-packages -r requirements.txt -c constraints-docker.txt

ENV CUDA_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cu13 \
    VLLM_USE_FLASHINFER_SAMPLER=0
ENV PATH="${CUDA_HOME}/bin:${PATH}"
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ \
 && rm -rf /var/lib/apt/lists/*

ENV V9_THINK_BUDGET=1024 \
    V9_TEMPORAL_IR_FIX=1 \
    V9_TEMPORAL_IR_MORE=1

COPY common /code/common
COPY modules /code/modules
COPY inference_pipeline /code/inference_pipeline
COPY asr_runtime /code/asr_runtime
COPY weights /code/weights
COPY predict.sh /code/predict.sh

RUN ln -sfn /code/weights/gipformer_v3_a7 /code/asr_runtime/gip/model \
 && test -s /code/weights/gipformer_v3_a7/encoder.onnx \
 && test -s /code/weights/gipformer_v3_a7/decoder.onnx \
 && test -s /code/weights/gipformer_v3_a7/joiner.onnx \
 && test -s /code/weights/whisper_ft_all_v2_20261106/model.safetensors \
 && test -s "$LLM_MODEL/config.json" \
 && test ! -e "$LLM_MODEL/adapter_config.json" \
 && (test -s "$LLM_MODEL/model.safetensors.index.json" || test -s "$LLM_MODEL/model.safetensors") \
 && "$CUDA_HOME/bin/nvcc" --version | grep -q "release 13.0," \
 && extra=$(ls /code/weights | grep -vxE 'Qwen3.5-4B-AOD2|gipformer_v3_a7|whisper_ft_all_v2_20261106' || true) \
 && { test -z "$extra" || { echo "unexpected weights in image: $extra" >&2; exit 1; }; } \
 && chmod +x /code/inference_pipeline/run.sh /code/predict.sh
CMD ["/bin/bash", "/code/predict.sh"]
