# One platform registration and one model registration, no other model plugins.
export USER=glm LOGNAME=glm
export VLLM_PLUGINS=glm_mega VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/tmp/glm-plugin:$PWD/build/joint/verified:$PWD/serving"
cp -r serving /tmp/glm-src
python3 -m pip install --quiet --disable-pip-version-check --no-index --no-build-isolation --no-deps --target /tmp/glm-plugin /tmp/glm-src
