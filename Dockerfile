FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir --index-url "$TORCH_INDEX" torch==2.9.1 torchvision==0.24.1
COPY train.py .
RUN python -c "import torch; from PIL import Image; from torchvision.ops import nms; assert nms(torch.tensor([[0.,0.,1.,1.]]), torch.tensor([1.]), 0.5).tolist() == [0]" && python train.py --help
ENTRYPOINT ["python", "-u", "/app/train.py"]
