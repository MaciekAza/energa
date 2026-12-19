FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir --index-url "$TORCH_INDEX" torch==2.9.1 torchvision==0.24.1
RUN python -m pip install --no-cache-dir matplotlib
COPY train.py .
COPY predict_validation.py .
COPY gate_benchmark.py .
COPY train_pole_detector.py .
COPY predict_pole_validation.py .
COPY predict_two_stage_validation.py .
COPY entrypoint.py .
RUN python -c "import torch; from PIL import Image; from torchvision.ops import nms; from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights; assert nms(torch.tensor([[0.,0.,1.,1.]]), torch.tensor([1.]), 0.5).tolist() == [0]; MaskRCNN_ResNet50_FPN_Weights.DEFAULT.get_state_dict(progress=True)" && python train.py --help && python train_pole_detector.py --help && python predict_pole_validation.py --help && python predict_two_stage_validation.py --help
ENTRYPOINT ["python", "-u", "/app/entrypoint.py"]
