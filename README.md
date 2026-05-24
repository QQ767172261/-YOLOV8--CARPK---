如何使用深度学习框架目标检测算法YOLOV8模型训练 CARPK无人机车辆检测数据集 无人机车辆计数检测数据集的训练及应用
@[toc]

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/217e654140ab48a582cbf0118ba3b2f0.png)
CARPK车辆检测数据集，可用于车辆计数
train:1158张
val:290张
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/89d44d9e08134ba7a3b59c4fd048dd70.png)
一个类别car
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/62bc89471a9a4b9c8a662a9b3f649868.png)
如何使用 YOLOv8 进行目标检测任务，包括环境搭建、数据准备、模型训练、推理以及评估。

### 一、准备工作

#### 1. 环境搭建

首先确保已经安装了 Anaconda 或 Miniconda，并创建一个新的 Python 虚拟环境：

```bash
conda create -n yolov8_carpk python=3.8
conda activate yolov8_carpk
```

然后安装 PyTorch 和其他必要的库：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
pip install ultralytics opencv-python matplotlib numpy tqdm tensorboard
```

#### 2. 数据准备

假设数据集结构如下：

```
carpk_dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

同时，准备好了一个 `data.yaml` 文件来描述数据集的路径和类别信息：

```yaml
train: ./carpk_dataset/images/train
val: ./carpk_dataset/images/val

nc: 1
names: ['car']
```

请确保 `data.yaml` 文件中的路径是相对于当前工作目录的正确路径。

### 二、模型训练

#### 1. 加载预训练模型

从 Ultralytics 加载 YOLOv8 的一个预训练模型作为起点：

```python
from ultralytics import YOLO

model = YOLO('yolov8s.pt')  # 或者选择其他尺寸的模型
```

#### 2. 开始训练

使用您的数据集对模型进行微调：

```python
results = model.train(
    data='path/to/data.yaml',  # 替换为您的 data.yaml 文件路径
    epochs=100,                # 根据需要调整
    batch=16,                  # 调整以适应 GPU 内存
    imgsz=640,                 # 图像大小
    project='runs/detect/carpk',
    name='yolov8s_carpk'
)
```

### 三、模型推理

#### 1. 推理单张图片

加载训练好的模型并对新图像进行预测：

```python
from ultralytics import YOLO
import cv2
from PIL import Image

model = YOLO('runs/detect/carpk/yolov8s_carpk/weights/best.pt')
results = model('path/to/new_image.jpg')

# 显示结果
for r in results:
    im_array = r.plot()  # 绘制边界框和标签
    im = Image.fromarray(im_array[..., ::-1])  # RGB PIL image
    im.show()
```

#### 2. 批量推理

编写脚本来遍历整个文件夹中的所有图像，并应用上述推理步骤。以下是一个简单的批量推理示例：

```python
import os

source_dir = 'path/to/test_images'  # 测试图像所在目录
output_dir = 'runs/detect/output'

os.makedirs(output_dir, exist_ok=True)

for filename in os.listdir(source_dir):
    if filename.endswith('.jpg') or filename.endswith('.png'):
        img_path = os.path.join(source_dir, filename)
        results = model(img_path)
        
        for r in results:
            im_array = r.plot()
            im = Image.fromarray(im_array[..., ::-1])
            output_path = os.path.join(output_dir, filename)
            im.save(output_path)
            print(f"Saved {output_path}")
```

### 四、模型评估

在验证集上评估模型性能：

```python
metrics = model.val(data='path/to/data.yaml', split='val')
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
```

以上我呢子及代码仅供参考学习使用。
