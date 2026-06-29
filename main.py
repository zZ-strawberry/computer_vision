"""
Neural Style Transfer — 原论文复现
===================================
严格按照 Gatys et al. (2016) "A Neural Algorithm of Artistic Style" (CVPR 2016) 实现。

核心思路：
  1. 用 ImageNet 预训练的 VGG19 作为特征提取器（权重冻结，不训练）
  2. 高层特征 (conv4_2) 编码图像的"内容"语义
  3. 多层 Gram 矩阵 (conv1_1~conv5_1) 编码图像的"风格"纹理统计
  4. 从内容图初始化生成图像 x，通过 L-BFGS 优化 x 的像素值，
     使 x 同时匹配内容特征和风格 Gram 矩阵

用法：
    python main.py    # 遍历 images/ 下所有 content_* × style_* 组合，输出到 output/
"""

import copy
import os

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
import torchvision.models as models
import torchvision.transforms as transforms

# ======================== 全局配置 ========================

CONTENT_PATH = "images/content_cat.jpg"     # 单组模式下的默认内容图
STYLE_PATH = "images/style_starry_night.jpg" # 单组模式下的默认风格图
OUTPUT_DIR = "output"                        # 输出目录
IMAGE_DIR = "images"                         # 存放所有测试图像的目录

RUN_ALL_COMBOS = True   # True=遍历 IMAGE_DIR 下所有 content_* × style_* 组合
CONTENT_PREFIX = "content_"
STYLE_PREFIX = "style_"
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SKIP_EXISTING = False   # True=跳过已存在的结果图（用于断点续跑）

IMAGE_SIZE = 512        # 输出图像分辨率（正方形，512×512）
USE_GPU = True          # 是否使用 GPU（自动检测 CUDA 可用性）

INIT_METHOD = "content" # 生成图初始化方式："content"=从内容图复制，"noise"=随机噪声
NUM_STEPS = 300         # L-BFGS 优化步数（论文原文约 300 步收敛）
LOG_INTERVAL = 50       # 每隔多少步打印一次损失值

# 损失权重：L_total = α·L_content + β·L_style + γ·L_TV
CONTENT_WEIGHT = 1.0    # α — 内容损失权重
STYLE_WEIGHT = 1e6      # β — 风格损失权重（通常远大于 α，因为 Gram 矩阵值很小）
TV_WEIGHT = 0.0         # γ — TV 正则权重（原论文未使用，设为 0；改进版中设为 1e-6）

# 风格层权重：每层可单独调整权重，默认等权
# conv1_1/conv2_1 捕获低级纹理（笔触、边缘），conv4_1/conv5_1 捕获高级结构（色块分布）
STYLE_LAYER_WEIGHTS = {
    "conv1_1": 1.0,
    "conv2_1": 1.0,
    "conv3_1": 1.0,
    "conv4_1": 1.0,
    "conv5_1": 1.0,
}

# cuDNN 自动寻找最优卷积算法，输入尺寸固定时可显著加速
torch.backends.cudnn.benchmark = True

# 设备选择：优先 CUDA GPU，回退到 CPU
device = torch.device("cuda" if (torch.cuda.is_available() and USE_GPU) else "cpu")
print(f"Using device: {device}")

# CPU 模式下降级：减小图像尺寸以避免过慢
if device.type == "cpu":
    IMAGE_SIZE = min(IMAGE_SIZE, 256)

# 创建输出目录
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


# ======================== 工具函数 ========================

def _ensure_file(path):
    """检查文件是否存在，不存在则抛出异常。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

def _ensure_dir(path):
    """检查目录是否存在，不存在则抛出异常。"""
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Folder not found: {path}")

def list_images(root_dir, prefix):
    """列出 root_dir 下所有以 prefix 开头的图像文件，按文件名排序返回路径列表。
    例如 list_images("images", "content_") → ["images/content_building.jpg", "images/content_cat.jpg", ...]
    """
    _ensure_dir(root_dir)
    items = []
    for name in sorted(os.listdir(root_dir)):
        path = os.path.join(root_dir, name)
        ext = os.path.splitext(name)[1].lower()
        if os.path.isfile(path) and name.startswith(prefix) and ext in ALLOWED_EXTS:
            items.append(path)
    return items

def get_image_lists():
    """返回 (content_list, style_list)。
    RUN_ALL_COMBOS=True 时遍历所有组合；否则只用单组。
    """
    if RUN_ALL_COMBOS:
        content_list = list_images(IMAGE_DIR, CONTENT_PREFIX)
        style_list = list_images(IMAGE_DIR, STYLE_PREFIX)
        if not content_list:
            raise FileNotFoundError(f"No content images found in {IMAGE_DIR}")
        if not style_list:
            raise FileNotFoundError(f"No style images found in {IMAGE_DIR}")
    else:
        _ensure_file(CONTENT_PATH)
        _ensure_file(STYLE_PATH)
        content_list = [CONTENT_PATH]
        style_list = [STYLE_PATH]
    return content_list, style_list

def build_output_path(content_path, style_path):
    """根据内容图和风格图的文件名生成输出路径。
    例如 content_cat.jpg × style_starry_night.jpg → output/result_content_cat__style_starry_night.jpg
    """
    content_name = os.path.splitext(os.path.basename(content_path))[0]
    style_name = os.path.splitext(os.path.basename(style_path))[0]
    filename = f"result_{content_name}__{style_name}.jpg"
    return os.path.join(OUTPUT_DIR, filename)


# ======================== 图像预处理 ========================

# 标准 ImageNet 预处理流水线：Resize→CenterCrop→ToTensor（归一化到 [0,1]）
loader = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
])

def image_loader(image_name):
    """加载图像文件，预处理为 [1, 3, H, W] 的 float tensor 并放到指定设备上。"""
    image = Image.open(image_name).convert("RGB")
    image = loader(image).unsqueeze(0)  # 增加 batch 维度：[3,H,W] → [1,3,H,W]
    return image.to(device, torch.float)


# ======================== 模型构建 ========================

def build_vgg19_avgpool():
    """构建特征提取网络：基于 ImageNet 预训练的 VGG19，将所有 MaxPool 替换为 AvgPool。

    为什么要替换？
    论文原文指出 AvgPool 产生的特征图更平滑，生成的图像伪影更少。
    MaxPool 只保留最大值响应，会丢失空间细节；AvgPool 保留所有值的平均，过渡更自然。
    这是原论文的一个重要实现细节。

    返回值：nn.Sequential，包含 VGG19 features 部分的全部层（已替换池化层）。
    """
    # 兼容 torchvision 新老版本的权重加载 API
    try:
        cnn = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
    except TypeError:
        cnn = models.vgg19(pretrained=True).features

    cnn = cnn.to(device).eval()  # eval 模式：关闭 Dropout 和 BatchNorm 的训练行为

    # 遍历所有子层，将 MaxPool2d 替换为 AvgPool2d（保持 kernel_size/stride/padding 不变）
    new_layers = []
    for layer in cnn.children():
        if isinstance(layer, nn.MaxPool2d):
            new_layers.append(
                nn.AvgPool2d(
                    kernel_size=layer.kernel_size,
                    stride=layer.stride,
                    padding=layer.padding,
                )
            )
        else:
            new_layers.append(layer)
    return nn.Sequential(*new_layers)

# 构建全局 VGG19 模型（整个程序只构建一次，后续 deepcopy 使用）
cnn = build_vgg19_avgpool()

# ImageNet 归一化参数：VGG19 训练时使用的均值和标准差
# 输入图像需要先做 (x - mean) / std 才能与预训练权重匹配
cnn_normalization_mean = torch.tensor([0.485, 0.456, 0.406]).to(device)
cnn_normalization_std = torch.tensor([0.229, 0.224, 0.225]).to(device)


# ======================== 损失模块 ========================
# 这些模块被"插入"到 VGG19 的 Sequential 中，像透明的中间层一样：
# 前向传播时，它们把输入原样传出（return input_tensor），同时记录损失值。
# 这样一次前向传播就能同时计算所有层的损失，效率很高。

class Normalization(nn.Module):
    """ImageNet 归一化层：将 [0,1] 范围的输入标准化为 VGG19 期望的分布。
    公式：output = (input - mean) / std
    """
    def __init__(self, mean, std):
        super().__init__()
        # view(-1,1,1) 将 [3] 变为 [3,1,1]，支持广播到 [B,3,H,W]
        self.mean = mean.view(-1, 1, 1)
        self.std = std.view(-1, 1, 1)

    def forward(self, img):
        return (img - self.mean) / self.std

def gram_matrix(input_tensor):
    """计算 Gram 矩阵 —— 风格表示的核心。

    数学定义：G = F · F^T （F 是展平后的特征矩阵）
    直觉理解：Gram 矩阵记录了特征图中每个通道与其他通道的"共激活"强度。
    - 两个通道同时激活 → 对应 Gram 元素值大
    - 与空间位置无关 → 只编码"纹理统计"，不编码"具体内容"

    例如：梵高星空的旋涡纹理会在多个通道间产生强共激活，
    而猫的照片的毛发纹理会产生不同的共激活模式。

    输入：[B, C, H, W] 的特征图
    输出：[B*C, B*C] 的 Gram 矩阵（已归一化）
    """
    b, c, h, w = input_tensor.size()
    features = input_tensor.view(b * c, h * w)  # 展平空间维度：[B,C,H,W] → [B*C, H*W]
    G = torch.mm(features, features.t())         # 矩阵乘法：F · F^T → [B*C, B*C]
    return G.div(b * c * h * w)                  # 归一化：除以元素总数，消除尺寸影响

class ContentLoss(nn.Module):
    """内容损失模块 —— 衡量生成图与内容图在高层特征上的差异。

    被插入到 VGG19 的 conv4_2 层之后。
    前向传播时：记录当前特征与目标特征的 MSE 损失，然后原样传递输入。
    目标特征在初始化时从内容图提取一次，之后 detach 不再更新。
    """
    def __init__(self, target, weight=1.0):
        super().__init__()
        self.target = target.detach()  # detach：目标不参与梯度计算
        self.weight = weight

    def forward(self, input_tensor):
        # MSE 损失：||F^l(x) - F^l(p)||²，其中 p 是内容图，x 是生成图
        self.loss = nn.functional.mse_loss(input_tensor, self.target) * self.weight
        return input_tensor  # 透明传递，不影响后续层

class StyleLoss(nn.Module):
    """风格损失模块 —— 衡量生成图与风格图在 Gram 矩阵上的差异。

    被插入到 VGG19 的 conv1_1 ~ conv5_1 层之后。
    初始化时从风格图提取目标 Gram 矩阵；
    前向传播时计算当前 Gram 与目标 Gram 的 MSE。
    """
    def __init__(self, target_feature, weight=1.0):
        super().__init__()
        self.target = gram_matrix(target_feature).detach()  # 预计算目标 Gram 矩阵
        self.weight = weight

    def forward(self, input_tensor):
        G = gram_matrix(input_tensor)  # 当前生成图的 Gram 矩阵
        self.loss = nn.functional.mse_loss(G, self.target) * self.weight
        return input_tensor  # 透明传递

def total_variation_loss(input_tensor):
    """Total Variation (TV) 正则项 —— 抑制高频噪声，提升图像平滑度。

    数学定义：TV(x) = Σ|x_{i,j+1} - x_{i,j}| + Σ|x_{i+1,j} - x_{i,j}|
    即相邻像素差的绝对值之和（水平方向 + 垂直方向）。

    直觉：如果图像有大量锯齿/棋盘噪声，相邻像素差异大，TV 值就高。
    在损失函数中加入 -γ·TV 项（γ>0），鼓励优化器生成更平滑的图像。

    原论文未使用（γ=0），改进版中设 γ=1e-6。
    """
    diff_w = torch.abs(input_tensor[:, :, :, :-1] - input_tensor[:, :, :, 1:]).mean()  # 水平方向差分
    diff_h = torch.abs(input_tensor[:, :, :-1, :] - input_tensor[:, :, 1:, :]).mean()  # 垂直方向差分
    return diff_w + diff_h


# ======================== VGG19 层命名映射 ========================
# VGG19 features 部分共 16 个卷积层 + 5 个池化层。
# PyTorch 的 Sequential 只给数字索引，我们需要手动映射到论文中的命名。
# 命名规则：block{block_id}_layer{layer_id}，如 conv4_2 = 第 4 个 block 的第 2 个卷积层。

CONV_NAME_BY_INDEX = {
    1: "conv1_1", 2: "conv1_2",       # Block 1：64 通道，捕获边缘、颜色
    3: "conv2_1", 4: "conv2_2",       # Block 2：128 通道，捕获纹理组合
    5: "conv3_1", 6: "conv3_2", 7: "conv3_3", 8: "conv3_4",  # Block 3：256 通道
    9: "conv4_1", 10: "conv4_2", 11: "conv4_3", 12: "conv4_4",  # Block 4：512 通道，高层语义
    13: "conv5_1", 14: "conv5_2", 15: "conv5_3", 16: "conv5_4",  # Block 5：512 通道，最抽象
}

# 内容层：conv4_2 —— 高层语义特征，编码"图像里有什么"（物体、结构），忽略低级细节
content_layers = ["conv4_2"]
# 风格层：每个 block 取第一个卷积层 —— 多尺度捕获纹理统计
# conv1_1→笔触边缘，conv3_1→纹理组合，conv5_1→色块分布
style_layers = ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"]


# ======================== 核心：组装损失模型 ========================

def get_model_and_losses(cnn, style_img, content_img):
    """在 VGG19 的指定层插入 ContentLoss / StyleLoss 模块，构建带损失的前向模型。

    工作原理：
    1. 逐层遍历 VGG19，将每层按顺序添加到新 model 中
    2. 当遇到 content_layers 中的层（如 conv4_2）→ 在其后插入 ContentLoss
    3. 当遇到 style_layers 中的层（如 conv1_1~5_1）→ 在其后插入 StyleLoss
    4. 截断到最后一个 Loss 层（后面不需要了，节省计算）


    返回值：(model, style_losses, content_losses)
    - model：带 Loss 插件的 VGG19 Sequential
    - style_losses / content_losses：Loss 模块列表，用于提取 .loss 属性
    """
    cnn = copy.deepcopy(cnn)  # 深拷贝，避免修改全局模型
    normalization = Normalization(cnn_normalization_mean, cnn_normalization_std).to(device)

    model = nn.Sequential(normalization)  # 第一层：ImageNet 归一化
    content_losses = []
    style_losses = []

    # 逐层遍历 VGG19，用 conv_counter 记录卷积层序号（用于查表命名）
    conv_counter = 0
    for layer in cnn.children():
        if isinstance(layer, nn.Conv2d):
            conv_counter += 1
            layer_name = CONV_NAME_BY_INDEX.get(conv_counter)  # 如 "conv4_2"
        elif isinstance(layer, nn.ReLU):
            layer = nn.ReLU(inplace=False)  # 必须 inplace=False，否则无法正确计算梯度
            layer_name = f"relu_{conv_counter}"
        elif isinstance(layer, nn.AvgPool2d):
            layer_name = f"pool_{conv_counter}"
        else:
            raise RuntimeError(f"Unrecognized layer: {layer.__class__.__name__}")

        # 将当前层添加到 model
        model.add_module(f"{layer_name}_{len(model)}", layer)

        # 如果当前层是内容层 → 在其后插入 ContentLoss
        if layer_name in content_layers:
            target = model(content_img).detach()  # 用内容图前向一次，提取目标特征
            content_loss = ContentLoss(target, weight=1.0)
            model.add_module(f"content_loss_{layer_name}", content_loss)
            content_losses.append(content_loss)

        # 如果当前层是风格层 → 在其后插入 StyleLoss
        if layer_name in style_layers:
            target_feature = model(style_img).detach()  # 用风格图前向一次，提取目标特征
            weight = STYLE_LAYER_WEIGHTS.get(layer_name, 1.0)
            style_loss = StyleLoss(target_feature, weight=weight)
            model.add_module(f"style_loss_{layer_name}", style_loss)
            style_losses.append(style_loss)

    # 截断到最后一个 Loss 层（Loss 之后的层不需要，节省显存和计算）
    for i in range(len(model) - 1, -1, -1):
        if isinstance(model[i], (ContentLoss, StyleLoss)):
            model = model[: i + 1]
            break

    return model, style_losses, content_losses


# ======================== 核心：风格迁移优化 ========================

def run_style_transfer(content_path, style_path, output_path):
    """执行单组风格迁移：加载图像 → 构建模型 → L-BFGS 优化 → 保存结果。

    整个过程不训练网络权重，只优化输入图像 x 的像素值。
    用 L-BFGS（Limited-memory BFGS）二阶优化器，它利用损失曲率信息自适应调整步长，
    比一阶 SGD 收敛更快，但每步需要多次前向传播（line search）。
    """
    # 加载并预处理图像
    style_img = image_loader(style_path)    # [1, 3, 512, 512]
    content_img = image_loader(content_path)  # [1, 3, 512, 512]

    if style_img.size() != content_img.size():
        raise ValueError("风格图和内容图尺寸必须一致！")

    # 构建带损失的 VGG19 模型（包含 ContentLoss 和 StyleLoss 插件）
    model, style_losses, content_losses = get_model_and_losses(cnn, style_img, content_img)

    # 初始化生成图像 x
    if INIT_METHOD.lower() == "noise":
        input_img = torch.rand_like(content_img)  # 随机噪声初始化（白纸开始画）
    else:
        input_img = content_img.clone()            # 内容图初始化（从原图开始改）—— 论文默认

    input_img = input_img.clone().requires_grad_(True)  # 开启梯度追踪，让 x 成为优化目标

    # L-BFGS 优化器：二阶方法，利用历史梯度信息近似 Hessian 矩阵
    # 每步通过 closure() 函数计算损失和梯度（L-BFGS 要求这种写法）
    optimizer = optim.LBFGS([input_img])

    run = [0]  # 用列表包装步数计数器（closure 内部需要修改外部变量）
    while run[0] <= NUM_STEPS:
        def closure():
            """L-BFGS 的 closure：每次 step() 时可能被调用多次（line search）。
            职责：clamp 像素值 → 清零梯度 → 前向传播 → 计算总损失 → 反向传播。
            """
            with torch.no_grad():
                input_img.clamp_(0, 1)  # 将像素值裁剪到 [0,1]，防止越界

            optimizer.zero_grad()
            model(input_img)  # 前向传播：依次经过 VGG 各层，Loss 模块自动记录损失值

            # 累加所有风格层的损失
            style_score = sum(sl.loss for sl in style_losses)
            # 累加所有内容层的损失
            content_score = sum(cl.loss for cl in content_losses)
            # TV 正则（原论文未使用，TV_WEIGHT=0 时跳过）
            tv_score = total_variation_loss(input_img) if TV_WEIGHT > 0 else 0.0

            # 总损失：L = β·L_style + α·L_content + γ·L_TV
            loss = STYLE_WEIGHT * style_score + CONTENT_WEIGHT * content_score
            if TV_WEIGHT > 0:
                loss = loss + TV_WEIGHT * tv_score

            loss.backward()  # 反向传播：计算 loss 对 input_img 的梯度

            run[0] += 1
            if run[0] % LOG_INTERVAL == 0 or run[0] == 1:
                tv_value = tv_score if isinstance(tv_score, float) else tv_score.item()
                print(
                    f"Step {run[0]} | Style {style_score.item():.4f} | "
                    f"Content {content_score.item():.4f} | TV {tv_value:.6f}"
                )
            return loss

        optimizer.step(closure)  # L-BFGS 更新：根据 closure 返回的 loss 和梯度更新 x

    # 最终裁剪像素值到 [0,1]
    with torch.no_grad():
        input_img.clamp_(0, 1)

    # 保存结果：tensor → PIL Image → 保存为 JPG
    image = input_img.detach().cpu().squeeze(0)  # 移除 batch 维度，移到 CPU
    unloader = transforms.ToPILImage()
    image = unloader(image)
    image.save(output_path)


# ======================== 主流程 ========================

# 获取图像列表
content_list, style_list = get_image_lists()
total_pairs = len(content_list) * len(style_list)
pair_index = 0

# 遍历所有 content × style 组合
for content_path in content_list:
    for style_path in style_list:
        pair_index += 1
        output_path = build_output_path(content_path, style_path)

        if SKIP_EXISTING and os.path.exists(output_path):
            print(f"Skip existing: {output_path}")
            continue

        print(f"[{pair_index}/{total_pairs}] {content_path} x {style_path}")
        run_style_transfer(content_path, style_path, output_path)
        print(f"Done! Result saved to {output_path}")

        # 每组完成后清理 GPU 缓存，避免显存碎片化
        if device.type == "cuda":
            torch.cuda.empty_cache()
