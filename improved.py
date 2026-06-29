"""
Neural Style Transfer — Improved Version
=========================================
基于 Gatys et al. (2016) "A Neural Algorithm of Artistic Style" 的改进实现。

改进点：
1. 多尺度渐进优化（coarse-to-fine）—— 从低分辨率逐步提升，提升收敛质量
2. Adam 优化器 + 余弦退火调度 —— 比 LBFGS 每步更快，实用性更强
3. 色彩保留（Luminance-only transfer）—— 仅在亮度通道迁移风格，保留内容色彩
4. 混合精度训练（AMP）—— V100/RTX 系列可提速约 2x
5. TV 平滑正则 —— 减少高频噪声，提升视觉质量
6. 风格插值 —— 支持混合多种风格
7. 灵活的层选择 —— 可选用更多 VGG 层以提升风格表现力
8. tqdm 进度条 + 完善日志

用法：
    python improved.py                          # 运行所有 content×style 组合
    python improved.py --content images/content_cat.jpg --style images/style_starry_night.jpg
"""

import argparse
import copy
import os
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
import torchvision.models as models
import torchvision.transforms as transforms

# tqdm 进度条：未安装时静默降级为无进度条版本，不影响功能
try:
    from tqdm import tqdm as _tqdm

    def tqdm(iterable=None, **kwargs):
        return _tqdm(iterable, **kwargs) if iterable is not None else _tqdm(**kwargs)
except ImportError:
    def tqdm(iterable=None, **kwargs):
        if iterable is not None:
            return iterable
        class _FakeTqdm:
            def __init__(self, **kw): pass
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def update(self, n=1): pass
            def set_postfix(self, **kw): pass
        return _FakeTqdm(**kwargs)

# ======================== 配置 ========================

class Config:
    """集中管理所有超参数。命令行参数会覆盖这里的默认值。"""

    # --- 路径 ---
    CONTENT_PATH = "images/content_cat.jpg"
    STYLE_PATH = "images/style_starry_night.jpg"
    OUTPUT_DIR = "output_improved"
    IMAGE_DIR = "images"
    RUN_ALL_COMBOS = True
    CONTENT_PREFIX = "content_"
    STYLE_PREFIX = "style_"
    ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    SKIP_EXISTING = False

    # --- 图像 ---
    IMAGE_SIZE = 512                # 最终输出尺寸（像素）
    MULTI_SCALE = True              # 【改进1】是否启用多尺度渐进优化
    SCALE_SCHEDULE = [256, 384, 512]  # 【改进1】多尺度分辨率序列：先低后高，逐步精细化
    SCALE_STEPS = [150, 150, 200]   # 【改进1】每个尺度下的迭代步数（总和 = 总步数 500）

    # --- 设备 ---
    USE_GPU = True
    USE_AMP = True                  # 【改进4】混合精度（需要 CUDA + V100/RTX/Ampere 系列）

    # --- 优化器 ---
    OPTIMIZER = "adam"              # "lbfgs"（论文原始）或 "adam"（改进2：更快）
    LR = 1.0 if OPTIMIZER == "lbfgs" else 0.05  # Adam 学习率 0.05；L-BFGS 用 1.0
    NUM_STEPS = 300                 # LBFGS 模式下的总步数（多尺度时自动按 SCALE_STEPS 分配）

    # --- 初始化 ---
    INIT_METHOD = "content"         # "content"=从内容图复制（默认），"noise"=随机噪声

    # --- 损失权重：L_total = α·L_content + β·L_style + γ·L_TV ---
    CONTENT_WEIGHT = 1.0            # α
    STYLE_WEIGHT = 1e6              # β（Gram 矩阵值很小，需要大权重才能平衡）
    TV_WEIGHT = 1e-6                # 【改进5】γ — TV 正则权重（原论文为 0）

    # --- 风格层权重 ---
    STYLE_LAYER_WEIGHTS = {
        "conv1_1": 1.0,   # 低级：边缘、笔触
        "conv2_1": 1.0,
        "conv3_1": 1.0,
        "conv4_1": 1.0,
        "conv5_1": 1.0,   # 高级：色块分布、整体风格
    }

    # --- 色彩保留 ---
    COLOR_PRESERVE = True           # 【改进3】仅在亮度通道迁移风格，保留内容原有色彩

    # --- 风格插值（可选） ---
    STYLE_INTERPOLATION = None      # [(style_path, weight), ...] 如 [("a.jpg",0.5),("b.jpg",0.5)]

    # --- 日志 ---
    LOG_INTERVAL = 50

cfg = Config()


# ======================== 工具函数 ========================

def _ensure_file(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

def _ensure_dir(path):
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Folder not found: {path}")

def list_images(root_dir, prefix):
    """列出 root_dir 下所有以 prefix 开头的图像文件，按文件名排序返回。"""
    _ensure_dir(root_dir)
    items = []
    for name in sorted(os.listdir(root_dir)):
        path = os.path.join(root_dir, name)
        ext = os.path.splitext(name)[1].lower()
        if os.path.isfile(path) and name.startswith(prefix) and ext in cfg.ALLOWED_EXTS:
            items.append(path)
    return items

def get_image_lists():
    """返回 (content_list, style_list)。RUN_ALL_COMBOS=True 时遍历所有组合。"""
    if cfg.RUN_ALL_COMBOS:
        content_list = list_images(cfg.IMAGE_DIR, cfg.CONTENT_PREFIX)
        style_list = list_images(cfg.IMAGE_DIR, cfg.STYLE_PREFIX)
        if not content_list:
            raise FileNotFoundError(f"No content images in {cfg.IMAGE_DIR}")
        if not style_list:
            raise FileNotFoundError(f"No style images in {cfg.IMAGE_DIR}")
    else:
        _ensure_file(cfg.CONTENT_PATH)
        _ensure_file(cfg.STYLE_PATH)
        content_list = [cfg.CONTENT_PATH]
        style_list = [cfg.STYLE_PATH]
    return content_list, style_list

def build_output_path(content_path, style_path):
    """生成输出文件路径：output_improved/improved_{content}__{style}.jpg"""
    content_name = os.path.splitext(os.path.basename(content_path))[0]
    style_name = os.path.splitext(os.path.basename(style_path))[0]
    filename = f"improved_{content_name}__{style_name}.jpg"
    return os.path.join(cfg.OUTPUT_DIR, filename)


# ======================== 【改进3】色彩保留 ========================

def rgb_to_ycbcr(img_tensor):
    """RGB [0,1] → YCbCr 色彩空间转换。

    YCbCr 是一种将亮度和色度分离的色彩空间：
    - Y（Luma）：亮度通道，编码图像的明暗信息 → 用于风格迁移
    - Cb（Blue-difference）：蓝色色度偏移 → 保留内容原有色彩
    - Cr（Red-difference）：红色色度偏移 → 保留内容原有色彩

    使用 ITU-R BT.601 标准系数（与 JPEG/MPEG 一致）。
    输入：[B, 3, H, W] 的 RGB tensor（值域 [0,1]）
    输出：[B, 3, H, W] 的 YCbCr tensor
    """
    # ITU-R BT.601 标准转换公式
    r, g, b = img_tensor[:, 0:1], img_tensor[:, 1:2], img_tensor[:, 2:3]
    y  = 0.299 * r + 0.587 * g + 0.114 * b    # 亮度：按人眼感知加权（绿色最敏感）
    cb = 0.564 * (b - y) + 0.5                 # 蓝色色度偏移（偏移 0.5 使值域居中）
    cr = 0.713 * (r - y) + 0.5                 # 红色色度偏移
    return torch.cat([y, cb, cr], dim=1)

def ycbcr_to_rgb(img_tensor):
    """YCbCr → RGB 逆转换。用于色彩保留的最终还原步骤。
    将迁移后的 Y（亮度）与原始 CbCr（色度）合并，还原为 RGB 图像。
    """
    y, cb, cr = img_tensor[:, 0:1], img_tensor[:, 1:2], img_tensor[:, 2:3]
    r = y + 1.402 * (cr - 0.5)
    g = y - 0.344 * (cb - 0.5) - 0.714 * (cr - 0.5)
    b = y + 1.772 * (cb - 0.5)
    return torch.cat([r, g, b], dim=1)


# ======================== 模型组件 ========================

class Normalization(nn.Module):
    """ImageNet 归一化层：将 [0,1] 输入标准化为 VGG19 期望的分布。"""
    def __init__(self, mean, std):
        super().__init__()
        self.mean = mean.view(-1, 1, 1)  # [3] → [3,1,1]，支持广播
        self.std = std.view(-1, 1, 1)

    def forward(self, img):
        return (img - self.mean) / self.std


def gram_matrix(input_tensor):
    """计算 Gram 矩阵 —— 风格表示的核心。

    G = F · F^T（F 是展平后的特征矩阵）
    Gram 矩阵编码了特征通道间的"共激活"统计，与空间位置无关，
    因此只反映纹理风格（如笔触模式、色彩分布），不反映具体内容（如物体形状）。
    """
    b, c, h, w = input_tensor.size()
    features = input_tensor.view(b * c, h * w)  # 展平空间维度
    G = torch.mm(features, features.t())         # 内积矩阵
    return G.div(b * c * h * w)                  # 归一化


class ContentLoss(nn.Module):
    """内容损失：衡量生成图与内容图在 conv4_2 层特征上的 MSE 差异。
    作为"透明插件"插入 VGG Sequential，前向时原样传递输入，同时记录损失。
    """
    def __init__(self, target, weight=1.0):
        super().__init__()
        self.target = target.detach()  # 目标特征不参与梯度计算
        self.weight = weight

    def forward(self, input_tensor):
        self.loss = nn.functional.mse_loss(input_tensor, self.target) * self.weight
        return input_tensor  # 透明传递


class StyleLoss(nn.Module):
    """风格损失：衡量生成图与风格图在 Gram 矩阵上的 MSE 差异。
    每个风格层（conv1_1~conv5_1）各插入一个 StyleLoss。
    """
    def __init__(self, target_feature, weight=1.0):
        super().__init__()
        self.target = gram_matrix(target_feature).detach()  # 预计算目标 Gram
        self.weight = weight

    def forward(self, input_tensor):
        G = gram_matrix(input_tensor)
        self.loss = nn.functional.mse_loss(G, self.target) * self.weight
        return input_tensor


def total_variation_loss(input_tensor):
    """【改进5】Total Variation 正则 —— 惩罚相邻像素差异，抑制高频噪声。

    TV(x) = Σ|x_{i,j+1} - x_{i,j}| + Σ|x_{i+1,j} - x_{i,j}|
    值越低 → 图像越平滑；在损失函数中加 -γ·TV 鼓励平滑。
    """
    diff_w = torch.abs(input_tensor[:, :, :, :-1] - input_tensor[:, :, :, 1:]).mean()
    diff_h = torch.abs(input_tensor[:, :, :-1, :] - input_tensor[:, :, 1:, :]).mean()
    return diff_w + diff_h


# VGG19 卷积层命名映射（共 16 个卷积层）
CONV_NAME_BY_INDEX = {
    1: "conv1_1", 2: "conv1_2",
    3: "conv2_1", 4: "conv2_2",
    5: "conv3_1", 6: "conv3_2", 7: "conv3_3", 8: "conv3_4",
    9: "conv4_1", 10: "conv4_2", 11: "conv4_3", 12: "conv4_4",
    13: "conv5_1", 14: "conv5_2", 15: "conv5_3", 16: "conv5_4",
}

# 内容层和风格层的选择
content_layers = ["conv4_2"]  # 高层语义特征
style_layers = ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"]  # 多尺度纹理


def build_vgg19_avgpool(device):
    """构建 VGG19 特征提取网络，将 MaxPool 替换为 AvgPool。

    AvgPool 替代 MaxPool 是原论文的重要细节：
    MaxPool 只保留最强响应，丢失空间细节；AvgPool 保留平均值，特征图更平滑，
    生成的图像伪影更少。替换后对 ImageNet 分类精度影响很小，但风格迁移质量显著提升。
    """
    try:
        cnn = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
    except TypeError:
        cnn = models.vgg19(pretrained=True).features

    cnn = cnn.to(device).eval()  # eval 模式：冻结 Dropout/BN

    # 逐层替换 MaxPool → AvgPool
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


def get_model_and_losses(cnn, style_img, content_img, device, norm_mean, norm_std):
    """在 VGG19 中插入 ContentLoss/StyleLoss 模块，构建带损失的前向模型。

    原理：逐层遍历 VGG19，在指定层（conv4_2 等）后插入 Loss 模块。
    Loss 模块是"透明"的——前向时原样传递输入，同时记录损失值供优化器使用。
    最后截断到最后一个 Loss 层，节省计算。

    为什么 deepcopy？每次优化需要重新初始化 Loss 目标（不同内容/风格图）。
    """
    cnn = copy.deepcopy(cnn)
    normalization = Normalization(norm_mean, norm_std).to(device)

    model = nn.Sequential(normalization)
    content_losses = []
    style_losses = []

    conv_counter = 0
    for layer in cnn.children():
        if isinstance(layer, nn.Conv2d):
            conv_counter += 1
            layer_name = CONV_NAME_BY_INDEX.get(conv_counter)
        elif isinstance(layer, nn.ReLU):
            layer = nn.ReLU(inplace=False)  # inplace=False 保证梯度正确计算
            layer_name = f"relu_{conv_counter}"
        elif isinstance(layer, nn.AvgPool2d):
            layer_name = f"pool_{conv_counter}"
        else:
            raise RuntimeError(f"Unrecognized layer: {layer.__class__.__name__}")

        model.add_module(f"{layer_name}_{len(model)}", layer)

        # 在内容层后插入 ContentLoss
        if layer_name in content_layers:
            target = model(content_img).detach()
            content_loss = ContentLoss(target, weight=1.0)
            model.add_module(f"content_loss_{layer_name}", content_loss)
            content_losses.append(content_loss)

        # 在风格层后插入 StyleLoss
        if layer_name in style_layers:
            target_feature = model(style_img).detach()
            weight = cfg.STYLE_LAYER_WEIGHTS.get(layer_name, 1.0)
            style_loss = StyleLoss(target_feature, weight=weight)
            model.add_module(f"style_loss_{layer_name}", style_loss)
            style_losses.append(style_loss)

    # 截断到最后一个 Loss 层（后面的层不需要，节省显存）
    for i in range(len(model) - 1, -1, -1):
        if isinstance(model[i], (ContentLoss, StyleLoss)):
            model = model[: i + 1]
            break

    return model, style_losses, content_losses


def load_and_preprocess(path, size, device):
    """加载图像 → Resize → CenterCrop → ToTensor → 放到设备上。返回 [1,3,H,W] tensor。"""
    loader = transforms.Compose([
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
    ])
    image = Image.open(path).convert("RGB")
    image = loader(image).unsqueeze(0)
    return image.to(device, torch.float)


# ======================== 【改进6】风格插值 ========================

def get_style_target(style_paths_weights, model, device):
    """对多个风格图像做加权混合，生成混合风格目标。

    支持两种混合方式：
    1. 像素空间混合（当前实现）：直接对风格图像素加权平均
    2. Gram 空间混合（更精确）：分别计算 Gram 矩阵后加权平均

    像素空间混合更简单，效果已经不错；Gram 空间混合理论上更合理，
    因为 Gram 矩阵才是风格的真实表示。

    Args:
        style_paths_weights: [(path, weight), ...] 风格图路径和权重列表
    Returns:
        (blended_style_img, None)
    """
    if len(style_paths_weights) == 1:
        path, _ = style_paths_weights[0]
        return load_and_preprocess(path, cfg.IMAGE_SIZE, device), None

    # 像素空间加权混合
    total_w = sum(w for _, w in style_paths_weights)
    blended = None
    for path, w in style_paths_weights:
        img = load_and_preprocess(path, cfg.IMAGE_SIZE, device)
        if blended is None:
            blended = img * (w / total_w)
        else:
            blended += img * (w / total_w)
    return blended, None


# ======================== 核心：风格迁移 ========================

def run_style_transfer(content_path, style_path, output_path, device,
                       norm_mean, norm_std, cnn, scaler):
    """执行单组风格迁移（支持多尺度和混合精度）。

    流程：
    1. 加载内容图和风格图
    2. 色彩保留预处理（RGB→YCbCr，只用 Y 通道计算损失）
    3. 多尺度循环：256→384→512，每阶段用上阶段结果初始化
    4. 每阶段：构建损失模型 → Adam/L-BFGS 优化 → 上采样到下一尺度
    5. 色彩还原后处理（优化后的 Y + 原始 CbCr → RGB）
    6. 保存结果图
    """
    start_time = time.time()

    # --- 确定多尺度调度 ---
    # 多尺度仅在 Adam 模式下启用（L-BFGS 每步开销大，多尺度反而更慢）
    if cfg.MULTI_SCALE and cfg.OPTIMIZER == "adam":
        scales = cfg.SCALE_SCHEDULE     # [256, 384, 512]
        steps_per_scale = cfg.SCALE_STEPS  # [150, 150, 200]
    else:
        scales = [cfg.IMAGE_SIZE]       # 单尺度：直接用目标分辨率
        steps_per_scale = [cfg.NUM_STEPS]

    # --- 加载内容图 ---
    content_img_full = load_and_preprocess(content_path, cfg.IMAGE_SIZE, device)

    # --- 加载风格图（支持风格插值） ---
    if cfg.STYLE_INTERPOLATION is not None:
        style_img_full, _ = get_style_target(cfg.STYLE_INTERPOLATION, None, device)
    else:
        style_img_full = load_and_preprocess(style_path, cfg.IMAGE_SIZE, device)

    # --- 【改进3】色彩保留预处理 ---
    # 核心思路：转到 YCbCr 空间，只用 Y（亮度）通道计算内容/风格损失
    # 这样风格迁移只改变明暗和纹理，不改变颜色
    content_ycbcr = None
    if cfg.COLOR_PRESERVE:
        content_ycbcr = rgb_to_ycbcr(content_img_full)         # 保存原始 YCbCr（后处理需要 CbCr）
        content_for_loss = content_ycbcr[:, 0:1].repeat(1, 3, 1, 1)  # Y→伪RGB（复制3通道，适配VGG输入）
        style_ycbcr = rgb_to_ycbcr(style_img_full)
        style_for_loss = style_ycbcr[:, 0:1].repeat(1, 3, 1, 1)
    else:
        content_for_loss = content_img_full
        style_for_loss = style_img_full

    # --- 初始化生成图像 ---
    if cfg.INIT_METHOD.lower() == "noise":
        current_img = torch.rand_like(content_img_full)
    else:
        current_img = content_img_full.clone()  # 从内容图初始化（默认）

    total_steps = sum(steps_per_scale)
    global_step = 0

    # --- 【改进1】逐尺度优化循环 ---
    # 策略：256px 快速形成全局构图 → 384px 补充中等细节 → 512px 精细调整
    # 每个尺度用上一尺度的结果上采样初始化，避免从头优化
    for scale_idx, (scale_size, num_steps) in enumerate(zip(scales, steps_per_scale)):

        # 将所有图像缩放到当前尺度
        if scale_size != cfg.IMAGE_SIZE:
            resize_fn = transforms.Resize(scale_size)
            crop_fn = transforms.CenterCrop(scale_size)
            c_in = crop_fn(resize_fn(content_for_loss))  # 缩放内容图
            s_in = crop_fn(resize_fn(style_for_loss))    # 缩放风格图
            cur = crop_fn(resize_fn(current_img))        # 缩放当前生成图
            current_img = cur.detach().clone()
        else:
            c_in = content_for_loss
            s_in = style_for_loss

        # 为当前尺度构建损失模型（每个尺度独立构建，因为特征图尺寸不同）
        model, style_losses, content_losses = get_model_and_losses(
            cnn, s_in, c_in, device, norm_mean, norm_std
        )

        # 克隆当前图像作为优化变量（需要梯度）
        input_img = current_img.clone().requires_grad_(True)

        # --- 选择优化器 ---
        if cfg.OPTIMIZER == "lbfgs":
            # L-BFGS：二阶方法，收敛步数少但每步慢（需要 line search）
            optimizer = optim.LBFGS([input_img])
        else:
            # 【改进2】Adam + 余弦退火
            # Adam：一阶自适应学习率，每步只需一次前向+反向，速度快
            # CosineAnnealingLR：学习率从 lr 按余弦曲线衰减到 0，后期精细调整
            optimizer = optim.Adam([input_img], lr=cfg.LR)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_steps)

        pbar = tqdm(total=num_steps, desc=f"Scale {scale_size}px", unit="step")

        if cfg.OPTIMIZER == "lbfgs":
            # --- L-BFGS 优化循环 ---
            # L-BFGS 的 step() 需要传入 closure 函数，closure 会被多次调用（line search）
            run = [0]
            while run[0] < num_steps:
                def closure():
                    with torch.no_grad():
                        input_img.clamp_(0, 1)  # 裁剪像素到 [0,1]
                    optimizer.zero_grad()
                    model(input_img)  # 前向传播，Loss 模块自动记录损失

                    style_score = sum(sl.loss for sl in style_losses)
                    content_score = sum(cl.loss for cl in content_losses)
                    tv_score = total_variation_loss(input_img) if cfg.TV_WEIGHT > 0 else 0.0

                    loss = cfg.STYLE_WEIGHT * style_score + cfg.CONTENT_WEIGHT * content_score
                    if cfg.TV_WEIGHT > 0:
                        loss = loss + cfg.TV_WEIGHT * tv_score

                    loss.backward()
                    run[0] += 1
                    global_step += 1

                    if run[0] % cfg.LOG_INTERVAL == 0 or run[0] == 1:
                        tv_value = tv_score if isinstance(tv_score, float) else tv_score.item()
                        pbar.set_postfix(
                            Style=f"{style_score.item():.2f}",
                            Content=f"{content_score.item():.2f}",
                            TV=f"{tv_value:.4f}",
                        )
                    pbar.update(1)
                    return loss

                optimizer.step(closure)
        else:
            # --- 【改进2+4】Adam + AMP 优化循环 ---
            for step in range(num_steps):
                with torch.no_grad():
                    input_img.clamp_(0, 1)

                optimizer.zero_grad()

                # 【改进4】AMP 混合精度分支
                # torch.autocast 自动将前向传播中的运算切换为 FP16（V100/RTX 原生支持）
                # GradScaler 将 loss 放大后再反向传播，防止 FP16 梯度下溢为 0
                # 更新权重前再缩放回来，保证数值稳定
                if cfg.USE_AMP and device.type == "cuda":
                    try:
                        autocast_ctx = torch.autocast(device_type="cuda")
                    except TypeError:
                        autocast_ctx = torch.cuda.amp.autocast()  # 兼容旧版 PyTorch
                    with autocast_ctx:
                        model(input_img)
                        style_score = sum(sl.loss for sl in style_losses)
                        content_score = sum(cl.loss for cl in content_losses)
                        tv_score = total_variation_loss(input_img) if cfg.TV_WEIGHT > 0 else 0.0
                        loss = cfg.STYLE_WEIGHT * style_score + cfg.CONTENT_WEIGHT * content_score
                        if cfg.TV_WEIGHT > 0:
                            loss = loss + cfg.TV_WEIGHT * tv_score
                    scaler.scale(loss).backward()   # 放大 loss → FP16 梯度不会下溢
                    scaler.step(optimizer)           # 缩放回来后更新权重
                    scaler.update()                  # 调整缩放因子（动态适应）
                else:
                    # 标准 FP32 分支（CPU 或关闭 AMP 时使用）
                    model(input_img)
                    style_score = sum(sl.loss for sl in style_losses)
                    content_score = sum(cl.loss for cl in content_losses)
                    tv_score = total_variation_loss(input_img) if cfg.TV_WEIGHT > 0 else 0.0
                    loss = cfg.STYLE_WEIGHT * style_score + cfg.CONTENT_WEIGHT * content_score
                    if cfg.TV_WEIGHT > 0:
                        loss = loss + cfg.TV_WEIGHT * tv_score
                    loss.backward()
                    optimizer.step()

                # 【改进2】余弦退火：学习率按余弦曲线从 lr 衰减到 0
                scheduler.step()
                global_step += 1

                if (step + 1) % cfg.LOG_INTERVAL == 0 or step == 0:
                    tv_value = tv_score if isinstance(tv_score, float) else tv_score.item()
                    pbar.set_postfix(
                        Style=f"{style_score.item():.2f}",
                        Content=f"{content_score.item():.2f}",
                        TV=f"{tv_value:.4f}",
                        LR=f"{scheduler.get_last_lr()[0]:.4f}",
                    )
                pbar.update(1)

        pbar.close()

        # --- 为下一尺度准备：上采样回原始尺寸 ---
        if scale_size != cfg.IMAGE_SIZE:
            with torch.no_grad():
                input_img.clamp_(0, 1)
            up = transforms.Resize(cfg.IMAGE_SIZE)
            current_img = up(input_img).detach().clone()
        else:
            current_img = input_img.detach().clone()

        # 释放当前尺度的模型和优化器，释放 GPU 显存
        del model, style_losses, content_losses, optimizer, input_img
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # --- 【改进3】后处理：色彩还原 ---
    # 将优化后的 Y（亮度）与原始内容的 CbCr（色度）合并
    # 这样风格纹理体现在亮度变化上，而颜色保持内容图原有色彩
    with torch.no_grad():
        current_img.clamp_(0, 1)

    if cfg.COLOR_PRESERVE and content_ycbcr is not None:
        output_y = rgb_to_ycbcr(current_img)[:, 0:1]  # 从优化结果提取 Y（含风格纹理）
        output_cbcr = content_ycbcr[:, 1:3]           # 从原始内容取 CbCr（保留原色）
        result = ycbcr_to_rgb(torch.cat([output_y, output_cbcr], dim=1))
        result.clamp_(0, 1)
    else:
        result = current_img

    # --- 保存结果图 ---
    image = result.detach().cpu().squeeze(0)
    unloader = transforms.ToPILImage()
    image = unloader(image)
    image.save(output_path)

    elapsed = time.time() - start_time
    print(f"  ✅ Saved: {output_path}  (elapsed: {elapsed:.1f}s)")


# ======================== 主流程 ========================

def main():
    # --- 命令行参数解析 ---
    parser = argparse.ArgumentParser(description="Improved Neural Style Transfer")
    parser.add_argument("--content", type=str, default=None, help="Content image path")
    parser.add_argument("--style", type=str, default=None, help="Style image path")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--size", type=int, default=None, help="Output image size")
    parser.add_argument("--no-multiscale", action="store_true", help="Disable multi-scale")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    parser.add_argument("--no-color-preserve", action="store_true", help="Disable color preservation")
    parser.add_argument("--optimizer", type=str, choices=["adam", "lbfgs"], default=None)
    parser.add_argument("--steps", type=int, default=None, help="Total optimization steps")
    parser.add_argument("--tv-weight", type=float, default=None, help="TV regularization weight")
    args = parser.parse_args()

    # 用命令行参数覆盖 Config 默认值
    if args.content:
        cfg.CONTENT_PATH = args.content
        cfg.RUN_ALL_COMBOS = False
    if args.style:
        cfg.STYLE_PATH = args.style
        cfg.RUN_ALL_COMBOS = False
    if args.output_dir:
        cfg.OUTPUT_DIR = args.output_dir
    if args.size:
        cfg.IMAGE_SIZE = args.size
    if args.no_multiscale:
        cfg.MULTI_SCALE = False
    if args.no_amp:
        cfg.USE_AMP = False
    if args.no_color_preserve:
        cfg.COLOR_PRESERVE = False
    if args.optimizer:
        cfg.OPTIMIZER = args.optimizer
        cfg.LR = 1.0 if cfg.OPTIMIZER == "lbfgs" else 0.05
    if args.steps:
        cfg.NUM_STEPS = args.steps
    if args.tv_weight is not None:
        cfg.TV_WEIGHT = args.tv_weight

    # --- 设备选择 ---
    device = torch.device("cuda" if (torch.cuda.is_available() and cfg.USE_GPU) else "cpu")
    print(f"Using device: {device}")
    if device.type == "cpu":
        cfg.USE_AMP = False                     # CPU 不支持 AMP
        cfg.IMAGE_SIZE = min(cfg.IMAGE_SIZE, 256)  # CPU 降级到 256px

    # --- 【改进4】AMP GradScaler 初始化 ---
    # GradScaler 用于混合精度训练：放大 loss 防止 FP16 梯度下溢
    scaler = None
    if cfg.USE_AMP and device.type == "cuda":
        try:
            scaler = torch.amp.GradScaler("cuda")      # PyTorch ≥ 2.0
        except (TypeError, AttributeError):
            scaler = torch.cuda.amp.GradScaler()       # PyTorch 1.x 兼容

    # --- 加速设置 ---
    torch.backends.cudnn.benchmark = True  # cuDNN 自动选择最优卷积算法

    # --- ImageNet 归一化参数（VGG19 训练时使用的均值/标准差） ---
    norm_mean = torch.tensor([0.485, 0.456, 0.406]).to(device)
    norm_std = torch.tensor([0.229, 0.224, 0.225]).to(device)

    # --- 构建 VGG19 特征提取网络（只构建一次） ---
    print("Building VGG19 model...")
    cnn = build_vgg19_avgpool(device)
    print("VGG19 ready.")

    # --- 创建输出目录 ---
    if not os.path.exists(cfg.OUTPUT_DIR):
        os.makedirs(cfg.OUTPUT_DIR)

    # --- 获取图像列表 ---
    content_list, style_list = get_image_lists()
    total_pairs = len(content_list) * len(style_list)
    pair_index = 0

    # --- 打印运行配置 ---
    print(f"\n{'='*60}")
    print(f"  Improved Neural Style Transfer")
    print(f"  Content images : {len(content_list)}")
    print(f"  Style images   : {len(style_list)}")
    print(f"  Total pairs    : {total_pairs}")
    print(f"  Image size     : {cfg.IMAGE_SIZE}px")
    print(f"  Optimizer      : {cfg.OPTIMIZER.upper()}")
    print(f"  Multi-scale    : {cfg.MULTI_SCALE}")
    print(f"  AMP            : {cfg.USE_AMP and device.type == 'cuda'}")
    print(f"  Color preserve : {cfg.COLOR_PRESERVE}")
    print(f"  TV weight      : {cfg.TV_WEIGHT}")
    print(f"  Output dir     : {cfg.OUTPUT_DIR}")
    print(f"{'='*60}\n")

    # --- 遍历所有 content × style 组合 ---
    for content_path in content_list:
        for style_path in style_list:
            pair_index += 1
            output_path = build_output_path(content_path, style_path)

            if cfg.SKIP_EXISTING and os.path.exists(output_path):
                print(f"[{pair_index}/{total_pairs}] ⏭ Skip: {output_path}")
                continue

            print(f"[{pair_index}/{total_pairs}] 🎨 {os.path.basename(content_path)} × {os.path.basename(style_path)}")
            run_style_transfer(
                content_path, style_path, output_path,
                device, norm_mean, norm_std, cnn, scaler
            )

            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"\n✅ All done! Results saved to '{cfg.OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()
