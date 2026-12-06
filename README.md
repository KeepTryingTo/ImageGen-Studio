# 图像生成自动训练和推理框架

面向 **GAN / 生成模型图像生成** 的全流程 Web 框架：训练、推理、ONNX 部署、测试四种工作流，
覆盖 `Pytorch-GAN`、`Text2Image` 与 `diffusion` 目录下 **38 种算法**；Diffusion 已支持训练、
采样推理以及加噪 / 去噪逐帧演变可视化。
工程结构参考 `CrowdCounting-framework-PyTorch/Codes`（模块化 core / routers / services / nets /
static，任务管理、上传下载、预处理、可视化、系统状态、代理、评价指标、学习版图、个人主页）。

![1796558724255](image/README/1796558724255.png)

## 界面组织：任务分类 × 工作模式

与参考框架「具体领域（密度图 / 点预测）→ 训练/推理/部署/测试」一致，
本框架把四个模式收进「图像生成（GAN）」主页面，不再是顶层平级模块：

```
图像生成（GAN）
├── 具体任务
│   ├── 无条件生成      FC-GAN / DCGAN / WGAN-GP / WGAN-div / SoftmaxGAN / ProGAN / StyleGAN
│   ├── 有条件生成      CGAN-FC / CGAN-CNN
│   ├── 重构            AE / DAE / Dropout-AE / VAE / AAE
│   ├── 风格迁移·图像翻译  Pix2Pix / CycleGAN / DualGAN / DiscoGAN
│   ├── 双域耦合生成    CoGAN
│   ├── 多域风格迁移    StarGAN / StarGANv2
│   ├── 文本生成图像    AttnGAN / MirrorGAN / DF-GAN / StackGAN / StackGAN-v2 / HDGAN / GALIP / RATLIP
│   ├── Diffusion 扩散  DDPM / DDIM / ADM / FastDPM / LDM / Stable Diffusion / SDXL / ControlNet
│   └── 超分辨率        SRGAN
└── 工作模式            训练 / 推理 / 部署（ONNX）/ 测试
```

切换具体任务后，算法下拉、数据集类型、推理模式、测试数据集与权重列表都会
自动收敛到该分类；其余模块（上传和下载数据、数据读取预处理、可视化、系统状态、
代理设置、评价指标、学习版图、个人主页）仍是独立顶层模块。

### 界面主题

页面右上角可选择主题：**白色（默认） / 深色 / 护眼米色 / 深蓝**。
选择结果保存在浏览器 `localStorage`，刷新后保持；深色/深蓝使用 `color-scheme: dark`
适配原生控件。指标 SVG 可视化在深色主题下保留白色绘图区，保证公式与曲线可读。

### 断点续训与预训练初始化

- **暂停/失败/服务重启后继续**：任务历史中 `已暂停` / `失败` 任务若存在完整的
  `*_last.pth` 组合，会出现「继续训练」按钮。续训沿用原目录、原参数、已完成的
  epoch 与 `metrics.csv`，从下一个 epoch 接着写；不会新建重复目录。
- **显存不足（OOM）**：续训时可输入更小的 Batch Size；也可以新建任务，在
  「初始权重」中选择上次的 `*_gen_best.pth` 继续微调。
- **续训要求**：首次训练开始时会先保存 epoch 0 checkpoint，因此即使第一个 epoch
  被暂停/OOM 也可以继续（从第 1 轮重新开始该轮）；已完成的任务不允许续训
  （请用「初始权重」新建任务）。
- **预训练/训练产物初始化**：训练页「初始权重（仅生成器/解码器）」可直接选择
  历史训练产物，或点「上传预训练权重」上传 `.pth/.pt/.ckpt` 后开始训练。
  该方式只加载生成器/解码器，不恢复优化器与 epoch。

### 训练排队

训练任务严格串行（FIFO）：同一时间只运行一个，后续任务按提交顺序排队。
训练控制区会显示「运行中 / 排队 #1、#2 …」，任务历史的状态也会带排队位置；
`GET /api/gan/train/tasks` 额外返回 `queue.running` 与 `queue.queued` 快照。
测试、预处理等辅助任务走独立小并发槽，不占用训练队列。

## 功能总览

| 模块                 | 能力                                                                                                                                                                                                                            |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 图像生成 · 训练     | 9 类任务（无条件 / 条件 / 重构 / 图像翻译 / 双域耦合 / 多域 / 文生图 / Diffusion / 超分）统一训练入口；**训练任务 FIFO 排队**、随机种子、水平翻转增强、学习率调度器、实时曲线、运行时长与剩余时间估算、采样画廊、断点续训 |
| 图像生成 · 推理     | 采样 / 重构 / 图像翻译 / 超分 / 文本生成图像 / Diffusion 采样；单图或文件夹（前 5 张）推理；保存路径；PNG / ZIP 下载；条件类别控制；潜在空间插值                                                                                |
| 图像生成 · 部署     | 生成器导出 ONNX、onnxruntime 校验、部署代码片段、在线推理                                                                                                                                                                       |
| 图像生成 · 测试     | PSNR / SSIM / MSE；生成模型可选 FID / Inception Score                                                                                                                                                                           |
| 图像生成 · 扩散演变 | **加噪过程**与**去噪过程**逐帧可视化（DDPM / DDIM / ADM / FastDPM / LDM / Stable Diffusion / SDXL / ControlNet）                                                                                                    |
| 上传和下载数据       | zip 数据集 / 权重上传、权重列表前 5 项滚动查看与下载、逐级目录树、数据集打包下载、删除                                                                                                                                          |
| 数据读取预处理       | 尺寸/灰度/格式转换、左右拼接拆分 A/B、HR/LR 构建、训练验证划分                                                                                                                                                                  |
| 可视化               | 单图 / 文件夹（前 5 张）可视化、保存路径、PNG / ZIP 下载、数据集缩略图、训练采样回看、损失曲线、潜在空间插值                                                                                                                    |
| 系统状态             | CPU / 内存 / 磁盘 / GPU / 版本、后台日志、CUDA 缓存清理                                                                                                                                                                         |
| 代理设置             | proxy.json 持久化、环境变量应用、连通性测试                                                                                                                                                                                     |
| 评价指标             | 交互式指标卡片：公式、SVG 可视化、滑块演示、实时读数、速查表（PSNR/SSIM/MSE/FID/IS、D/G、重构/循环损失）                                                                                                                        |
| 学习版图             | 7 阶段学习路径（完整覆盖 38 种算法）、算法目录（family / kind / 说明），以及作者 CSDN / 哔哩哔哩中 15 条图像生成相关博客与视频                                                                                                  |
| 个人主页             | 作者平台入口：CSDN / 哔哩哔哩 / GitHub / 抖音，以及项目与参考信息                                                                                                                                                               |

## 算法清单（38 种）

| 算法             | family           | 类型         | 参考代码                              | 默认数据/尺寸   |
| ---------------- | ---------------- | ------------ | ------------------------------------- | --------------- |
| FC-GAN           | adv_fc           | 无条件       | GANCode                               | MNIST 28×28    |
| DCGAN            | adv_conv         | 无条件       | DCGAN                                 | 64×64 彩色     |
| WGAN-GP          | wgangp           | 无条件       | WGANGPCode（梯度惩罚）                | 64×64 彩色     |
| CGAN-FC          | cgan_fc          | 条件         | fc-CGANCode                           | MNIST 28×28    |
| CGAN-CNN         | cgan_cnn         | 条件         | cnn-CGANCode                          | 32×32          |
| AutoEncoder      | ae               | 重构         | AutoEncoder                           | MNIST 28×28    |
| Denoising AE     | ae               | 重构         | Denoising_AutoEncoder                 | MNIST 28×28    |
| Dropout AE       | ae               | 重构         | Dropout_AutoEncoder                   | MNIST 28×28    |
| VAE              | vae              | 重构/采样    | VAE_AutoEncoder                       | MNIST 28×28    |
| AAE              | aae              | 重构/采样    | Adversarial_AutoEncoder               | MNIST 28×28    |
| Pix2Pix          | pix2pix          | 成对翻译     | pix2pix                               | 128×128 彩色   |
| CycleGAN         | cyclegan         | 无配对翻译   | Code（ResNet Generator + PatchGAN）   | 128×128 彩色   |
| SRGAN            | srgan            | 超分         | SRGAN                                 | 96×96 HR，4×  |
| ProGAN           | progan           | 渐进生成     | ProGAN                                | 64×64 彩色     |
| StyleGAN         | stylegan         | 风格生成     | StyleGAN                              | 64×64 彩色     |
| WGAN-div         | wgan_div         | 无条件       | implementations/wgan_div              | 28×28          |
| SoftmaxGAN       | softmax_gan      | 无条件       | implementations/softmax_gan           | 28×28          |
| CoGAN            | cogan            | 双域耦合     | implementations/cogan                 | 32×32 双域     |
| DualGAN          | dualgan          | 无配对翻译   | implementations/dualgan               | 128×128 彩色   |
| DiscoGAN         | discogan         | 双向翻译     | implementations/discogan              | 64×64 彩色     |
| StarGAN          | stargan          | 多域迁移     | implementations/stargan               | 64×64 + 类别   |
| StarGANv2        | starganv2        | 多域风格迁移 | implementations/starganv2             | 64×64 + 类别   |
| AttnGAN          | attngan          | 文生图       | Text2Image/Attn-GAN                   | 文本 + 128×128 |
| MirrorGAN        | mirrorgan        | 文生图       | Text2Image/MirrorGAN                  | 文本 + 128×128 |
| DF-GAN           | dfgan            | 文生图       | Text2Image/DF-GAN                     | 文本 + 64×64   |
| StackGAN         | stackgan         | 文生图       | Text2Image/StackGAN                   | 文本 + 128×128 |
| StackGAN-v2      | stackgan_v2      | 文生图       | Text2Image/StackGAN-v2                | 文本 + 128×128 |
| HDGAN            | hdgan            | 文生图       | Text2Image/HDGAN                      | 文本 + 128×128 |
| GALIP            | galip            | 文生图       | Text2Image/GALIP                      | 文本 + 64×64   |
| RATLIP           | ratlip           | 文生图       | Text2Image/RATLIP                     | 文本 + 64×64   |
| DDPM             | ddpm             | 扩散生成     | diffusion/denoising-diffusion-pytorch | 64×64          |
| DDIM             | ddim             | 扩散采样     | diffusion/ddim                        | 64×64          |
| ADM              | adm              | 扩散生成     | diffusion/improved-diffusion          | 64×64          |
| FastDPM          | fastdpm          | 少步扩散     | diffusion/FastDPM_pytorch             | 64×64          |
| LDM              | ldm              | 潜空间扩散   | diffusion/latent-diffusion            | 64×64          |
| Stable Diffusion | stable_diffusion | 文本扩散     | diffusion/stable-diffusion            | 文本 + 64×64   |
| SDXL             | sdxl             | 文本扩散     | diffusion/generative-models           | 文本 + 64×64   |
| ControlNet       | controlnet       | 控制扩散     | diffusion/ControlNet                  | 64×64 + 控制图 |

说明：

- ProGAN / StyleGAN 为参考实现的动态因子版本，支持 4→8→…→目标分辨率的渐进训练；
  默认参数面向小显存，`prog_channels / w_dim` 可在界面调整。
- SRGAN 感知损失可选（默认关闭）；开启需要 torchvision VGG19 预训练权重（联网下载）。
- FID / Inception Score 需要 torchvision Inception-V3 权重，默认关闭，可在测试页勾选。
- `Pytorch-GAN/github` 是 DCGAN 的另一份实现，未重复注册；`PyTorch-VAE` 子项目中的
  20+ VAE 变体未逐一单独注册（VAE 基线已覆盖），可按 `nets/zoo.py` 的扩展方式接入。
- `Pytorch-GAN/Code` 为 CycleGAN（ResNet 生成器 + PatchGAN 判别器），已注册为 `cyclegan`。

## 快速开始

```bat
:: Windows：与 CrowdCounting-framework-PyTorch 相同的启动方式
:: 交互式发现/选择 Python 环境 → 检查依赖 → 启动服务（默认端口 8070）
run.bat

:: 仅检查依赖
run.bat --check

:: 非交互直接启动（指定解释器）
D:\conda3\anaconda3\envs\py310\python.exe main.py --port 8070
```

`run.bat` 只负责找到 bootstrap Python，随后调用 `launcher.py`；launcher 完成环境菜单、
依赖检查、安装提示、端口占用处理与服务启停（`r` 重启 / `e` 换环境 / `q` 退出），
控制台日志写入 `logs/server_console.log`。与本项目唯一不同之处是 launcher 启动的应用入口
为 `main.py`（参考项目同为 `main.py`）。浏览器访问 [http://127.0.0.1:8070](http://127.0.0.1:8070)。
`run_python.txt` 可指定固定解释器（推荐）。

安装依赖：

```bat
python -m pip install -r requirements.txt
```

`torchvision` 首次下载 MNIST / CIFAR-10 需要网络；离线场景请使用自定义图片文件夹并上传 zip。
代理可在「代理设置」页配置，保存后立即应用到后端请求。

## 数据集格式

| dataset                 | 结构                                                                                                | 适用算法                                                                                                 |
| ----------------------- | --------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `mnist` / `cifar10` | 自动下载到 `data/`                                                                                | 无条件 / 条件 / AE 族 / StarGAN / StarGANv2 / Diffusion                                                  |
| `folder`              | 任意层级图片目录（递归读取；含类别子目录或 `labels.csv` 时自动识别条件标签）                      | 无条件 / 条件 / AE 族 / StarGAN / StarGANv2 / Diffusion                                                  |
| `paired`              | 单图左右拼接，或 `root/A`、`root/B`                                                             | Pix2Pix / DualGAN / DiscoGAN / CoGAN                                                                     |
| `cycle`               | `root/A`、`root/B`（或 trainA/trainB；也可填 B 域目录）                                         | CycleGAN / DualGAN / DiscoGAN / CoGAN                                                                    |
| `sr`                  | `root/HR`（可选 `root/LR`），或仅 HR 目录在线下采样                                             | SRGAN                                                                                                    |
| `text2img`            | `root/captions.csv`（两列 `filename,text`）+ 图片；或 `captions.txt`（`filename<TAB>text`） | AttnGAN / MirrorGAN / DF-GAN / StackGAN / StackGAN-v2 / HDGAN / GALIP / RATLIP / Stable Diffusion / SDXL |

多域迁移（StarGAN / StarGANv2）需要带类别标签的数据集：内置分类数据集，
或 `folder` 下的类别子目录 / `labels.csv(filename,label)`；代码当前不支持文本 caption 条件。

内置数据集（自动下载到 `data/`，需网络/代理）：
`mnist`、`fashionmnist`、`kmnist`、`qmnist`、`emnist`、`cifar10`、
`cifar100`、`svhn`、`stl10`、`usps`、`flowers102`、`oxfordiiitpet`、
`caltech101`、`dtd`。可在「上传和下载数据 → 常用内置数据集」浏览目录、
预览样本或删除本地缓存（删除后下次使用会重新下载）。

### 自定义数据集统一结构

图像生成的自定义数据集建议按任务采用以下目录（`folder` 数据集会自动识别）：

```
# 无条件生成
dataset/
  images/
    xxx.png

# 有条件生成（推荐，类别名即类标签）
dataset/
  images/
    cat/
      0001.png
    dog/
      0001.png

# 有条件生成的另一种形式
dataset/
  images/
    0001.png
    0002.png
  labels.csv          # 表头 filename,label；label 可为类别名或序号
```

- 条件 GAN 会自动读取类别子目录 / `labels.csv`，类别数无需手填；
- 无条件生成不需要标签，图片放在任意层级均可（建议 `images/`）；
- 图像翻译：`A/` + `B/`（或 `trainA/` + `trainB/`）；超分：`HR/`（可选 `LR/`）；
- MNIST / CIFAR-10 由框架自动归一化（idx/pickle → 图像张量 + 类别），无需手动转换；
- 「上传和下载数据」页可直接浏览内置数据集目录、预览样本，并用「数据集格式检测」
  查看任务类型、类别、统一格式是否符合要求（支持内置与上传数据集）。

预处理页可以把「左右拼接」的成对图拆成 A/B，也可以从 HR 目录批量构建 HR/LR 对，
并统一尺寸、灰度、格式或划分 train/val。

## 训练产物

默认运行目录名为 `<算法>_<数据集/目录名>`，例如 `dcgan_cifar10`、`gan_my_images`。
同名目录已存在时自动追加时间后缀（`_YYYYmmdd_HHMMSS`，同一秒再冲突则 `_1`、`_2`），
不会覆盖已有训练；也可以手动填写运行名称。

每次训练写入 `runs/gan_train/<run_name>/`：

| 文件                                                           | 说明                                              |
| -------------------------------------------------------------- | ------------------------------------------------- |
| `<algo>_gen_best.pth` / `_gen_last.pth`                    | 生成器（或解码器）最优 / 最新权重                 |
| `<algo>_dis_best.pth` / `_dis_last.pth`                    | 判别器（或 latent critic）                        |
| `<algo>_enc_best.pth` / `_enc_last.pth`                    | AE / VAE / AAE 编码器                             |
| `<algo>_text_best.pth` / `_text_last.pth`                  | 文生图 / Stable Diffusion / SDXL 文本编码器       |
| `<algo>_vae_best.pth` / `_vae_last.pth`                    | LDM / Stable Diffusion / SDXL 的 VAE              |
| `<algo>_gen_ba_*.pth` / `_dis_a_*.pth` / `_dis_b_*.pth`  | CycleGAN / DualGAN / DiscoGAN 双生成器 / 双判别器 |
| `metrics.csv`                                                | 逐 epoch 指标                                     |
| `loss_curves.png`                                            | 损失曲线（D/G、重构、内容、循环等）               |
| `samples/epoch_XXXX.png` / `samples/latest.png`            | 采样 / 重构 / 翻译预览                            |
| `params.json` / `task_state.json` / `live_progress.json` | 参数、终态、实时进度                              |

checkpoint 内含 `config`（算法、latent、分辨率、通道、scale 等），推理/部署无需手动填写结构。

推理、部署、测试页均提供「算法」选择：

- 选择训练产物时，会按文件名（如 `dcgan_gen_best.pth`）自动识别算法；
- 上传纯 `state_dict` 权重时，请手动选择训练该权重所用的算法；后端会从权重形状
  推断 latent / 分辨率 / 通道，再按所选算法构建生成器；
- 选错算法会返回结构不匹配的明确错误。
- Diffusion 训练产物同样包含 `config`（T、schedule、sample_steps、latent_ch 等），
  LDM / Stable Diffusion / SDXL 会额外保存 VAE 与文本编码器权重。

## ONNX 部署

在「部署」页选择生成器权重：

- 无条件 / AE / VAE / AAE / CoGAN / ProGAN / StyleGAN：输入 `z`；
- 条件 GAN（CGAN-FC / CGAN-CNN）：输入 `z` + `labels`；
- StarGAN / StarGANv2：输入 `input` + `labels`；
- 文生图（AttnGAN / MirrorGAN / DF-GAN / StackGAN / StackGAN-v2 / HDGAN / GALIP / RATLIP）：
  输入 `tokens` + `lengths` + `z`，需要同目录下的文本编码器权重；
- Pix2Pix / CycleGAN / SRGAN：输入 `input`；
- CycleGAN / DualGAN / DiscoGAN 可分别导出 `G_AB` / `G_BA`；
- Diffusion 模型需要多步迭代采样，暂不支持直接导出单张 ONNX，请在推理页或
  「Diffusion 加噪 / 去噪演变」中运行。

导出目录 `runs/onnx/<name>/` 包含 `model.onnx`、`meta.json`、`deploy_snippet.py`。
onnxruntime 可用时自动校验输出形状；部署片段示例：

```python
import numpy as np
import onnxruntime as ort
z = np.random.randn(1, 100).astype(np.float32)
sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
image = sess.run(None, {"z": z})[0]
image = (np.clip(image, -1, 1) + 1) / 2
```

## 测试与指标

- 重构 / 翻译 / 超分：PSNR、SSIM、MSE，逐 batch 累积平均，并保存对比预览；
- 无条件 / 条件生成：生成网格、像素均值/方差，可选 FID / Inception Score；
- 文生图 / Diffusion：生成网格、PSNR / SSIM / MSE 与像素统计（Diffusion 支持 ControlNet 控制图）；
- 多域生成（StarGAN / StarGANv2）：按类别生成多域网格，并计算 PSNR / SSIM / MSE；
- CycleGAN / DualGAN / DiscoGAN：A→B→A 循环一致性 PSNR/SSIM；CoGAN：双域生成网格与像素统计；
- 测试任务与训练任务共用任务中心，结果写入 `runs/gan_test/<name>/test_result.json`。

## API 摘要

| 方法     | 路径                                             | 说明                                                           |
| -------- | ------------------------------------------------ | -------------------------------------------------------------- |
| GET      | `/api/gan/options`                             | 算法 / 数据集 / 损失 / 优化器 / 设备 / 学习路径 / 资源清单     |
| POST     | `/api/gan/train`                               | 创建训练任务                                                   |
| POST     | `/api/gan/train/resume`                        | 从暂停/失败任务的 last 权重继续训练（可覆盖 batch_size）       |
| GET      | `/api/gan/train/tasks[/{id}]`                  | 任务列表 / 详情（实时进度）                                    |
| POST     | `/api/gan/train/tasks/{id}/stop`               | 停止任务                                                       |
| GET      | `/api/gan/train/tasks/{id}/log`、`/download` | 任务日志 / 下载训练产物                                        |
| DELETE   | `/api/gan/train/tasks/{id}`                    | 删除任务记录（可选删除产物）                                   |
| GET      | `/api/gan/gallery/{id}`                        | 采样画廊 + 曲线数据                                            |
| POST     | `/api/gan/generate`                            | 推理（单图/文件夹前 5 张；采样/重构/翻译/超分/文本/Diffusion） |
| POST     | `/api/gan/diffusion/forward`                   | 输入图片加噪过程逐帧可视化                                     |
| POST     | `/api/gan/diffusion/denoise`                   | Diffusion 去噪过程逐帧可视化                                   |
| POST     | `/api/gan/latent_walk`                         | 潜在空间插值                                                   |
| POST     | `/api/gan/test`                                | 创建测试任务                                                   |
| POST     | `/api/gan/onnx/export`                         | 导出 ONNX                                                      |
| GET      | `/api/gan/onnx/models`                         | 已导出模型                                                     |
| POST     | `/api/gan/onnx/infer`                          | ONNX Runtime 推理                                              |
| GET/POST | `/api/data/tree`、`/preview`、`/stats`     | 目录浏览 / 缩略图 / 统计                                       |
| GET      | `/api/data/builtins`、`/analyze`             | 内置数据集列表 / 数据集格式检测                                |
| GET      | `/api/uploads`                                 | 上传权重、数据集与训练产物列表                                 |
| POST     | `/api/data/visualize`                          | 单图 / 文件夹可视化（前 5 张，可保存）                         |
| POST     | `/api/data/images/zip`                         | 多张可视化结果打包下载                                         |
| POST     | `/api/data/preprocess`                         | 数据预处理任务                                                 |
| GET      | `/api/data/download/{name}`                    | 数据集打包下载                                                 |
| POST     | `/api/upload/dataset`、`/api/upload/model`   | 上传数据集 / 权重                                              |
| GET      | `/api/weights/download?path=...`               | 下载上传或训练产物权重                                         |
| GET      | `/api/system/status`、`/logs`                | 系统状态 / 后台日志                                            |
| POST     | `/api/system/logs/clear`、`/gpu/clear`       | 清空后台日志 / 清理 CUDA 缓存                                  |
| GET/POST | `/api/system/proxy`、`/proxy/test`           | 代理配置 / 连通性测试                                          |
| GET      | `/api/system/metrics/info`                     | 指标说明                                                       |

## 目录结构

```
Codes/
├── main.py                     # FastAPI 入口、上传/删除、静态挂载、代理初始化
├── launcher.py                 # 交互式启动器（环境选择/依赖检查/端口处理/启停）
├── config.py                   # 路径、数据集预设、默认超参
├── app/
│   ├── core/                   # registry / task_manager / optim_builders / backend_log
│   ├── routers/                # gan.py（四模式）、data.py、system.py
│   └── services/
│       ├── datasets.py         # 内置/文件夹/成对/双域/超分数据
│       ├── gan_train.py        # 38 种算法统一训练分发
│       ├── gan_generate.py     # 采样/重构/翻译/超分/文生图/Diffusion + 潜空间插值
│       ├── gan_losses.py       # BCE/LSGAN/Hinge/WGAN + 自定义
│       ├── diffusion.py        # 扩散调度、q_sample、采样与加噪帧
│       ├── diffusion_viz.py    # 加噪 / 去噪逐帧可视化
│       ├── onnx_service.py     # 导出/校验/ONNX 推理
│       ├── test_service.py     # 测试任务（指标 + 预览）
│       ├── metrics_service.py  # PSNR/SSIM/MSE/FID/IS
│       ├── preprocess_service.py
│       ├── system_service.py / proxy_service.py
│       └── train_common.py     # 种子、checkpoint、曲线、续训
├── nets/
│   ├── zoo.py                  # 38 种算法网络与元数据
│   ├── gan_models.py           # FC / DC 基础 GAN（兼容旧接口）
│   └── custom_models|losses|optimizers
├── static/                     # 9 个顶层功能页面 + 4 种工作模式的原生前端
├── tools/convert_weight.py     # 完整模型对象 → 可移植 checkpoint
├── data/ uploads/ runs/ results/ logs/
└── run.bat / run.sh / run_python.txt
```

## 扩展定制

**自定义 GAN**：在 `nets/custom_models/` 新建 `.py`（去掉 `example_` 前缀），使用
`@register_custom_gan` 注册，返回 `{"generator": G, "discriminator": D}`；
生成器输出 `[-1,1]`，判别器输出 logits。刷新页面即可在算法下拉中看到。

**自定义损失 / 优化器**：`nets/custom_losses.py` 提供 `d_loss/g_loss`；`nets/custom_optimizers.py`
提供 `factory(parameters, lr, ...)`。训练页损失/优化器下拉以 `custom:` 前缀显示。

**新增算法族**：在 `nets/zoo.py` 增加网络与 `ALGORITHMS` 元数据，在 `app/services/gan_train.py`
增加对应训练族分支，并在 `gan_generate.py` / `onnx_service.py` 中补充前向模式即可。

## 与参考工程兼容

- 参考工程 `Pytorch-GAN/GANCode/models/gen.pth` 是 `torch.save(model)` 完整对象，
  生成页直接填写原始路径可用；上传前请先转换：

```bat
python tools\convert_weight.py "..\Pytorch-GAN\GANCode\models\gen.pth" ^
    -o "uploads\models\ref_gen.pth"
```

- 参考代码中的 `mainWindow.py` 等 PyQt 界面未引入；本框架用统一 Web 界面承载全部算法。

## 常见问题

- **DCGAN / WGAN-GP / Pix2Pix / CycleGAN / ProGAN / StyleGAN 报尺寸错误**：
  这些卷积网络要求分辨率为 `4×2^n`（32/64/128…）；MNIST 用 DCGAN 时选 32 并自动放大。
- **条件 GAN 训练建议**：使用 MNIST / CIFAR-10；普通文件夹没有类别标签，会退化为单一类别 0。
- **显存不足**：降低 batch、`ngf/ndf`、`prog_channels`、分辨率，或改用 FC-GAN / AE。
- **MNIST / CIFAR-10 下载慢或中断**：首次下载会显示文件、百分比与 MB 进度；
  CIFAR-10 约 170 MB，下载中断后 `.part` 会保留，重新训练自动从断点续传。
  网络受限时先在「代理设置」配置代理，或手动把
  `cifar-10-python.tar.gz` / MNIST 四个 `.gz` 文件放到 `data/` 对应目录后重试。
- **训练不稳定**：尝试 WGAN-GP / LSGAN、降低判别器学习率、调整 `n_critic/lambda_gp`。
- **FID/IS 很慢或失败**：需要 Inception-V3 权重，首次会下载；离线环境会自动跳过并给出提示。
- **端口占用**：`python main.py --port 9000`。

## 作者主页

- CSDN 博客：[https://blog.csdn.net/Keep_Trying_Go](https://blog.csdn.net/Keep_Trying_Go)
- 哔哩哔哩：[https://space.bilibili.com/625095571](https://space.bilibili.com/625095571)
- GitHub：[https://github.com/KeepTryingTo](https://github.com/KeepTryingTo)
- 抖音：[https://www.douyin.com/user/self?from_tab_name=main&amp;showTab=post](https://www.douyin.com/user/self?from_tab_name=main&showTab=post)

## 说明

本项目仅用于学习与研究。生成内容的版权与合规责任由使用者承担。
