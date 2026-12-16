# 从零理解 3D Gaussian Splatting

[阅读中文书稿 PDF](output/pdf/3dgs-foundations.pdf) · [LaTeX 源码](main.tex) · [渲染演示](render_lab.html) · [数据流图解](3dgs-dataflow.html) · [实验记录](output/VALIDATION.md)

从一张照片里的窗角出发，跟踪一个稀疏点如何变成高斯，再用训练好的模型复算一个真实像素。书稿包含 13 章、CPU 数值实验、一次完整的 COLMAP 与 3DGS 实拍重建，以及 2023 年后的研究进展。

| 阅读目标 | 章节 | 内容 |
| --- | --- | --- |
| 看懂图像如何生成 | 1–6 | 相机、协方差、投影、透明度合成与球谐 |
| 理解怎样训练 | 7–8 | 损失反传、Adam、增密与裁剪、渲染开销 |
| 跟一遍真实数据 | 9 | 索镇城堡的 11 张照片、点 5057 和像素 (400, 203) |
| 阅读源码与论文 | 10–13 | 前馈预测、几何、压缩、动态场景、定位与编辑 |

## 先动手看一个像素

```bash
git clone https://github.com/beyondpzk/learn_3dgs.git
cd learn_3dgs
python3 -m http.server 8000 --bind 127.0.0.1
```

在浏览器中打开 [渲染实验](http://127.0.0.1:8000/render_lab.html)，把红色高斯从 2 米移到 4 米，观察它和蓝色高斯的遮挡顺序。还可以打开 [数据流图解](http://127.0.0.1:8000/3dgs-dataflow.html) 和 [城堡实验记录](http://127.0.0.1:8000/3dgs_real/)。前两个 HTML 也可以直接用浏览器打开。

## 实拍重建结果

数据来自 [openMVG Sceaux Castle](https://github.com/openMVG/ImageDataset_SceauxCastle)，摄影 Pierre Moulon，2012。11 张照片都参与位姿求解，9 张用于训练，2 张用于测试。COLMAP 注册了全部照片，生成 8,748 个稀疏点。训练 7,000 步后保存了 329,928 个高斯。

| 留出视角 100_7100 | 留出视角 100_7108 |
| --- | --- |
| ![第一张渲染图](3dgs_real/ours_7000/renders/00000.png) | ![第二张渲染图](3dgs_real/ours_7000/renders/00001.png) |
| 轨迹端点的前景树冠缺失 | 画面右上方出现枝叶伪影 |

| 视角 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| 100_7100 | 8.47 | 0.6598 | 0.3381 |
| 100_7108 | 17.77 | 0.8258 | 0.2129 |
| 平均 | 13.12 | 0.7428 | 0.2755 |

只有两张测试图，结果用于分析这一场景。[逐图指标](3dgs_real/per_view.json) · [平均指标](3dgs_real/results.json)

## 编译书稿

已包含全部插图。安装带中文支持的 TeX Live 或 MacTeX，确保有 XeLaTeX、ctex 和 Fandol 字体。在项目根目录运行

```bash
bash scripts/build.sh
```

三次编译后，根目录的 `main.pdf` 供本地阅读，发布文件为 [output/pdf/3dgs-foundations.pdf](output/pdf/3dgs-foundations.pdf)。PDF 阅读器可能限制本地链接，可直接打开根目录的 HTML。

## CPU 实验

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/lab.py
.venv/bin/python scripts/scene_lab.py
```

- [lab.py](scripts/lab.py) 检查投影、遮挡、有限差分和二维拟合，结果写入 [lab_results.json](output/lab_results.json)。
- [scene_lab.py](scripts/scene_lab.py) 在已知几何下拟合共享颜色，输出六相机教学动画和数值检查到 `output/scene_lab/`。
- 可选的 [make_figures.py](scripts/make_figures.py) 重新生成插图，需要中文字体。运行 [inspect_pdf.py](scripts/inspect_pdf.py) 可将发布 PDF 逐页渲染到本地 `output/qa/`。

## 复现城堡训练

需要 Linux、COLMAP 3.7、NVIDIA GPU，以及已装好依赖和 CUDA 子模块的 [官方 gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) 环境。上面的 CPU 依赖只覆盖教学实验。LPIPS 评估还需 VGG16 和 LPIPS 权重。

从本项目根目录记录路径，再切换到官方仓库。使用空的 `data/sceaux` 和 `output/sceaux` 路径，脚本会拒绝覆盖已有实验。

```bash
BOOK="$(pwd)"
cd /path/to/gaussian-splatting
mkdir -p data
curl -fL https://codeload.github.com/openMVG/ImageDataset_SceauxCastle/zip/refs/heads/master -o data/SceauxCastle.zip
CUDA_VISIBLE_DEVICES=0 bash "$BOOK/3dgs_real/sceaux.sh"
```

原始照片、测试真值、权重和日志不随仓库分发。实验页在本地存在 `3dgs_real/ours_7000/gt/` 时显示对比滑块。复现时请配对查看自己输出的 `output/sceaux/test/ours_7000/{gt,renders}`，重新建图和训练可能改变文件顺序与具体数值。

第 9.8 节的 [单像素复算脚本](scripts/verify_castle_pixel.py) 针对书中居中针孔相机、黑色背景和指定 PLY。使用兼容的原始输出时，在官方仓库中执行 `python - < "$BOOK/scripts/verify_castle_pixel.py"`。脚本额外依赖 SciPy、plyfile 和官方仓库的球谐函数。其他模型可能因分块剔除与浮点误差得到不同结果。

第三方数据、代码和论文的使用条件以各自原始来源为准。
