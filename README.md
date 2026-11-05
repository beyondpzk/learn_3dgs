# 从零理解 3D Gaussian Splatting

面向初学者的中文 LaTeX book，全部书稿集中在一个 `main.tex` 中（插图为独立 PDF 资源），重点讲清经典 2023 年 3DGS 的表示、投影、合成与优化。这里已经初始化本地 Git 仓库；未创建远程仓库。

- **直接阅读**：[编译好的 PDF](output/pdf/3dgs-foundations.pdf)
- **书稿入口**：[main.tex](main.tex)
- **参考文献**：直接写在 `main.tex` 末尾的 `thebibliography` 环境中。
- **数值实验**：[scripts/lab.py](scripts/lab.py)

## 章节

1. 3DGS 究竟解决什么问题：新视角合成与表示比较。
2. 照片怎样从三维空间产生：坐标系、相机、SfM。
3. 高斯：一维直觉、协方差、特征分解与参数化。
4. 三维高斯怎样变成屏幕椭圆：雅可比推导与数值实例。
5. 从椭圆到像素：alpha、透射率、顺序与背景。
6. 颜色为什么随视角改变：球谐与方向约定。
7. 怎样从照片学到场景：损失、梯度、克隆、分裂与裁剪。
8. 高效系统：分块、内存、质量评估与问题排查。
9. CPU 实验：投影、合成、梯度检查与二维中心拟合。
10. 论文、源码与后续阅读路线。

附录包含符号表和自测参考答案。配图全部由本仓库脚本生成，属于教学示意或合成实验，不冒充真实重建结果。

## 构建

仓库中已有的插图 PDF 可以直接用于 LaTeX 编译；仅修改正文不必安装 Python 依赖。

需要 `xelatex` 和 TeX 包 `ctex`、`xeCJK`、`amsmath`、`amssymb`、`geometry`、`graphicx`、`booktabs`、`hyperref`、`fancyhdr`、`listings`。macOS 使用系统 Songti SC / Heiti SC；其他平台使用 Fandol 字体。TeX Live 用户可按缺失情况安装对应包；完整 MacTeX 通常已具备大部分依赖。

```bash
bash scripts/build.sh
```

构建连续执行三次 XeLaTeX，以解析目录和交叉引用，输出到 `output/pdf/3dgs-foundations.pdf`。中间日志保存在 `output/`，最终 LaTeX 日志为 `main.log`。

重新生成所有插图和运行实验：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/lab.py
.venv/bin/python scripts/make_figures.py
bash scripts/build.sh
```

绘图脚本在 macOS 自动选择中文字体；Linux 请安装 Noto Sans CJK SC（或设置脚本中的字体）。`requirements.txt` 给出兼容范围，`requirements-lock.txt` 记录本次实际验证版本。PyMuPDF 用于 PDF 质量检查，不参与数学实验。

## 数值验证

`lab.py` 检查屏幕协方差、深度缩放规律、两层透明度合成、白背景处理、权重和、有限差分梯度，以及二维中心拟合的收敛。输出 `output/lab_results.json`。这些是教学公式验证，不是对完整 CUDA 3DGS 的性能或重建质量评估。本仓库没有启动真实场景训练。

## 资料与版本边界

以 Kerbl 等人 2023 年论文为主线，共 11 条基础与延伸文献，带作者、标题、年份及链接。阅读时先看基础章节，再按第 10 章顺序阅读原论文与代码。原始仓库的 main 分支会变化，正式复现实验请固定 commit 并记录设置。

- 原论文项目页：https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/
- 官方代码：https://github.com/graphdeco-inria/gaussian-splatting
- 官方光栅器：https://github.com/graphdeco-inria/diff-gaussian-rasterization
- 图像来源：本项目原创数学绘图，没有复制论文图片、官方源码或数据集。

## 继续扩写

所有章节、附录和参考文献均直接写在唯一的 LaTeX 源文件 `main.tex` 中。新增章节使用 `\chapter`，新增文献在文末使用 `\bibitem{key}`，正文使用 `\cite{key}`。新插图放入 `figures/`，绘制逻辑统一保存在 `scripts/make_figures.py`。建议每个新主题都包含直觉、推导、例子、边界条件、实验和参考文献。
