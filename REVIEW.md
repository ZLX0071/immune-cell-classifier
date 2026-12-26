# Immune Cell Classifier 维护记录

2026-12-26 · codex/modernize · 基线 2291940

## 本地启动

在仓库根目录执行。当前机器已准备好 .venv，直接运行最后一行即可。

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

默认地址为 http://127.0.0.1:8501 。无权重可上传预览。默认组合需要将可信的 mobilenet_best.pt、efficientnet_best.pt 放到 model_checkpoints/，然后点击 Refresh status。也可用 IMMUNE_CELL_CHECKPOINT_DIR 指定目录。仅加载兼容 weights_only 的参数字典，支持原有三种嵌套键。不要上传敏感数据。

## 基线与变更

- 原应用含单图上传、5 个单模型、10 种双模型、概率与组件比较、低置信提醒、Grad-CAM 和项目指标。仓库不含训练权重或测试。保留模型结构、224×224 预处理、类别顺序、默认等权软投票和严格小于 0.50 的提醒条件。
- 原上传直接解码，损坏文件会中断。新增静态 PNG/JPEG 内容校验、10 MB 和 1600 万像素限制，拒绝动画和损坏文件，预览清除元数据。上传由 Streamlit 服务端处理。
- 桌面并排显示上传和模型，手机纵向排列。主界面标明研究用途和未校准分数，保留历史性能表。缺权重时展示缺失文件名，保留预览，不降级推理。修复 Colab 未挂载时阻断其他权重路径的问题。
- 加载缓存区分文件路径、修改时间与大小。读取或推理失败不暴露堆栈，拒绝非有限分数。Grad-CAM 展示各成员对同一目标的影响，单图失败独立处理。锁保护跨会话共享的模型钩子，推理和解释串行执行，吞吐量未压测。

## 验证证据

macOS arm64，Python 3.11.18，Streamlit 1.69.0，Torch 2.15.0，torchvision 0.29.2，grad-cam 1.5.7，CPU。

- `.venv/bin/python -m pip check` 通过。项目无独立打包配置，执行 `.venv/bin/python -m compileall -q app.py image_input.py tests` 并实际启动 Streamlit。
- `.venv/bin/python -m unittest discover -s tests` 共 15 项通过。涵盖图片格式与资源限制、全部组合的模拟推理、软投票、非有限值、缺失成员、权重封装、49.99% / 50% / 80% 边界、错误脱敏和单成员热图失败隔离。
- 本机 Chrome + Playwright，1440×900 和 390×900。两端均实测损坏 JPG 后替换为合成 64×64 PNG、无权重预览、状态刷新、切换 ResNet50、默认双模型低置信提醒、两个实际加载的热图、关闭解释、切换至损坏权重后旧结果消失。未捕获页面脚本异常或整页横向溢出。
- 成功路径使用 torch.manual_seed(71) 后依次创建默认两模型的随机初始化 state_dict，仅验证软件链路。临时权重已清除。没有训练、提交外部数据、推送或部署。

## 未验证

没有真实训练权重与数据，未复算项目性能、验证真实分类或归因质量。其他三种架构未做有效权重端到端测试。未测 GPU、Colab、手机真机或最低依赖版本。仅供研究与教学，不用于诊断或治疗。

## 样本切换复核（基线 05fc2c1）

同会话自查通过。保留 EXIF 方向处理、回环监听、单次顶部提示和原模型及阈值。新增纯色预览拦截、缩放说明、缺失模型名称与 Clear sample。清除仅针对页面样本和输出，不承诺安全擦除。

- 运行上述 compileall、unittest，18 项通过。新增 Streamlit AppTest 覆盖同名换图、纯色与损坏输入、清除及缺失权重。旧版测试框架缺少 file_uploader 时跳过这两项。
- Chrome 1440×950 和 390×950 均使用同名合成 PNG，实测 64×64 小图、320×240 非方图、纯色、损坏文件、两张热图加载后清空、缺失 DenseNet121、损坏 ResNet50、清除后重新上传。首次手机脚本在滚动中点选失败，待控件稳定后两种宽度全流程通过。未发现旧分数或旧热图残留。
- 默认集成使用临时随机权重，已清除。未验证真实权重、真实图像质量、临床效果或真机。缩放提示仅描述几何变化。
