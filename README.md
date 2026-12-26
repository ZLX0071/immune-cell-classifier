# 免疫细胞 AI 辅助判读工具 · 医疗 AI 辅助判读 PoC 案例

> 面向**病理/生物学研究人员**的 H&E 免疫细胞辅助判读工具:3 类细胞(B 细胞/T 细胞/巨噬细胞)· **22,005 张** H&E 图像。
> 与悉尼大学医学部合作项目(6 人团队),本人任核心负责人,主导评测体系设计与结果产品化。
> 产品文档见 [docs/](docs/):PRD · 系统架构图 · 主链路泳道图 · 界面原型 · 交付截图。

---

## 1. 一句话定位

一个以「**辅助而非替代**」为产品边界的 H&E 免疫细胞辅助判读工具(PoC):图像上传 → 3 类细胞识别 → Grad-CAM 可解释归因 → 低置信(<0.5)**非阻断式**"建议人工复核"预警。交付物 = 可交互 Streamlit 应用 + 从 checkpoint 一键复现的评测报告 + 完整产品文档链。

## 2. Product Problem|要解决的问题

- **人力缺口**:病理判读人力持续紧张——美国 HRSA 预测到 2037 年全职病理医生缺口约 4,230 人;2024 年综述(Walsh et al.)记录了全球病理医生数量下降与工作量上升的双重压力。
- **重复判读**:单张 H&E 图像的细胞判读费时、重复、依赖个人经验;且类别不均衡的数据会让"少数类漏检"被整体准确率掩盖,难以被发现。
- **已有范式可依**:2021.09 美国 FDA 以 De Novo 路径授权 Paige Prostate——首个 AI 数字病理产品,范式为"**AI 辅助定位可疑区域 + 病理医生最终确认**"。本项目的产品边界与该范式同构。

## 3. Target Users

**病理与生物学研究人员**,核心场景:对单张 H&E 图像做快速判读与复核(实验/教学场景)。完整用户故事见 [PRD §4](docs/免疫细胞AI辅助判读工具_一页纸PRD.md)。

## 4. Product Boundary|产品边界:辅助而非替代

- **低置信预警是非阻断式的**:置信度 < 0.5 时,结果**照常展示**,仅显著附加"建议人工复核"——不隐藏、不拦截,最终决定权留给使用者。理由:使用者是专业人士,需要完整信息 + 自己的判断;工具提供证据与不确定性,不提供结论。
- **可解释是信任设计,不是装饰**:Grad-CAM 热力图逐集成组件生成,叠加原图并附颜色标尺;配「如何解读」说明与"**颜色 = 相对影响,≠ 概率**"的防误读标注(研究显示:差的可解释反而降低信任)。
- 三条交互设计决策(非阻断预警 / 渐进披露 / 模型透明)详见 [界面原型线框图](docs/界面原型线框图.png)。

## 5. Evaluation|指标体系与选型决策

**数据**:22,005 张 H&E 图像(B 4,987 / T 15,394 / 巨噬 1,624,约 **5:1 不均衡**);60/20/20 固定随机种子划分,测试集约 4,400 张。

**指标体系**:5:1 类别不均衡下,准确率会被多数类主导(全猜多数类也有约 70%)——因此以**逐类召回率与宏平均 F1 为主指标**(准确率仅作参考),ROC-AUC / LogLoss 为辅,配合混淆矩阵做 badcase 归因。

**架构横评**:5 种架构在统一协议(固定划分、同预处理、同指标)下横向评测:

| 模型 | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|
| ResNet50 | 0.604 | 0.451 | 0.657 |
| DenseNet121 | 0.545 | 0.448 | 0.689 |
| EfficientNet-B0 | 0.606 | 0.453 | **0.707** |
| ViT-B/16 | 0.574 | 0.449 | 0.690 |
| MobileNetV3 | **0.621** | 0.455 | 0.644 |

**集成决策**:全部 **10 个两两集成组合**全量评测,以宏 F1 相对提升 **+7.3%**(0.455 → 0.488)与**错误相关性 0.388**(互补性强)选定 **MobileNetV3 + EfficientNet-B0 软投票**(准确率 0.612,微降 0.9pp 换取类别均衡表现)。**>2 模型的集成收益有限、复杂度反增,主动收敛于两模型方案。** 负结果同样保留:DenseNet121 宏 F1 最差(0.448)的完整对照记录在报告中。

**可复现**:评测报告的全部图表可从 checkpoint 一键复算(`Project_Report.html`)。

## 6. Demo

历史版本截图 [docs/app_ui_home.png](docs/app_ui_home.png)(Checkpoint 状态面板展开,5 个模型权重全部可用);本地运行:

```bash
python3.11 -m venv .venv
source .venv/bin/activate    # Windows PowerShell 使用 .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py   # 打开 http://127.0.0.1:8501，CPU 即可运行
```

默认仅监听本机回环地址，关闭 Streamlit 使用统计。仅用于研究与教学，禁止用于诊断或治疗。请上传去标识化的单细胞静态 PNG/JPEG，最大 10 MB、1,600 万像素。上传后自动处理，权重缺失时只预览。纯色图保留预览并跳过推理。非方形或尺寸偏小的图像会提示缩放影响，仍按原流程处理。点击 Clear sample 可清除当前页面的上传、预览、分数和热图，保留模型与解释选项。模型分数未校准，热图仅显示同一图内的相对影响。

默认组合需要 `mobilenet_best.pt` 和 `efficientnet_best.pt`。将可信的 state_dict 文件放入项目的 `model_checkpoints/`，或在启动前设置 `IMMUNE_CELL_CHECKPOINT_DIR`。按环境变量、Colab Drive、本地目录、项目根目录的顺序逐个查找。可展开 Checkpoint setup 核对文件名，补齐后点击 Refresh status。文件存在仅表示已找到，首次推理才校验内容。详见 [维护与验证记录](REVIEW.md)。

## 7. Limitations|PoC 定位与生产化差距

**准确定位:方法论完整的 PoC(概念验证原型)**——验证的是评测协议、人机协同边界与可解释性设计,尚未验证临床价值。当前主要局限:

- 概率校准未做:0.5 阈值是产品定义,不是校准推导(生产化需 reliability diagram + 代价函数重定);
- 单医生标注:生产化需标注委员会与一致性度量(kappa);
- 输入为单细胞裁剪小图(训练与推理统一 Resize 至 224×224,按 ImageNet 均值方差归一化),非千兆像素 WSI 整片(真实工作流先检测/分割、后分类);
- 单中心数据,未做多中心验证。

**五层生产化差距**(性能与临床有效性 / 数据治理与合规 / MLOps / 工作流集成 / 组织流程)完整分析见 [PRD §14](docs/免疫细胞AI辅助判读工具_一页纸PRD.md)。

## 8. Roadmap

概率校准(temperature scaling)→ 阈值数据化(代价函数)→ 多中心数据扩展 → LIS/PACS 集成与批量推理 → 判读报告导出。

---

## 附:复现与仓库说明

```
immune-cell-classifier/
├── app.py                        # Streamlit 应用(推理编排/集成/Grad-CAM/低置信预警)
├── Model Building Code.ipynb     # 训练代码(5 架构,两阶段微调)
├── Project_Report.ipynb/.html    # 评测报告(可从 checkpoint 一键复现)
├── workflow_diagram.png          # 项目工作流图
├── docs/                         # 产品文档(PRD/架构图/泳道图/界面原型/交付截图)
└── requirements.txt
```

- **模型权重(~480 MB)未入库**——单文件超过 GitHub 100 MB 限制;可用 `Model Building Code.ipynb` 复现训练,或联系作者获取。
- **数据集(1.8 GB,22,005 张)未入库**;类别构成与划分口径见上文,[原始数据集链接](https://www.dropbox.com/scl/fo/avptnrxjluth1w414ufla/AEt8ARm3mICcu8gFuj_QIK8?rlkey=wuw9isad1dw4b90o1aqdvfee6&e=1&dl=0)。
- Colab 运行:挂载 Drive 后 `!streamlit run /content/drive/My\ Drive/ImmuneCellClassifier/app.py`。

| 产品文档 | 内容 |
|---|---|
| [PRD(中文)](docs/免疫细胞AI辅助判读工具_一页纸PRD.md) | 场景调研(含引用)、用户故事、P0–P2 需求、验收标准、ADR、评审与交付记录、生产化差距分析 |
| [系统架构图](docs/系统架构图.png)(+.drawio) | 五层架构:交互 → 推理编排 → 模型层 → 可解释层 → 资产层 |
| [主链路泳道图](docs/判读主链路泳道图.png)(+.drawio) | 主链路与低置信转人工边界 |
| [界面原型](docs/界面原型线框图.png)(+.drawio) | 上传态 / 低置信结果态线框 + 交互设计决策标注 |
| [交付截图](docs/app_ui_home.png) | 已交付应用的真实界面 |
| [workflow_diagram.png](workflow_diagram.png) | 团队原始工作流图 |
