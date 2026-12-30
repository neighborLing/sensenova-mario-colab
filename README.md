# 🍄 SenseNova-Decision-4B 玩超级玛丽（Google Colab 免费版 T4 一键运行）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neighborLing/sensenova-mario-colab/blob/main/sensenova_mario_colab.ipynb)

使用商汤开源的多模态决策模型 **[SenseNova-Decision-4B](https://github.com/OpenSenseNova/SenseNova-Decision)**，在 **Google Colab 免费版 T4 GPU (15GB 显存)** 上零样本（Zero-Shot）游玩经典 NES《超级玛丽》（Super Mario Bros. 1-1），并实时渲染动作概率分布与空间目标定位（BBox）HUD 视频回放。

## ✨ 为什么用 SenseNova-Decision-4B 玩游戏？

与传统视觉语言模型（VLM）逐个 Token 自回归生成文字再解析按键不同，**SenseNova-Decision-4B** 在 Qwen3.5-4B 多模态骨干上扩展了专用决策头与定位头：

- **单次前向推理（Single Forward Pass）**：直接输出候选动作的概率分布（`choice`）以及角色/障碍物的归一化边界框（`bbox`），无自回归解码延迟。
- **双帧运动感知**：输入连续两帧游戏画面（`<image:1>` 上一帧 + `<image:2>` 当前帧），让模型理解马里奥的运动趋势、跳跃高度与移动敌人方向。
- **专为 Colab 免费版 T4 优化**：
  - **T4 (`sm_75`) 自动适配**：自动关闭 Turing 架构不支持的 BF16 Triton 融合算子与 CUDA Graph，自动切换 FP16 骨干 + FP32 决策头（附带自动 NaN 自检与 BF16 安全回退），稳稳运行在 15GB 显存内。
  - **Python 3.12 + NumPy 2.x 零报错补丁**：内置 [`patch_nes_numpy2`](src/mario_env.py)，运行时修复 `nes-py` 与 `gym-super-mario-bros` 在 NumPy 2.x 下的 `uint8` 溢出错误，**无需降级 NumPy、无需重启 Colab 运行时**。
  - **NES 跳跃键释放时序处理**：宏动作末尾自动短暂松开 `A` 键，解决连续跳跃无法触发的问题。

## 🚀 快速开始

1. 点击上方 **Open in Colab** 按钮打开 [`sensenova_mario_colab.ipynb`](sensenova_mario_colab.ipynb)。
2. 在 Colab 顶部菜单确认开启 GPU：**代码执行程序 -> 更改运行时类型 -> T4 GPU**。
3. 依次运行 Notebook 中的 1~7 号单元格即可体验超级玛丽单帧诊断与 HUD 视频回放；也可以在加载完模型（1~4 号单元格）后直接跳到 **8️⃣ 上传 LOL 视频** 自动逐帧标注敌人位置并导出 MP4（以及 **9️⃣ 视频事件时间段定位**）！

## 📁 项目结构

```text
sensenova-mario-colab/
├── sensenova_mario_colab.ipynb   # Google Colab 一键运行主 Notebook（超级玛丽 + LOL 视频敌人定位）
├── src/
│   ├── mario_env.py              # Super Mario 环境封装 + NumPy 2.x 兼容补丁 + 宏动作控制
│   ├── sensenova_agent.py        # SenseNova-Decision-4B T4/L4/A100 自适应加载器与决策 Agent
│   ├── lol_detector.py           # LOL 视频/截图敌方英雄空间定位、MP4 标注导出与时序定位
│   └── visualizer.py             # 实时概率条 / 检测框 HUD 渲染与 MP4 视频导出
└── README.md
```

## 🔗 相关链接

- 官方代码仓库：[OpenSenseNova/SenseNova-Decision](https://github.com/OpenSenseNova/SenseNova-Decision)
- 模型权重（Safetensors）：[sensenova/SenseNova-Decision-4B](https://huggingface.co/sensenova/SenseNova-Decision-4B)
- 模型权重（GGUF 量化版）：[sensenova/SenseNova-Decision-4B-GGUF](https://huggingface.co/sensenova/SenseNova-Decision-4B-GGUF)
