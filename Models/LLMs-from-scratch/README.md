<a id="build-a-large-language-model-from-scratch"></a>
# 从零构建大语言模型

本仓库包含开发、预训练和微调 GPT 类大语言模型（LLM）的代码，是《[从零构建大语言模型](https://amzn.to/4fqvn0D)》一书的官方代码仓库。

<br>
<br>

<a href="https://amzn.to/4fqvn0D"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/cover.jpg?123" width="250px"></a>

<br>

在《[*从零构建大语言模型*](http://mng.bz/orYv)》中，你将通过逐步编写代码，理解大语言模型（LLM）的内部工作原理。作者会引导你创建自己的大语言模型，并通过清晰的文字、图表和示例解释每个阶段。

本书以教学为目的，带你训练和开发一个小型但功能完整的模型。其方法与构建 ChatGPT 等系统背后的大规模基础模型时使用的方法一致。此外，书中还提供了加载更大预训练模型的权重并进行微调的代码。

- 官方[源码库](https://github.com/rasbt/LLMs-from-scratch)链接
- [Manning 的书籍链接（出版商网站）](http://mng.bz/orYv)
- [链接至 Amazon.com 上的图书页面](https://www.amazon.com/gp/product/1633437167)
- 国际标准书号 9781633437166

<a href="http://mng.bz/orYv#reviews"><img src="https://sebastianraschka.com//images/LLMs-from-scratch-images/other/reviews.png" width="220px"></a>


<br>
<br>

要下载此存储库的副本，请单击 [下载 ZIP](https://github.com/rasbt/LLMs-from-scratch/archive/refs/heads/main.zip) 按钮或在终端中执行以下命令：

```bash
git clone --depth 1 https://github.com/rasbt/LLMs-from-scratch.git
```

<br>

（如果您从 Manning 网站下载了代码包，请考虑访问 GitHub 上的官方代码存储库 [https://github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) 以获取最新更新。）

<br>
<br>


<a id="table-of-contents"></a>
# 目录

请注意，此 `README.md` 文件是 Markdown (`.md`) 文件。如果您已从 Manning 网站下载了此代码包并在本地计算机上查看它，我建议您使用 Markdown 编辑器或预览器进行正确查看。如果您还没有安装 Markdown 编辑器，[Ghostwriter](https://ghostwriter.kde.org) 是一个不错的免费选择。

您也可以在浏览器中查看 GitHub 上的此文件和其他文件（地址为 [https://github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)，该浏览器会自动呈现 Markdown。

<br>
<br>


> **提示：**
> 如果您正在寻求有关安装 Python 和 Python 包以及设置代码环境的指导，我建议您阅读位于 [setup](setup) 目录中的 [README.md](setup/README.md) 文件。

<br>
<br>

[![Code tests Linux](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-linux-uv.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-linux-uv.yml)
[![Code tests Windows](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-windows-uv-pip.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-windows-uv-pip.yml)
[![Code tests macOS](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-macos-uv.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-macos-uv.yml)

- [故障排除指南](./troubleshooting.md)


|章节标题 |主代码（用于快速访问）|所有代码+补充|
|------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|-------------------------------|
| [设置建议](setup) <br/>[如何最好地阅读这本书](https://sebastianraschka.com/blog/2025/reading-books.html) | - | - |
|第 1 章：理解大语言模型 |没有代码 | - |
|第 2 章：使用文本数据 | - [ch02.ipynb](ch02/01_main-chapter-code/ch02.ipynb)<br/>- [dataloader.ipynb](ch02/01_main-chapter-code/dataloader.ipynb)（摘要）<br/>- [exercise-solutions.ipynb](ch02/01_main-chapter-code/exercise-solutions.ipynb) | [./ch02](./ch02) |
|第 3 章：编码注意力机制 | - [ch03.ipynb](ch03/01_main-chapter-code/ch03.ipynb)<br/>- [multihead-attention.ipynb](ch03/01_main-chapter-code/multihead-attention.ipynb)（摘要）<br/>- [exercise-solutions.ipynb](ch03/01_main-chapter-code/exercise-solutions.ipynb)| [./ch03](./ch03) |
|第 4 章：从头开始实施 GPT 模型 | - [ch04.ipynb](ch04/01_main-chapter-code/ch04.ipynb)<br/>- [gpt.py](ch04/01_main-chapter-code/gpt.py)（摘要）<br/>- [exercise-solutions.ipynb](ch04/01_main-chapter-code/exercise-solutions.ipynb) | [./ch04](./ch04) |
|第 5 章：未标记数据的预训练 | - [ch05.ipynb](ch05/01_main-chapter-code/ch05.ipynb)<br/>- [gpt_train.py](ch05/01_main-chapter-code/gpt_train.py)（摘要）<br/>- [gpt_generate.py](ch05/01_main-chapter-code/gpt_generate.py)（摘要）<br/>- [exercise-solutions.ipynb](ch05/01_main-chapter-code/exercise-solutions.ipynb) | [./ch05](./ch05) |
|第 6 章：文本分类微调 | - [ch06.ipynb](ch06/01_main-chapter-code/ch06.ipynb) <br/>- [gpt_class_finetune.py](ch06/01_main-chapter-code/gpt_class_finetune.py) <br/>- [exercise-solutions.ipynb](ch06/01_main-chapter-code/exercise-solutions.ipynb) | [./ch06](./ch06) |
|第 7 章：按照说明进行微调 | - [ch07.ipynb](ch07/01_main-chapter-code/ch07.ipynb)<br/>- [gpt_instruction_finetuning.py](ch07/01_main-chapter-code/gpt_instruction_finetuning.py)（摘要）<br/>- [ollama_evaluate.py](ch07/01_main-chapter-code/ollama_evaluate.py) （摘要）<br/>- [exercise-solutions.ipynb](ch07/01_main-chapter-code/exercise-solutions.ipynb) | [./ch07](./ch07) |
|附录 A：PyTorch 简介 | - [code-part1.ipynb](appendix-A/01_main-chapter-code/code-part1.ipynb)<br/>- [code-part2.ipynb](appendix-A/01_main-chapter-code/code-part2.ipynb)<br/>- [DDP-script.py](appendix-A/01_main-chapter-code/DDP-script.py)<br/>- [exercise-solutions.ipynb](appendix-A/01_main-chapter-code/exercise-solutions.ipynb) | [./appendix-A](./appendix-A) |
|附录 B：参考资料和延伸阅读 |没有代码 | [./appendix-B](./appendix-B) |
|附录 C：练习解决方案 | - [练习解决方案列表](appendix-C) | [./appendix-C](./appendix-C) |
|附录 D：在训练循环中添加附加功能 | - [appendix-D.ipynb](appendix-D/01_main-chapter-code/appendix-D.ipynb) | [./appendix-D](./appendix-D) |
|附录 E：使用 LoRA 进行参数高效微调 | - [appendix-E.ipynb](appendix-E/01_main-chapter-code/appendix-E.ipynb) | [./appendix-E](./appendix-E) |

<br>
&nbsp;

下面的思维模型总结了本书所涵盖的内容。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/mental-model.jpg" width="650px">


<br>
&nbsp;

<a id="prerequisites"></a>
## 先决条件

最重要的前提是具备扎实的 Python 编程基础，这有助于你理解书中的概念和代码示例，进一步探索大语言模型。

如果你有深度神经网络方面的经验，学习某些概念时会更容易，因为大语言模型就建立在这些架构之上。

本书使用PyTorch从头开始实现代码，无需使用任何外部LLM库。虽然精通 PyTorch 不是先决条件，但熟悉 PyTorch 基础知识肯定有用。如果您是 PyTorch 的新手，附录 A 提供了 PyTorch 的简要介绍。或者，您也可以找到我的书，[PyTorch 一小时：从张量到在多个 GPU 上训练神经网络](https://sebastianraschka.com/teaching/pytorch-1h/)，它有助于了解基础知识。



<br>
&nbsp;

<a id="hardware-requirements"></a>
## 硬件要求

本书主要章节中的代码旨在在合理的时间内在普通笔记本电脑上运行，并且不需要专门的硬件。这种方法确保了广泛的受众可以参与这些材料。此外，代码会自动利用 GPU（如果可用）。 （请参阅 [设置](https://github.com/rasbt/LLMs-from-scratch/blob/main/setup/README.md) 文档以获取其他建议。）


&nbsp;
<a id="video-course"></a>
## 视频课程

[一个 17 小时 15 分钟的配套视频课程](https://www.manning.com/livevideo/master-and-build-large-language-models)，我在其中编写了本书每一章的代码。本课程被组织成反映本书结构的章节，因此它可以用作本书的独立替代品或补充性代码资源。

<a href="https://www.manning.com/livevideo/master-and-build-large-language-models"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/video-screenshot.webp?123" width="350px"></a>


&nbsp;


<a id="companion-book--sequel"></a>
## 配套书/续集

[*构建推理模型（从头开始）*](https://mng.bz/lZ5B) 虽然是一本独立的书，但可以被视为*构建大语言模型（从头开始）* 的续集。

它从预训练模型开始，实施不同的推理方法，包括推理时间缩放、强化学习和蒸馏，以提高模型的推理能力。

与*构建大语言模型（从头开始）*类似，[*构建推理模型（从头开始）*](https://mng.bz/lZ5B) 采用从头开始实施这些方法的实践方法。

<a href="https://mng.bz/lZ5B"><img src="https://sebastianraschka.com/images/reasoning-from-scratch-images/cover.webp?123" width="120px"></a>

- [亚马逊链接](https://amzn.to/4aAKiFY)
- [曼宁链接](https://mng.bz/lZ5B)
- [GitHub存储库](https://github.com/rasbt/reasoning-from-scratch)

<br>

&nbsp;
<a id="exercises"></a>
## 练习

本书的每一章都包含几个练习。附录 C 中总结了这些解决方案，相应的代码Notebook可在该存储库的主要章节文件夹中找到（例如，[./ch02/01_main-chapter-code/exercise-solutions.ipynb](./ch02/01_main-chapter-code/exercise-solutions.ipynb)。

除了代码练习，还可以从 Manning 网站免费下载 170 页的配套练习册《[从零构建大语言模型自测](https://www.manning.com/books/test-yourself-on-build-a-large-language-model-from-scratch)》。每章约有 30 道测验题及答案，帮助你检验理解程度。

<a href="https://www.manning.com/books/test-yourself-on-build-a-large-language-model-from-scratch"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/test-yourself-cover.jpg?123" width="150px"></a>

&nbsp;
<a id="bonus-material"></a>
## 补充材料

几个文件夹包含可选材料，作为对感兴趣读者的奖励：
- **设置**
  - [Python 设置提示](setup/01_optional-python-setup-preferences)
  - [安装本书中使用的Python包和库](setup/02_installing-python-libraries)
  - [Docker环境搭建指南](setup/03_optional-docker-environment)

- **第 2 章：使用文本数据**
  - [从头开始的字节对编码 (BPE) 分词器](ch02/05_bpe-from-scratch/bpe-from-scratch-simple.ipynb)
  - [比较各种字节对编码 (BPE) 实现](ch02/02_bonus_bytepair-encoder)
  - [理解嵌入层和线性层的区别](ch02/03_bonus_embedding-vs-matmul)
  - [通过简单数字直观了解数据加载器](ch02/04_bonus_dataloader-intuition)
  - [BPE 从头开始](ch02/05_bpe-from-scratch)
  - [SimpleTokenizerV3 变体](ch02/06_bonus_simple-tokenizer-v3)

- **第 3 章：编码注意力机制**
  - [比较高效的多头注意力实现](ch03/02_bonus_efficient-multihead-attention/mha-implementations.ipynb)
  - [了解 PyTorch 缓冲区](ch03/03_understanding-buffers/understanding-buffers.ipynb)

- **第 4 章：从头开始实现 GPT 模型**
  - [FLOPs分析](ch04/02_performance-analysis/flops-analysis.ipynb)
  - [KV缓存](ch04/03_kv-cache)
  - [注意替代方案](ch04/#attention-alternatives)
    - [分组查询注意力](ch04/04_gqa)
    - [多头潜在注意力](ch04/05_mla)
    - [推拉窗注意](ch04/06_swa)
    - [门控DeltaNet](ch04/08_deltanet)
    - [DeepSeek稀疏注意力(DSA)](ch04/09_dsa)
    - [跨层KV共享](ch04/10_kv-sharing)
  - [专家混合 (MoE)](ch04/07_moe)

- **第 5 章：未标记数据的预训练**
  - [替代重量加载方法](ch05/02_alternative_weight_loading/)
  - [在Project Gutenberg数据集上预训练GPT](ch05/03_bonus_pretraining_on_gutenberg)
  - [在训练循环中添加花哨的功能](ch05/04_learning_rate_schedulers)
  - [CPU 和 MPS 设备之间的差异](ch05/19_cpu_mps_differences)
  - [优化预训练超参数](ch05/05_bonus_hparam_tuning)
  - [构建与预训练的 LLM 交互的用户界面](ch05/06_user_interface)
  - [将GPT转换为Llama](ch05/07_gpt_to_llama)
  - [高效内存模型权重加载](ch05/08_memory_efficient_weight_loading/memory-efficient-state-dict.ipynb)
  - [使用新代币扩展 Tiktoken BPE Tokenizer](ch05/09_extending-tokenizers/extend-tiktoken.ipynb)
  - [更快的 LLM 培训的 PyTorch 性能技巧](ch05/10_llm-training-speed)
  - [大语言模型架构](ch05/#llm-architectures-from-scratch)
    - [Llama 3.2 从头开始](ch05/07_gpt_to_llama/standalone-llama32.ipynb)
    - [Qwen3 密集和专家混合 (MoE) 从头开始](ch05/11_qwen3/)
    - [杰玛 3 从头开始](ch05/12_gemma3/)
    - [奥尔莫 3 从头开始](ch05/13_olmo3/)
    - [小绫从零开始](ch05/15_tiny-aya/)
    - [Qwen3.5从头开始](ch05/16_qwen3.5/)
    - [Gemma 4 E2B 和 E4B 从头开始](ch05/17_gemma4/)
  - [第 5 章与其他大语言模型作为直接替代（例如 Llama 3、Qwen 3）](ch05/14_ch05_with_other_llms/)
- **第 6 章：分类微调**
  - [微调不同层并使用更大模型的附加实验](ch06/02_bonus_additional-experiments)
  - [在 50k IMDb 电影评论数据集上微调不同模型](ch06/03_bonus_imdb-classification)
  - [构建与基于 GPT 的垃圾邮件分类器交互的用户界面](ch06/04_user_interface)
- **第 7 章：按照说明进行微调**
  - [用于查找附近重复项并创建被动语音条目的数据集实用程序](ch07/02_dataset-utilities)
  - [使用 OpenAI API 和 Ollama 评估指令响应](ch07/03_model-evaluation)
  - [生成指令微调数据集](ch07/05_dataset-generation/llama3-ollama.ipynb)
  - [改进指令微调的数据集](ch07/05_dataset-generation/reflection-gpt4.ipynb)
  - [使用 Llama 3.1 70B 和 Ollama 生成偏好数据集](ch07/04_preference-tuning-with-dpo/create-preference-data-ollama.ipynb)
  - [LLM对齐的直接偏好优化（DPO）](ch07/04_preference-tuning-with-dpo/dpo-from-scratch.ipynb)
  - [构建与指令微调 GPT 模型交互的用户界面](ch07/06_user_interface)

更多补充材料来自 [从头开始推理](https://github.com/rasbt/reasoning-from-scratch) 存储库：

- **Qwen3（从头开始）基础知识**
  - [Qwen3源码演练](https://github.com/rasbt/reasoning-from-scratch/blob/main/chC/01_main-chapter-code/chC_main.ipynb)
  - [优化Qwen3](https://github.com/rasbt/reasoning-from-scratch/tree/main/ch02/03_optimized-LLM)

- **评估**
  - [基于验证者的评估 (MATH-500)](https://github.com/rasbt/reasoning-from-scratch/tree/main/ch03)
  - [多项选择题评价（MMLU）](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/02_mmlu)
  - [LLM排行榜评价](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/03_leaderboards)
  - [大语言模型法官评估](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/04_llm-judge)
- **推理缩放**
  - [自洽](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch04/01_main-chapter-code/ch04_main.ipynb)
  - [自我精炼](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch05/01_main-chapter-code/ch05_main.ipynb)

- **强化学习** (RL)
  - [从头开始使用 GRPO 的 RLVR](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch06/01_main-chapter-code/ch06_main.ipynb)


<br>
&nbsp;

<a id="questions-feedback-and-contributing-to-this-repository"></a>
## 问题、反馈以及对此存储库的贡献


我欢迎各种反馈，最好通过 [Manning 论坛](https://livebook.manning.com/forum?product=raschka&page=1) 或 [GitHub 讨论](https://github.com/rasbt/LLMs-from-scratch/discussions) 分享。同样，如果您有任何疑问或只是想向其他人传达想法，也请随时在论坛中发布。

请注意，由于此存储库包含与印刷书籍相对应的代码，因此我目前无法接受扩展本章主要代码内容的贡献，因为它会引入与实体书的偏差。保持一致有助于确保每个人都有顺畅的体验。


&nbsp;
<a id="citation"></a>
## 引文

如果您发现这本书或代码对您的研究有用，请考虑引用它。

芝加哥风格的引文：

> 拉斯卡，塞巴斯蒂安。 *构建大语言模型（从头开始）*。曼宁，2024 年。ISBN：978-1633437166。

BibTeX 条目：

```
@book{build-llms-from-scratch-book,
  author       = {Sebastian Raschka},
  title        = {Build A Large Language Model (From Scratch)},
  publisher    = {Manning},
  year         = {2024},
  isbn         = {978-1633437166},
  url          = {https://www.manning.com/books/build-a-large-language-model-from-scratch},
  github       = {https://github.com/rasbt/LLMs-from-scratch}
}
```
