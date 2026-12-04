<a id="chapter-5-pretraining-on-unlabeled-data"></a>
# 第 5 章：未标记数据的预训练

<a id="main-chapter-code"></a>
### 本章主要代码

- [ch05.ipynb](ch05.ipynb) 包含本章中出现的所有代码
- [previous_chapters.py](previous_chapters.py) 是一个 Python 模块，包含前面章节中的 `MultiHeadAttention` 模块和 `GPTModel` 类，我们将其导入到 [ch05.ipynb](ch05.ipynb) 中以预训练 GPT 模型
- [gpt_download.py](gpt_download.py) 包含用于下载预训练 GPT 模型权重的实用函数
- [exercise-solutions.ipynb](exercise-solutions.ipynb) 包含本章的练习题

如果OpenAI下载慢，可以使用`download_and_load_gpt2("124M", models_dir="gpt2", source="hf")`直接从[抱脸](https://huggingface.co/rasbt/gpt2-tensorflow)下载。您还可以选择 `"openai"` 或 `"backblaze"`。如果省略 `source`，下载程序将首先尝试 OpenAI，然后尝试 Hugging Face，如果下载失败，则再尝试 Backblaze。

<a id="optional-code"></a>
### 可选代码

- [gpt_train.py](gpt_train.py) 是一个独立的 Python 脚本文件，其中包含我们在 [ch05.ipynb](ch05.ipynb) 中实现的用于训练 GPT 模型的代码（您可以将其视为总结本章的代码文件）
- [gpt_generate.py](gpt_generate.py) 是一个独立的 Python 脚本文件，其中包含我们在 [ch05.ipynb](ch05.ipynb) 中实现的代码，用于加载和使用 OpenAI 的预训练模型权重

