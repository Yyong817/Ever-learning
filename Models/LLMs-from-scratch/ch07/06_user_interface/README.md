<a id="building-a-user-interface-to-interact-with-the-instruction-finetuned-gpt-model"></a>
# 构建用户界面以与指令微调 GPT 模型交互



这个奖励文件夹包含用于运行类似 ChatGPT 的用户界面的代码，以与第 7 章中经过微调的 GPT 指令进行交互，如下所示。



![Chainlit UI example](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/chainlit/chainlit-sft.webp?2)



为了实现这个用户界面，我们使用开源[Chainlit Python包](https://github.com/Chainlit/chainlit)。

&nbsp;
<a id="step-1-install-dependencies"></a>
## 第1步：安装依赖项

首先，我们通过安装 `chainlit` 包

```bash
pip install chainlit
```

（或者，执行 `pip install -r requirements-extra.txt`。）

&nbsp;
<a id="step-2-run-app-code"></a>
## 步骤2：运行`app`代码

[`app.py`](app.py) 文件包含 UI 代码。打开并检查此文件以了解更多信息。

该文件加载并使用我们在第 7 章中生成的 GPT-2 权重。这要求您首先执行 [`../01_main-chapter-code/ch07.ipynb`](../01_main-chapter-code/ch07.ipynb) 文件。

从终端执行以下命令来启动 UI 服务器：

```bash
chainlit run app.py
```

运行上面的命令应该会打开一个新的浏览器选项卡，您可以在其中与模型进行交互。如果浏览器选项卡没有自动打开，请检查终端命令并将本地地址复制到浏览器地址栏中（通常该地址为 `http://localhost:8000`）。