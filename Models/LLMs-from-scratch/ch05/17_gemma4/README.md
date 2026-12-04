<a id="gemma-4"></a>
# 杰玛4号

该目录包含一个独立的纯文本 Gemma 4 Notebook，它是根据 Gemma 3 参考Notebook构建的，并针对密集的 `google/gemma-4-E2B` 和 `google/gemma-4-E4B` 检查点进行了调整。

- [standalone-gemma4.ipynb](./standalone-gemma4.ipynb) 在纯 PyTorch 中实现共享 Gemma 4 密集架构，并通过 `CHOOSE_MODEL` 在 E2B 和 E4B 参考配置之间切换。
