<a id="docker-environment-setup-guide"></a>
# Docker 环境搭建指南

如果您更喜欢隔离项目依赖项和配置的开发设置，那么使用 Docker 是一个非常有效的解决方案。这种方法消除了手动安装软件包和库的需要，并确保了一致的开发环境。

如果您更喜欢使用[../01_optional-python-setup-preferences](../01_optional-python-setup-preferences)和[../02_installing-python-libraries](../02_installing-python-libraries)中解释的conda方法，本指南将引导您完成为本书设置可选docker环境的过程。

<br>

<a id="downloading-and-installing-docker"></a>
## 下载并安装 Docker

开始使用 Docker 的最简单方法是为您的相关平台安装 [Docker Desktop](https://docs.docker.com/desktop/)。

Linux (Ubuntu) 用户可能更愿意安装 [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) 并按照[安装后](https://docs.docker.com/engine/install/linux-postinstall/) 步骤操作。

<br>

<a id="using-a-docker-devcontainer-in-visual-studio-code"></a>
## 在 Visual Studio Code 中使用 Docker DevContainer

Docker DevContainer（即开发容器）是一种允许开发人员使用 Docker 容器作为成熟的开发环境的工具。这种方法确保用户可以快速启动并运行一致的开发环境，无论其本地计算机设置如何。

虽然 DevContainers 还可以与其他 IDE 配合使用，但与 DevContainers 配合使用的常用 IDE/编辑器是 Visual Studio Code (VS Code)。下面的指南解释了如何在 VS Code 上下文中使用本书的 DevContainer，但类似的过程也应该适用于 PyCharm。如果您没有但想使用它，请[安装](https://code.visualstudio.com/download)。

1. 将此 GitHub 存储库和 `cd` 克隆到项目根目录中。

```bash
git clone https://github.com/rasbt/LLMs-from-scratch.git
cd LLMs-from-scratch
```

2. 将 `.devcontainer` 文件夹从 `setup/03_optional-docker-environment/` 移动到当前目录（项目根目录）。

```bash
mv setup/03_optional-docker-environment/.devcontainer ./
```

3. 在 Docker Desktop 中，确保 **_desktop-linux_ builder** 正在运行并将用于构建 Docker 容器（请参阅_Docker Desktop_ -> _更改设置_ -> _Builders_ -> _desktop-linux_ -> _..._ -> _Use_）

4. 如果您有[CUDA支持的GPU](https://developer.nvidia.com/cuda-gpus)，您可以加快训练和推理速度：

    4.1 按照[这里](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#installing-with-apt)的说明安装 **NVIDIA Container Toolkit**。其支持情况见[这里](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#nvidia-compute-software-support-on-wsl-2)。

    4.2 在 Docker Engine 的守护进程配置中添加 _nvidia_ 运行时（打开 _Docker Desktop_ -> _Change settings_ -> _Docker Engine_）。将以下内容加入配置：

    ```json
    "runtimes": {
        "nvidia": {
        "path": "nvidia-container-runtime",
        "runtimeArgs": []
    ```

    例如，完整的 Docker Engine 守护进程 JSON 配置如下：

    ```json
    {
      "builder": {
        "gc": {
          "defaultKeepStorage": "20GB",
          "enabled": true
        }
      },
      "experimental": false,
      "runtimes": {
        "nvidia": {
          "path": "nvidia-container-runtime",
          "runtimeArgs": []
        }
      }
    }
    ```

    然后重启 Docker Desktop。

5. 在终端中键入 `code .` 以在 VS Code 中打开项目。或者，您可以启动 VS Code 并选择要从 UI 中打开的项目。

6. 从左侧的 VS Code _Extensions_ 菜单安装 **Remote Development** 扩展。

7. 打开开发容器。

由于 `.devcontainer` 文件夹存在于主 `LLMs-from-scratch` 目录中（以 `.` 开头的文件夹可能在您的操作系统中不可见，具体取决于您的设置），VS Code 应该自动检测它并询问您是否要在 devcontainer 中打开该项目。如果没有，只需按 `Ctrl + Shift + P` 打开命令选项板并开始输入 `dev containers` 即可查看所有 DevContainer 特定选项的列表。


&nbsp;
> ⚠️ **关于以 root 身份运行的注意事项**
>
> 默认情况下，DevContainer 以 *root 用户* 身份运行。出于安全原因，通常不建议这样做，但为了本书设置的简单性，使用根配置，以便所有必需的包都干净地安装在容器内。
>
> 如果您尝试在容器内手动启动 Jupyter Lab，您可能会看到以下错误：
>
>   ```bash
>   Running as root is not recommended. Use --allow-root to bypass.
>   ```
>
>   在这种情况下，您可以运行：
>
>   ```bash
>   uv run jupyter lab --allow-root
>   ```
>
> - 将 VS Code 与 Jupyter 扩展一起使用时，通常不需要手动启动 Jupyter Lab。通过扩展打开Notebook应该可以开箱即用。
> - 喜欢更严格安全性的高级用户可以修改 `.devcontainer.json` 以设置非 root 用户，但这需要额外的配置，并且对于大多数用例来说不是必需的。



8. 选择**在容器中重新打开**。

Docker 现在将开始构建 `.devcontainer` 配置中指定的 Docker 映像（如果之前尚未构建），或者拉取该映像（如果可从注册表获取）。

整个过程是自动化的，可能需要几分钟，具体取决于您的系统和互联网速度。可以选择单击 VS Code 右下角的“启动 Dev 容器（显示日志）”来查看当前构建进度。

完成后，VS Code 将自动连接到容器并在新创建的 Docker 开发环境中重新打开项目。您将能够编写、执行和调试代码，就像在本地计算机上运行一样，但还具有 Docker 的隔离性和一致性的额外优势。

&nbsp;
> **警告：**
> 如果您在构建过程中遇到错误，这可能是因为您的计算机不支持 NVIDIA 容器工具包，因为您的计算机没有兼容的 GPU。在这种情况下，编辑 `devcontainer.json` 文件以删除 `"runArgs": ["--runtime=nvidia", "--gpus=all"],` 行并再次运行“重新打开开发容器”过程。

9. 完成了。

提取并构建映像后，您应该将项目安装在容器内，并安装所有软件包，准备进行开发。

<br>

<a id="uninstalling-the-docker-image"></a>
## 卸载 Docker 镜像

如果您不再打算使用 Docker 容器和映像，以下是卸载或删除它的说明。此过程不会从系统中删除 Docker 本身，而是清理特定于项目的 Docker 工件。

1. 列出所有 Docker 镜像以查找与您的 DevContainer 关联的镜像：

```bash
docker image ls
```

2. 使用镜像 ID 或名称删除 Docker 镜像：

```bash
docker image rm [IMAGE_ID_OR_NAME]
```

<br>

<a id="uninstalling-docker"></a>
## 卸载 Docker

如果您认为 Docker 不适合您并希望卸载它，请参阅[此处](https://docs.docker.com/desktop/uninstall/) 的官方文档，其中概述了适用于您的特定操作系统的步骤。
