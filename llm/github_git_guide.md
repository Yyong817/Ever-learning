# GitHub 与 Git 详细操作指南

## 1. 什么是 Git 和 GitHub

很多初学者会把 **Git** 和 **GitHub** 混在一起，但它们其实不是一回事。

### 1.1 Git 是什么

Git 是一个 **分布式版本控制工具**。

它主要用来做下面这些事情：

- 记录代码或文件的修改历史
- 让你随时回退到之前的某个版本
- 方便多人协作开发
- 管理不同分支上的开发内容
- 合并不同人的修改结果

你可以把 Git 理解成一个“会记账的文件管理系统”。

它会告诉你：

- 哪些文件改了
- 改了什么
- 是谁改的
- 什么时候改的
- 改完之后如何回退

### 1.2 GitHub 是什么

GitHub 是一个 **基于 Git 的代码托管平台**。

它的作用是：

- 帮你把 Git 仓库放到云端
- 方便团队共享项目
- 提供可视化网页界面查看代码
- 支持 Pull Request、Issue、Actions、Wiki 等协作功能
- 方便开源项目管理和团队开发

一句话理解：

- **Git**：负责“版本管理”
- **GitHub**：负责“在线托管和团队协作”

---

## 2. GitHub 常见概念

在正式操作之前，先熟悉一些基础概念。

### 2.1 Repository（仓库）

仓库就是一个项目的存放空间。

一个仓库里面通常包含：

- 项目代码
- 文档
- 配置文件
- 提交历史
- 分支信息

### 2.2 Commit（提交）

Commit 就是一次版本快照。

你可以把它理解为：

> “我把当前修改保存成一个可追踪的版本。”

每次 commit 都应该配一个清楚的说明，比如：

```bash
git commit -m "fix: 修复登录页面按钮失效问题"
```

### 2.3 Branch（分支）

分支用于隔离开发内容。

常见场景：

- `main`：主分支，通常保存稳定版本
- `dev`：开发分支
- `feature/xxx`：功能开发分支
- `fix/xxx`：修复分支

### 2.4 Merge（合并）

Merge 是把一个分支的修改合并到另一个分支中。

### 2.5 Clone（克隆）

Clone 是把远程仓库完整复制到本地。

### 2.6 Push（推送）

Push 是把本地提交上传到远程仓库。

### 2.7 Pull（拉取）

Pull 是把远程仓库最新内容拉到本地并合并。

### 2.8 Pull Request（PR）

PR 是 GitHub 上最常见的协作方式。

开发者通常会：

1. 新建分支开发
2. 提交代码到自己的分支
3. 发起 Pull Request
4. 由别人审核代码
5. 审核通过后合并到主分支

### 2.9 Fork

Fork 是把别人的仓库复制一份到你自己的 GitHub 账号下。

常用于参与开源项目。

---

## 3. 使用 Git 和 GitHub 前的准备工作

## 3.1 安装 Git

安装完成后，在终端输入：

```bash
git --version
```

如果能看到版本号，说明安装成功。

### 3.2 配置用户名和邮箱

第一次使用 Git，通常先配置身份信息：

```bash
git config --global user.name "你的名字"
git config --global user.email "你的邮箱"
```

查看配置：

```bash
git config --global --list
```

这里的邮箱最好和 GitHub 账号绑定邮箱一致。

### 3.3 配置默认编辑器（可选）

```bash
git config --global core.editor "vim"
```

或者：

```bash
git config --global core.editor "code --wait"
```

### 3.4 查看 Git 配置

```bash
git config --list
```

---

## 4. GitHub 账号与仓库基本操作

## 4.1 注册 GitHub 账号

在 GitHub 官网注册账号后，你就可以：

- 创建仓库
- 上传代码
- 收藏项目
- Fork 项目
- 提交 Issue 和 PR

## 4.2 创建一个新仓库

在 GitHub 页面创建仓库时，常见选项包括：

- **Repository name**：仓库名称
- **Description**：仓库说明
- **Public / Private**：公开 / 私有
- **Add a README file**：初始化说明文档
- **Add .gitignore**：忽略不需要提交的文件
- **Choose a license**：开源许可证

### 4.3 仓库公开和私有的区别

#### Public

- 所有人都能看到
- 常用于开源项目

#### Private

- 只有你和授权成员可见
- 常用于个人项目或企业项目

---

## 5. 本地 Git 仓库的基本使用

## 5.1 初始化本地仓库

如果你本地已有一个项目文件夹，想让它受 Git 管理：

```bash
git init
```

执行后，当前目录会多一个隐藏目录 `.git`，它用于保存 Git 的版本信息。

### 5.2 查看仓库状态

```bash
git status
```

这是最常用的命令之一。

它会告诉你：

- 当前在哪个分支
- 哪些文件被修改了
- 哪些文件还没加入暂存区
- 哪些文件已经准备提交

### 5.3 添加文件到暂存区

添加单个文件：

```bash
git add 文件名
```

添加当前目录下所有修改：

```bash
git add .
```

### 5.4 提交到本地仓库

```bash
git commit -m "写清楚本次提交的说明"
```

例如：

```bash
git commit -m "feat: 新增用户注册功能"
```

### 5.5 查看提交历史

```bash
git log
```

更简洁一点：

```bash
git log --oneline
```

### 5.6 查看文件差异

查看工作区和暂存区差异：

```bash
git diff
```

查看已暂存但未提交的差异：

```bash
git diff --cached
```

---

## 6. Git 的三区概念

理解 Git 时，一个非常重要的知识点是“三区”。

### 6.1 工作区（Working Directory）

就是你正在编辑文件的目录。

### 6.2 暂存区（Staging Area / Index）

就是你通过 `git add` 放进去、准备提交的区域。

### 6.3 本地仓库（Local Repository）

就是执行 `git commit` 后，真正保存版本历史的地方。

典型流程：

```text
工作区 -> git add -> 暂存区 -> git commit -> 本地仓库
```

---

## 7. GitHub 与本地仓库关联

如果你在 GitHub 上已经创建了一个仓库，现在要把本地项目推上去。

## 7.1 添加远程仓库

```bash
git remote add origin 仓库地址
```

例如：

```bash
git remote add origin https://github.com/yourname/demo.git
```

查看远程仓库：

```bash
git remote -v
```

### 7.2 第一次推送到 GitHub

```bash
git push -u origin main
```

如果你的默认分支是 `master`，则写成：

```bash
git push -u origin master
```

`-u` 的作用是建立本地分支和远程分支的跟踪关系。以后再推送时，直接：

```bash
git push
```

就可以了。

---

## 8. 从 GitHub 下载仓库到本地

## 8.1 克隆仓库

```bash
git clone 仓库地址
```

例如：

```bash
git clone https://github.com/yourname/demo.git
```

克隆后你会得到：

- 项目文件
- 完整提交历史
- 分支信息
- 远程仓库关联

---

## 9. Git 常规日常操作流程

这是最重要的一部分，也是实际开发中最常用的操作流程。

## 9.1 单人开发最常见流程

### 第一步：进入项目目录

```bash
cd 项目目录
```

### 第二步：查看状态

```bash
git status
```

### 第三步：编辑代码

修改你的文件。

### 第四步：查看修改内容

```bash
git diff
```

### 第五步：加入暂存区

```bash
git add .
```

### 第六步：提交

```bash
git commit -m "本次修改说明"
```

### 第七步：推送到 GitHub

```bash
git push
```

这就是一个最基础的日常开发闭环。

---

## 10. 分支操作指南

分支是 Git 最核心的能力之一。

## 10.1 查看分支

查看本地分支：

```bash
git branch
```

查看本地和远程分支：

```bash
git branch -a
```

## 10.2 创建分支

```bash
git branch 分支名
```

例如：

```bash
git branch feature/login
```

## 10.3 切换分支

```bash
git checkout 分支名
```

例如：

```bash
git checkout feature/login
```

### 新版推荐写法

```bash
git switch 分支名
```

## 10.4 创建并切换到新分支

老写法：

```bash
git checkout -b feature/login
```

新写法：

```bash
git switch -c feature/login
```

## 10.5 合并分支

例如，你在 `feature/login` 开发完成后，要合并到 `main`：

```bash
git checkout main
git merge feature/login
```

或者：

```bash
git switch main
git merge feature/login
```

## 10.6 删除分支

删除本地分支：

```bash
git branch -d feature/login
```

强制删除：

```bash
git branch -D feature/login
```

删除远程分支：

```bash
git push origin --delete feature/login
```

---

## 11. Pull、Fetch、Push 的区别

这是初学者经常搞混的内容。

## 11.1 git fetch

```bash
git fetch
```

作用：

- 只从远程下载最新内容
- 不自动合并到当前分支

适合想先看看远程改了什么的人。

## 11.2 git pull

```bash
git pull
```

作用：

- 从远程下载最新内容
- 自动尝试合并到当前分支

可以理解为：

```text
git pull = git fetch + git merge
```

## 11.3 git push

```bash
git push
```

作用：

- 把本地提交上传到远程仓库

---

## 12. 团队协作的标准开发流程

多人开发时，不建议所有人都直接在 `main` 上修改。

比较规范的流程是：

1. 从主分支拉最新代码
2. 创建自己的功能分支
3. 在功能分支开发
4. 本地测试通过
5. 推送到远程分支
6. 在 GitHub 发起 Pull Request
7. 代码评审通过后再合并到主分支

### 示例流程

```bash
git checkout main
git pull origin main
git checkout -b feature/search
# 开发代码
git add .
git commit -m "feat: 新增搜索功能"
git push -u origin feature/search
```

然后到 GitHub 页面发起 PR。

---

## 13. Pull Request（PR）详细说明

PR 是 GitHub 协作的核心功能。

## 13.1 什么是 PR

PR 就是在 GitHub 上提交一个“请求”：

> “我已经在分支上完成了修改，请你审核并合并到目标分支。”

## 13.2 PR 的常见流程

1. 开发者推送代码到自己的分支
2. 在 GitHub 上点击 `Compare & pull request`
3. 填写标题和描述
4. 指定审查人
5. 审查代码
6. 讨论修改意见
7. 审查通过后合并

## 13.3 PR 标题怎么写

建议清楚说明本次修改做了什么，例如：

- `feat: add user login api`
- `fix: 修复订单页分页异常`
- `docs: 更新安装文档`

## 13.4 PR 描述可以写什么

一般可以写：

- 修改目的
- 修改内容
- 测试结果
- 影响范围
- 是否有已知问题

---

## 14. Fork 工作流

如果你想参与别人维护的开源仓库，通常没有直接写权限，这时就要用 Fork。

## 14.1 Fork 的流程

1. 在 GitHub 上 Fork 对方仓库到你自己的账号
2. 把你 Fork 后的仓库 clone 到本地
3. 创建分支开发
4. 提交并 push 到你自己的 GitHub 仓库
5. 向原仓库发起 Pull Request

---

## 15. Git 冲突与冲突解决

当两个人修改了同一个文件的同一部分内容，Git 在合并时可能产生冲突。

## 15.1 冲突出现的典型场景

- 你和同事同时修改同一行代码
- 你本地修改较久，没有及时 pull 最新代码
- 合并两个分支时改动区域重叠

## 15.2 冲突文件的样子

冲突时，文件中通常会出现类似内容：

```text
<<<<<<< HEAD
这是你当前分支的内容
=======
这是另一个分支的内容
>>>>>>> feature/test
```

## 15.3 解决冲突的步骤

### 第一步：打开冲突文件

人工判断到底保留哪部分内容。

### 第二步：删除冲突标记

把 `<<<<<<<`、`=======`、`>>>>>>>` 这些标记删掉。

### 第三步：重新加入暂存区

```bash
git add 冲突文件
```

### 第四步：完成提交

```bash
git commit -m "fix: 解决分支合并冲突"
```

---

## 16. 回退与撤销操作

这是 Git 中非常重要也非常容易出错的部分。

## 16.1 撤销工作区修改

如果某个文件改乱了，但还没 add：

```bash
git checkout -- 文件名
```

新版推荐：

```bash
git restore 文件名
```

## 16.2 取消暂存

如果你已经 `git add` 了，但还不想提交：

```bash
git reset HEAD 文件名
```

新版推荐：

```bash
git restore --staged 文件名
```

## 16.3 回退到上一次提交

```bash
git reset --soft HEAD~1
```

含义：

- 回退 commit
- 保留修改内容在暂存区或工作区

如果想连暂存也去掉：

```bash
git reset --mixed HEAD~1
```

如果想连工作区内容也一起丢掉：

```bash
git reset --hard HEAD~1
```

**注意：`--hard` 很危险，会直接丢失未保存修改。**

## 16.4 用 revert 撤销一个提交

如果一个提交已经 push 到远程，不建议直接 reset 改历史，可以用：

```bash
git revert 提交ID
```

它会生成一个“反向提交”，更适合团队协作。

---

## 17. 查看历史与定位问题

## 17.1 查看简洁历史

```bash
git log --oneline
```

## 17.2 图形化查看分支历史

```bash
git log --oneline --graph --decorate --all
```

## 17.3 查看某个文件是谁改的

```bash
git blame 文件名
```

这在定位 bug 来源时很有帮助。

---

## 18. .gitignore 的作用

`.gitignore` 用来告诉 Git：

> 哪些文件不要提交到仓库。

常见不提交的内容：

- 编译生成文件
- 日志文件
- 缓存文件
- 临时文件
- 虚拟环境
- 密钥和敏感配置

示例：

```gitignore
__pycache__/
*.pyc
.env
venv/
node_modules/
.DS_Store
```

---

## 19. README.md 的作用

`README.md` 是仓库的说明书。

一个好的 README 一般包含：

- 项目介绍
- 安装方式
- 使用方法
- 目录结构
- 示例
- 常见问题
- 联系方式或贡献说明

这是 GitHub 仓库的门面。

---

## 20. SSH 和 HTTPS 的区别

GitHub 连接远程仓库时，常见有两种方式。

## 20.1 HTTPS

示例：

```bash
https://github.com/yourname/demo.git
```

特点：

- 简单直接
- 适合初学者
- 某些情况下 push 时需要认证

## 20.2 SSH

示例：

```bash
git@github.com:yourname/demo.git
```

特点：

- 配置好密钥后更方便
- push/pull 不用反复输入账号信息
- 更适合长期开发

---

## 21. GitHub SSH 配置流程

## 21.1 生成 SSH 密钥

```bash
ssh-keygen -t ed25519 -C "你的邮箱"
```

一路回车即可。

## 21.2 查看公钥

```bash
cat ~/.ssh/id_ed25519.pub
```

把输出内容复制下来。

## 21.3 添加到 GitHub

进入 GitHub 设置：

- Settings
- SSH and GPG keys
- New SSH key
- 粘贴公钥

## 21.4 测试连接

```bash
ssh -T git@github.com
```

如果显示欢迎信息，说明 SSH 配置成功。

---

## 22. GitHub 常见网页操作

## 22.1 上传文件

在仓库页面可以直接上传文件，但更推荐使用 Git 命令进行版本管理。

## 22.2 编辑文件

GitHub 网页可以直接编辑文本文件，适合改 README 或小文档。

## 22.3 提 Issue

Issue 用来：

- 提 bug
- 提需求
- 做任务跟踪
- 讨论方案

## 22.4 Star

Star 表示收藏仓库。

## 22.5 Watch

Watch 表示订阅仓库动态。

## 22.6 Release

Release 用来发布项目版本。

例如：

- v1.0.0
- v1.1.0
- v2.0.0

---

## 23. GitHub 常见权限概念

GitHub 仓库中常见角色包括：

- **Owner**：拥有者
- **Admin**：管理员
- **Write**：可写权限
- **Read**：只读权限
- **Maintain / Triage**：协作管理相关权限

在团队项目中，不同成员权限不同。

---

## 24. Git 常见命令速查表

### 24.1 初始化仓库

```bash
git init
```

### 24.2 克隆仓库

```bash
git clone 仓库地址
```

### 24.3 查看状态

```bash
git status
```

### 24.4 添加文件

```bash
git add .
```

### 24.5 提交

```bash
git commit -m "提交说明"
```

### 24.6 查看日志

```bash
git log --oneline
```

### 24.7 推送

```bash
git push
```

### 24.8 拉取

```bash
git pull
```

### 24.9 获取远程更新

```bash
git fetch
```

### 24.10 查看分支

```bash
git branch
```

### 24.11 创建并切换分支

```bash
git switch -c 新分支名
```

### 24.12 合并分支

```bash
git merge 分支名
```

### 24.13 删除分支

```bash
git branch -d 分支名
```

### 24.14 查看远程仓库

```bash
git remote -v
```

### 24.15 撤销工作区修改

```bash
git restore 文件名
```

### 24.16 取消暂存

```bash
git restore --staged 文件名
```

---

## 25. 一个完整的实战示例

下面给出一个从零开始的 Git + GitHub 示例。

## 25.1 本地新建项目

```bash
mkdir demo_project
cd demo_project
```

## 25.2 初始化 Git

```bash
git init
```

## 25.3 创建 README 文件

```bash
echo "# Demo Project" > README.md
```

## 25.4 查看状态

```bash
git status
```

## 25.5 添加并提交

```bash
git add .
git commit -m "init: 初始化项目"
```

## 25.6 在 GitHub 创建仓库

假设仓库地址为：

```bash
https://github.com/yourname/demo_project.git
```

## 25.7 关联远程仓库

```bash
git remote add origin https://github.com/yourname/demo_project.git
```

## 25.8 推送到远程

```bash
git branch -M main
git push -u origin main
```

## 25.9 后续继续开发

```bash
# 修改文件
git add .
git commit -m "feat: 增加新功能"
git push
```

---

## 26. 常见错误与排查方法

## 26.1 push 被拒绝

常见原因：

- 远程分支比本地更新
- 你没有先 pull
- 权限不足

处理思路：

```bash
git pull --rebase origin main
# 解决冲突后再 push
git push
```

## 26.2 not a git repository

说明你当前目录不是 Git 仓库。

解决方法：

- 进入正确项目目录
- 或执行 `git init`

## 26.3 Authentication failed

说明认证失败。

可能原因：

- 账号密码方式不再适用
- token 配置错误
- SSH 密钥没配置好

## 26.4 merge conflict

说明合并冲突，需要人工处理。

## 26.5 detached HEAD

说明你当前不在正常分支上，而是直接检出了某个历史提交。

如果你要继续开发，通常应该新建分支：

```bash
git switch -c 临时分支名
```

---

## 27. 初学者使用 Git 的建议

### 27.1 提交信息要写清楚

不要总写：

```text
update
modify
change
```

更推荐：

```text
feat: 新增用户登录功能
fix: 修复图像加载失败问题
docs: 更新安装说明
refactor: 重构数据预处理模块
```

### 27.2 小步提交

不要攒很多修改一次性提交。

更好的方式是：

- 完成一个小功能
- 提交一次
- 保持提交历史清晰

### 27.3 提交前先看 status 和 diff

养成习惯：

```bash
git status
git diff
```

这样能减少误提交。

### 27.4 不要把敏感信息提交到仓库

例如：

- 密码
- token
- API key
- 数据库配置
- 私钥

这些内容应该写进 `.gitignore` 或放到环境变量里。

### 27.5 合并前先拉最新代码

多人协作时，开发前最好先：

```bash
git pull
```

避免后面冲突过多。

---

## 28. 推荐的 Git 提交信息规范

一个常见规范是：

```text
类型: 简短说明
```

常见类型：

- `feat`：新功能
- `fix`：修复 bug
- `docs`：文档修改
- `style`：格式调整，不影响逻辑
- `refactor`：重构
- `test`：测试相关
- `chore`：杂项修改

示例：

```text
feat: 增加图像增强模块
fix: 修复推理阶段维度错误
docs: 补充项目使用说明
```

---

## 29. 最常见的 Git 日常工作模板

你可以把下面这个流程记住。

### 29.1 每天开始开发前

```bash
git pull
```

### 29.2 开发中

```bash
git status
git diff
```

### 29.3 完成一个阶段后

```bash
git add .
git commit -m "本阶段修改说明"
```

### 29.4 提交到远程

```bash
git push
```

### 29.5 开新功能

```bash
git switch -c feature/xxx
```

### 29.6 开发完成后合并

```bash
git switch main
git pull
git merge feature/xxx
git push
```

---

## 30. 总结

如果你只记最核心的内容，可以记住下面这条主线：

### Git 的核心主线

```text
修改文件 -> git status -> git add -> git commit -> git push
```

### 多人协作的核心主线

```text
先 pull 最新代码 -> 新建分支开发 -> 提交 commit -> push 到远程分支 -> 发起 PR -> 审核后合并
```

### GitHub 的核心作用

GitHub 不只是“放代码的网站”，它更是一个：

- 代码托管平台
- 协作平台
- 项目管理平台
- 开源社区平台

---

## 31. 附：适合初学者记忆的最小命令集合

```bash
git init
git clone 仓库地址
git status
git add .
git commit -m "说明"
git pull
git push
git branch
git switch -c 新分支
git merge 分支名
git log --oneline
git restore 文件名
```

把这一组命令掌握住，你就已经能完成绝大多数日常 Git 操作。
