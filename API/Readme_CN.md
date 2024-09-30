# Metabench API 模块

## 概述

**Metabench** 项目中的 `API` 目录包含了与不同提供商的多种 AI 语言模型交互的模块。这些模块提供了一个统一的接口，用于基准测试和评估这些模型在诸如 [HellaSwag](https://rowanzellers.com/hellaswag/) 等数据集上的表现。

## 目录结构

```
API/
├── ModelAPI.py
├── Gemini_family.py
├── OpenAI_family.py
├── Deepseek_family.py
└── __pycache__/
```

- `ModelAPI.py`: 定义了所有模型 API 的抽象基类。
- `Gemini_family.py`: 实现了与谷歌 Gemini 模型交互的功能。
- `OpenAI_family.py`: 实现了与 OpenAI 模型交互的功能。
- `Deepseek_family.py`: 实现了与 DeepSeek 模型交互的功能。
- `__pycache__/`: Python 编译后的缓存文件。

## 快速开始

### 前提条件

- **Python 3.7** 或更高版本
- 所需的 Python 包（详见 `requirements.txt`）

### 安装步骤

1. **克隆仓库**

   ```bash
   git clone https://github.com/yourusername/metabench.git
   cd metabench/API
   ```

2. **安装依赖**

   ```bash
   pip install -r requirements.txt
   ```

### 配置

在运行模块之前，确保您拥有各服务所需的 API 密钥：

- **OpenAI API 密钥**
- **谷歌 API 密钥**（用于 Gemini 模型）
- **DeepSeek API 密钥**

**重要提示**: 请勿在代码中硬编码 API 密钥。建议使用环境变量或不纳入版本控制的配置文件来管理 API 密钥。

#### 设置 API 密钥

- **环境变量**:

  ```bash
  export OPENAI_API_KEY='your_openai_api_key'
  export GEMINI_API_KEY='your_google_api_key'
  export DEEPSEEK_API_KEY='your_deepseek_api_key'
  ```

- **配置文件**:

  在 `config` 目录下创建 `api_keys.py` 文件：

  ```python
  # config/api_keys.py
  OPENAI_API_KEY = 'your_openai_api_key'
  GEMINI_API_KEY = 'your_google_api_key'
  DEEPSEEK_API_KEY = 'your_deepseek_api_key'
  ```

  确保将此文件添加到 `.gitignore` 中，以避免将敏感信息提交到版本控制系统。

## 使用方法

每个模块可以单独运行，以基准测试相应的模型。

### 基准测试 Gemini 模型

```bash
python Gemini_family.py
```

### 基准测试 OpenAI 模型

```bash
python OpenAI_family.py
```

### 基准测试 DeepSeek 模型

```bash
python Deepseek_family.py
```

## 模块说明

### ModelAPI.py

这是一个抽象基类，定义了所有模型 API 所共有的接口和方法。

#### 主要方法

- `get_single_inference(prompt: str)`: 抽象方法，用于从模型获取单个推理结果。
- `client()`: 抽象方法，用于初始化模型客户端。
- `batch_inference(batch_size=8, test=0)`: 处理批量推理。
- `generate_cot_prompt(curr_item)`: 根据当前数据集项生成提示。

#### 日志记录

每个模型都设置了自己的日志记录器，用于记录进度和错误。日志文件存储在 `log` 目录下。

### Gemini_family.py

实现了 `GeminiAPI` 类，用于与谷歌的 Gemini 模型进行交互。

#### 主要功能

- **客户端初始化**: 使用 `google.generativeai` 与 Gemini 模型交互。
- **API 密钥配置**: 安全读取 API 密钥。
- **错误处理**: 捕获并记录 API 调用中的异常。

#### 示例用法

```python
if __name__ == '__main__':
    logging.info('主程序启动。')
    dataset = Hellaswag_Dataset()
    gemini_pro = GeminiAPI(model_name="gemini-1.5-pro-latest", dataset=dataset)
    gemini_flash = GeminiAPI(model_name="gemini-1.5-flash-latest", dataset=dataset)

    gemini_flash.batch_inference(4)
    gemini_pro.batch_inference(4)
```

### OpenAI_family.py

实现了 `OpenAI_API` 类，用于与 OpenAI 的模型进行交互。

#### 主要功能

- **客户端初始化**: 使用 `requests` 库向 OpenAI 的 API 发送 HTTP 请求。
- **API 端点配置**: 根据模型名称配置 API 端点。
- **错误处理**: 捕获并记录 API 调用中的异常。

#### 示例用法

```python
if __name__ == '__main__':

    dataset = Hellaswag_Dataset()
    gpt4o = OpenAI_API(model_name="gpt4o", dataset=dataset)
    gpt4o_mini = OpenAI_API(model_name="gpt4o-mini", dataset=dataset)

    gpt4o_mini.batch_inference(4)
    gpt4o.batch_inference(4)
```

### Deepseek_family.py

实现了 `DeepSeekAPI` 类，用于与 DeepSeek 的模型进行交互。

#### 主要功能

- **客户端初始化**: 使用带有自定义基础 URL 的 `openai` 库与 DeepSeek 的 API 交互。
- **API 密钥配置**: 安全读取 API 密钥。
- **多进程处理**: 使用多进程并行运行多个模型的推理任务。

#### 示例用法

```python
if __name__ == '__main__':
    logging.info('主程序启动。')
    dataset = Hellaswag_Dataset()
    deepseek_coder = DeepSeekAPI(model_name="deepseek-coder", dataset=dataset)
    deepseek_chat = DeepSeekAPI(model_name="deepseek-chat", dataset=dataset)

    # 创建并启动进程
    p1 = multiprocessing.Process(target=deepseek_coder.batch_inference)
    p2 = multiprocessing.Process(target=deepseek_chat.batch_inference)
    p1.start()
    p2.start()

    # 等待进程完成
    p1.join()
    p2.join()

    logging.info('主程序完成。')
```

## 数据集集成

所有模块设计用于与 HellaSwag 数据集配合使用，以进行基准测试。

- **数据集类**: `Hellaswag_Dataset`（位于 `Benchmark/Hellaswag.py`）
- **功能**:
  - 加载和预处理数据集。
  - 提供生成提示和提取答案的方法。

确保您在 `Server` 配置中指定的适当目录下拥有 HellaSwag 数据集。

## 日志记录与结果

- **日志记录**: 每个模块将其活动记录到 `log` 目录下的文件中。
- **结果保存**: 输出结果保存在数据集基础路径下的 `result` 目录中。每个模型的结果保存在命名为 `{model_name}_res.json` 的 JSON 文件中。

### 结果内容

- `guid`: 样本的唯一标识符。
- `pred`: 模型的预测结果。
- `is_equal`: 指示预测是否与标签匹配（1 表示正确，0 表示错误）。
- `model_outputs`: 模型的原始输出。

### 准确率文件

一个文本文件 `{model_name}.txt` 包含了平均准确率。

## 最佳实践

- **API 密钥安全**: 始终确保 API 密钥的安全。避免将其提交到版本控制系统中。
- **错误处理**: 代码包含 try-except 块，以优雅地处理异常情况。
- **资源管理**: 在运行批量推理时，请注意 API 速率限制和计算资源的使用。

## 贡献

欢迎贡献！请按照以下步骤操作：

1. Fork 仓库。
2. 创建新分支 (`git checkout -b feature/your-feature`)。
3. 提交您的更改 (`git commit -am '添加某功能'`)。
4. 推送到分支 (`git push origin feature/your-feature`)。
5. 打开 Pull Request。

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](../LICENSE) 文件。

## 致谢

- **OpenAI** 提供的语言模型和 API。
- **谷歌** 提供的 Gemini 模型。
- **DeepSeek** 提供的 AI 模型。
- **HellaSwag 数据集** 由 Rowan Zellers 及其合作者创建。
- **贡献者**: 感谢所有为本项目做出贡献的人。

---

**免责声明**: 本项目仅用于教育和研究目的。使用各 API 提供商的服务时，请确保遵守其服务条款和使用政策。