# Metabench Benchmark Module

## Overview

The `Benchmark` directory in the **Metabench** project contains modules responsible for managing and processing datasets used for benchmarking AI models. Currently, it includes support for the [HellaSwag](https://rowanzellers.com/hellaswag/) dataset, which is utilized to evaluate the commonsense reasoning capabilities of various AI models.

## 目录结构

```
Benchmark/
├── Benchmarks.py
├── Hellaswag.py
└── __pycache__/
    ├── Benchmarks.cpython-311.pyc
    └── Hellaswag.cpython-311.pyc
```

- `Benchmarks.py`: Defines the abstract base class `Benchmarks` that outlines the structure and essential methods for handling different benchmarks.
- `Hellaswag.py`: Implements the `Hellaswag_Dataset` class, which manages the loading, preprocessing, and prompt generation for the HellaSwag dataset.
- `__pycache__/`: Contains Python compiled cache files for the Benchmark modules.

## 快速开始

### 前提条件

- **Python 3.7** 或更高版本
- 已安装 **Metabench API 模块**，以便与 `Benchmark` 模块交互
- 所需的 Python 包（详见 `requirements.txt`）

### 安装步骤

1. **克隆仓库**

   ```bash
   git clone https://github.com/yourusername/metabench.git
   cd metabench/Benchmark
   ```

2. **安装依赖**

   ```bash
   pip install -r ../requirements.txt
   ```

### 配置

在运行 Benchmark 模块之前，确保已正确配置服务器路径和数据集路径。这些配置通常在 `config/Servers.py` 中进行。

#### 设置数据集路径

确保 HellaSwag 数据集已下载并放置在 `Benchmark/dataset/` 目录下。数据集文件应命名为：

- `hellaswag_train.jsonl`
- `hellaswag_val.jsonl`
- `hellaswag_test.jsonl`

## 使用方法

### 运行数据集检查

在执行模型推理之前，可以运行以下脚本来检查现有结果并确定需要处理的未完成问题：

```bash
python Hellaswag.py
```

### 运行基准测试

要对特定模型运行基准测试，请确保相应的模型 API 模块（如 `API/Gemini_family.py`）已正确配置并运行。

## 模块说明

### Benchmarks.py

这是一个抽象基类，定义了处理不同基准测试所需的接口和方法。

#### 主要方法

- `load_data(data_path)`: 抽象方法，用于从指定路径加载数据。
- `generate_prompt(init_path, curr, k=1)`: 抽象方法，用于根据当前数据项生成提示。
- `self_check(result_path, model_name)`: 抽象方法，用于检查模型输出的完整性。
- `answer_extract(text)`: 抽象方法，用于从模型输出中提取答案。
- `eliminate_redundant()`: 消除结果中的冗余项，确保每个问题只有一个结果。
- `check_model_output()`: 检查模型输出，移除无效或缺失的结果。

#### 日志记录

每个基准测试都设置了自己的日志记录器，用于记录进度和错误。日志文件存储在 `log` 目录下。

### Hellaswag.py

实现了 `Hellaswag_Dataset` 类，负责管理 HellaSwag 数据集的加载、预处理和提示生成。

#### 主要功能

- **数据加载**: 从 JSONL 文件中加载训练、验证和测试数据。
- **提示生成**: 根据当前数据项和初始化提示生成模型输入。
- **自检功能**: 检查模型输出文件，确定需要回答的未完成问题。
- **答案提取**: 从模型生成的文本中提取答案选择。

#### 示例用法

```python
if __name__ == '__main__':
    Hellaswag_Dataset = Hellaswag_Dataset()
    Hellaswag_Dataset.check_model_output()
```

## 数据集集成

当前支持的主要数据集是 [HellaSwag](https://rowanzellers.com/hellaswag/)，一个用于评估模型常识推理能力的基准数据集。

- **数据集类**: `Hellaswag_Dataset`（位于 `Hellaswag.py`）
- **功能**:
  - 加载和预处理数据集。
  - 提供生成提示和提取答案的方法。
  - 检查和管理模型输出的完整性。

## 日志记录与结果

- **日志记录**: 每个基准测试模块将其活动记录到 `log` 目录下的文件中。
- **结果保存**: 输出结果保存在 `results` 目录中，每个模型的结果保存在命名为 `{model_name}_res.json` 的 JSON 文件中。

### 结果内容

- `guid`: 样本的唯一标识符。
- `pred`: 模型的预测结果。
- `is_equal`: 指示预测是否与标签匹配（1 表示正确，0 表示错误）。
- `model_outputs`: 模型的原始输出。

### 准确率文件

一个文本文件 `{model_name}.txt` 包含了平均准确率。

## 最佳实践

- **数据集准备**: 确保 HellaSwag 数据集已正确下载并放置在指定目录。
- **日志监控**: 定期检查日志文件以监控基准测试的进度和潜在错误。
- **结果验证**: 使用 `eliminate_redundant` 和 `check_model_output` 方法确保结果的准确性和完整性。
- **资源管理**: 在运行批量推理时，注意 API 速率限制和计算资源的使用，以避免过载或中断。

## 贡献

欢迎贡献！请按照以下步骤操作：

1. Fork 仓库。
2. 创建新分支 (`git checkout -b feature/your-feature`)。
3. 提交您的更改 (`git commit -am '添加某功能'`)。
4. 推送到分支 (`git push origin feature/your-feature`)。
5. 打开 Pull Request。

## License

本项目采用 MIT 许可证。详见 [LICENSE](../LICENSE) 文件。

## 致谢

- **HellaSwag 数据集** 由 Rowan Zellers 及其合作者创建。
- **Metabench 项目贡献者**: 感谢所有为本项目做出贡献的人。

---

**免责声明**: 本项目仅用于教育和研究目的。使用各数据集和 API 提供商的服务时，请确保遵守其服务条款和使用政策。

---

# Metabench Benchmark Module

## Overview

The `Benchmark` directory in the **Metabench** project contains modules responsible for managing and processing datasets used for benchmarking AI models. Currently, it includes support for the [HellaSwag](https://rowanzellers.com/hellaswag/) dataset, which is utilized to evaluate the commonsense reasoning capabilities of various AI models.

## Directory Structure

```
Benchmark/
├── Benchmarks.py
├── Hellaswag.py
└── __pycache__/
    ├── Benchmarks.cpython-311.pyc
    └── Hellaswag.cpython-311.pyc
```

- `Benchmarks.py`: Defines the abstract base class `Benchmarks` that outlines the structure and essential methods for handling different benchmarks.
- `Hellaswag.py`: Implements the `Hellaswag_Dataset` class, which manages the loading, preprocessing, and prompt generation for the HellaSwag dataset.
- `__pycache__/`: Contains Python compiled cache files for the Benchmark modules.

## Getting Started

### Prerequisites

- **Python 3.7** or higher
- **Metabench API Module** installed, to interact with the `Benchmark` modules
- Required Python packages (listed in `requirements.txt`)

### Installation Steps

1. **Clone the Repository**

   ```bash
   git clone https://github.com/yourusername/metabench.git
   cd metabench/Benchmark
   ```

2. **Install Dependencies**

   ```bash
   pip install -r ../requirements.txt
   ```

### Configuration

Before running the Benchmark modules, ensure that the server paths and dataset paths are correctly configured. These configurations are typically set in `config/Servers.py`.

#### Setting Up Dataset Path

Ensure that the HellaSwag dataset is downloaded and placed in the `Benchmark/dataset/` directory. The dataset files should be named as:

- `hellaswag_train.jsonl`
- `hellaswag_val.jsonl`
- `hellaswag_test.jsonl`

## Usage

### Run Dataset Check

Before performing model inference, you can run the following script to check existing results and identify unanswered questions:

```bash
python Hellaswag.py
```

### Run Benchmark

To run a benchmark for a specific model, ensure that the corresponding model API module (e.g., `API/Gemini_family.py`) is properly configured and running.

## Module Descriptions

### Benchmarks.py

This is an abstract base class that defines the interface and methods required for handling different benchmarks.

#### Key Methods

- `load_data(data_path)`: Abstract method to load data from the specified path.
- `generate_prompt(init_path, curr, k=1)`: Abstract method to generate prompts based on the current data item.
- `self_check(result_path, model_name)`: Abstract method to verify the completeness of model outputs.
- `answer_extract(text)`: Abstract method to extract answers from model outputs.
- `eliminate_redundant()`: Removes redundant entries in the results to ensure each question has only one result.
- `check_model_output()`: Checks model outputs and removes invalid or missing results.

#### Logging

Each benchmark sets up its own logger to record progress and errors. Log files are stored in the `log` directory.

### Hellaswag.py

Implements the `Hellaswag_Dataset` class, responsible for managing the loading, preprocessing, and prompt generation for the HellaSwag dataset.

#### Key Features

- **Data Loading**: Loads training, validation, and test data from JSONL files.
- **Prompt Generation**: Generates model inputs based on the current data item and initial prompts.
- **Self-Check Functionality**: Checks existing result files to identify unanswered questions.
- **Answer Extraction**: Extracts answer choices from the model-generated text.

#### Example Usage

```python
if __name__ == '__main__':
    Hellaswag_Dataset = Hellaswag_Dataset()
    Hellaswag_Dataset.check_model_output()
```

## Dataset Integration

Currently supported dataset is [HellaSwag](https://rowanzellers.com/hellaswag/), a benchmark dataset designed to evaluate the commonsense reasoning abilities of AI models.

- **Dataset Class**: `Hellaswag_Dataset` (located in `Hellaswag.py`)
- **Functionality**:
  - Loads and preprocesses the dataset.
  - Provides methods for generating prompts and extracting answers.
  - Checks and manages the completeness of model outputs.

Ensure that the HellaSwag dataset is available in the appropriate directory as specified in the `Server` configuration.

## Logging and Results

- **Logging**: Each benchmark module logs its activities to files in the `log` directory.
- **Results Saving**: Output results are saved in the `results` directory. Each model's results are saved in a JSON file named `{model_name}_res.json`.

### Result Contents

- `guid`: Unique identifier for the sample.
- `pred`: Model's prediction.
- `is_equal`: Indicator if the prediction matches the label (1 for correct, 0 for incorrect).
- `model_outputs`: Raw output from the model.

### Accuracy File

A text file `{model_name}.txt` contains the average accuracy.

## Best Practices

- **Dataset Preparation**: Ensure the HellaSwag dataset is correctly downloaded and placed in the specified directory.
- **Log Monitoring**: Regularly check log files to monitor the progress and identify potential errors.
- **Result Validation**: Use the `eliminate_redundant` and `check_model_output` methods to ensure the accuracy and completeness of results.
- **Resource Management**: Be mindful of API rate limits and compute resource usage when running batch inferences.

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository.
2. Create a new branch (`git checkout -b feature/your-feature`).
3. Commit your changes (`git commit -am 'Add some feature'`).
4. Push to the branch (`git push origin feature/your-feature`).
5. Open a Pull Request.

## License

This project is licensed under the MIT License. See the [LICENSE](../LICENSE) file for details.

## Acknowledgments

- **HellaSwag Dataset** by Rowan Zellers and collaborators.
- **Metabench Project Contributors**: Thank you to everyone who has contributed to this project.

---

**Disclaimer**: This project is for educational and research purposes only. Please ensure compliance with the terms and conditions of each dataset and API provider when using their services.