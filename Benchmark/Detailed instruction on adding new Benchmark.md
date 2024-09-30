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

---

# Metabench Benchmark 模块

## 概述

**Metabench** 项目中的 `Benchmark` 目录包含了用于管理和处理用于基准测试 AI 模型的数据集的模块。目前，它支持 [HellaSwag](https://rowanzellers.com/hellaswag/) 数据集，该数据集用于评估各种 AI 模型的常识推理能力。

## Directory Structure / 目录结构

```
Benchmark/
├── Benchmarks.py
├── Hellaswag.py
└── __pycache__/
    ├── Benchmarks.cpython-311.pyc
    └── Hellaswag.cpython-311.pyc
```

- `Benchmarks.py`: 定义了抽象基类 `Benchmarks`，概述了处理不同基准测试的结构和基本方法。
- `Hellaswag.py`: 实现了 `Hellaswag_Dataset` 类，负责管理 HellaSwag 数据集的加载、预处理和提示生成。
- `__pycache__/`: 包含 Benchmark 模块的 Python 编译缓存文件。

---

# 模块说明

### Benchmarks.py

这是一个抽象基类，定义了处理不同基准测试所需的接口和方法。

#### 主要方法

- `load_data(data_path)`: 抽象方法，用于从指定路径加载数据。
- `generate_prompt(init_path, curr, k=1)`: 抽象方法，用于根据当前数据项生成提示。
- `self_check(result_path, model_name)`: 抽象方法，用于验证模型输出的完整性。
- `answer_extract(text)`: 抽象方法，用于从模型输出中提取答案。
- `eliminate_redundant()`: 移除结果中的冗余项，确保每个问题只有一个结果。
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

---

## Adding a New Benchmark / 添加新基准的步骤

### Introduction / 简介

To add a new benchmark to the Metabench project, you need to create a new dataset class that inherits from the `Benchmarks` abstract base class and implement the required methods. This guide provides detailed instructions on how to achieve this.

要向 Metabench 项目添加一个新的基准测试，您需要创建一个继承自 `Benchmarks` 抽象基类的新数据集类，并实现所需的方法。本指南提供了详细的步骤说明。

### Step 1: Create a New Dataset Class / 步骤 1：创建一个新的数据集类

1. **Create a New Python File**

   在 `Benchmark` 目录下创建一个新的 Python 文件，例如 `NewBenchmark.py`。

   ```bash
   touch NewBenchmark.py
   ```

2. **Import Necessary Modules**

   在新文件中导入所需的模块：

   ```python
   import json
   import os
   import logging
   from tqdm import tqdm
   from config.utils import *
   from Benchmark.Benchmarks import Benchmarks
   ```

3. **Define the Dataset Class**

   定义一个新的数据集类，继承自 `Benchmarks`：

   ```python
   class NewBenchmark_Dataset(Benchmarks):
       def __init__(self):
           super().__init__("newbenchmark")
           self.examples = {'train': [], 'val': [], 'test': []}

           self.result_path = os.path.join(self.base_path, "results")
           self.data_path = os.path.join(self.base_path, "dataset")
           self.load_data(self.data_path)
           self.logger = setup_logging("NewBenchmark")
   ```

### Step 2: Implement Required Methods / 步骤 2：实现必要的方法

The `Benchmarks` class requires you to implement the following abstract methods:

`load_data`, `generate_prompt`, `self_check`, and `answer_extract`.

#### 1. Implement `load_data` / 实现 `load_data`

该方法负责从指定路径加载数据。

```python
def load_data(self, data_path):
    """Loads data from JSONL files into the dataset."""
    for split in ['train', 'val', 'test']:
        with open(os.path.join(data_path, f'newbenchmark_{split}.jsonl'), 'r') as file:
            for line in file:
                item = json.loads(line)
                example = InputExample(
                    guid='{}-{}'.format(item['split'], len(self.examples[item['split']])),
                    text_a=self.process_part_a(item),
                    text_b=self.process_part_b(item),
                    label=0 if split == 'test' else item['label'],
                )
                self.examples[split].append(example)
```

#### 2. Implement `generate_prompt` / 实现 `generate_prompt`

该方法根据当前数据项生成提示。

```python
def generate_prompt(self, init_path, curr, k=1):
    prompt = ""
    with open(init_path, "r") as fi:
        for line in fi.readlines():
            prompt += line
    train_examples = self.examples["train"]
    random.shuffle(train_examples)
    train_examples = train_examples[:k]
    for example in train_examples:
        prompt += self.format_example(example)
    prompt += self.format_example(curr)
    return prompt
```

#### 3. Implement `self_check` / 实现 `self_check`

该方法检查模型输出的完整性，确定需要回答的未完成问题。

```python
def self_check(self, result_dir, model_n):
    """Checks if all questions have been answered by the model."""
    new_test_examples = []
    model_output_path = os.path.join(result_dir, f"{model_n}_res.json")
    if os.path.exists(model_output_path):
        self.logger.info(f"Found existing results file for model-{model_n}, running through question check on {model_output_path}")
        results = load_json(model_output_path)
        for curr in tqdm(self.examples['val']):
            if not check_exist(curr.guid, results, self.logger):
                new_test_examples.append(curr)
        self.logger.info(f"Found {len(self.examples['val']) - len(new_test_examples)} existing answers")
        if not new_test_examples:
            self.logger.info("All questions have existing answers")
            return
    else:
        self.logger.info(f"No existing results file found, running from scratch on model-{model_n}")
        return
    return new_test_examples
```

#### 4. Implement `answer_extract` / 实现 `answer_extract`

该方法从模型输出中提取答案。

```python
def answer_extract(self, text):
    pattern = r"answer is \(?([0-9])\)?"
    match = re.search(pattern, str(text))
    if match:
        return int(match.group(1))
    else:
        self.logger.info("First answer extract failed, attempting again.")
        return self.extract_again(text)
```

### Step 3: Implement Helper Methods / 步骤 3：实现辅助方法

根据需要，您可能需要实现一些辅助方法，如 `process_part_a`, `process_part_b`, 和 `format_example`。

```python
def process_part_a(self, item):
    """Process part a of the context."""
    if 'ctx_a' not in item:
        return item['ctx']
    if 'ctx' not in item:
        return item['ctx_a']
    if len(item['ctx']) == len(item['ctx_a']):
        return item['ctx']
    return item['ctx_a']

def process_part_b(self, item):
    """Process part b of the context and endings."""
    if ('ctx_b' not in item) or len(item['ctx_b']) == 0:
        return item['endings']
    return ['{} {}'.format(item['ctx_b'], x) for x in item['endings']]

def format_example(self, example):
    try:
        choices = ["0", "1", "2", "3", "4", "5"]
        prompt = f"Question {example.guid}:\n"
        question = example.text_a
        options = example.text_b
        prompt += question + "\n"
        prompt += "Options:\n"
        for i, opt in enumerate(options):
            prompt += "{}. {}\n".format(choices[i], opt)
        if "train" in example.guid:
            prompt += f"answer is ({example.label})\n"
        else:
            prompt += f"Let's think step by step. answer is ()\n"
        return prompt
    except Exception as e:
        self.logger.error(f"Error while formatting example: {e}")
```

### Step 4: Update Configuration / 步骤 4：更新配置

确保在 `config/Servers.py` 中配置了新的数据集路径和结果路径。

```python
# config/Servers.py
class Server:
    def __init__(self):
        self.base_path = "/path/to/metabench"
```

### Step 5: Add Dataset Files / 步骤 5：添加数据集文件

将您的新数据集文件（如 `newbenchmark_train.jsonl`, `newbenchmark_val.jsonl`, `newbenchmark_test.jsonl`）放置在 `Benchmark/dataset/` 目录下。

### Step 6: Test the New Benchmark / 步骤 6：测试新的基准

运行您的新基准测试以确保一切正常。

```bash
python NewBenchmark.py
```

确保日志文件中没有错误，并且结果文件已正确生成。

---

## Adding a New Benchmark / 添加新基准的步骤

### Introduction / 简介

To add a new benchmark to the Metabench project, follow these comprehensive steps to ensure proper integration and functionality.

要向 Metabench 项目添加一个新的基准测试，请按照以下详细步骤操作，以确保正确集成和功能实现。

### Step 1: Create a New Dataset Class / 步骤 1：创建一个新的数据集类

1. **Create a New Python File**

   在 `Benchmark` 目录下创建一个新的 Python 文件，例如 `NewBenchmark.py`。

   ```bash
   touch NewBenchmark.py
   ```

2. **Import Necessary Modules**

   在新文件中导入所需的模块：

   ```python
   import json
   import os
   import logging
   from tqdm import tqdm
   from config.utils import *
   from Benchmark.Benchmarks import Benchmarks
   ```

3. **Define the Dataset Class**

   定义一个新的数据集类，继承自 `Benchmarks`：

   ```python
   class NewBenchmark_Dataset(Benchmarks):
       def __init__(self):
           super().__init__("newbenchmark")
           self.examples = {'train': [], 'val': [], 'test': []}

           self.result_path = os.path.join(self.base_path, "results")
           self.data_path = os.path.join(self.base_path, "dataset")
           self.load_data(self.data_path)
           self.logger = setup_logging("NewBenchmark")
   ```

### Step 2: Implement Required Methods / 步骤 2：实现必要的方法

The `Benchmarks` class requires you to implement the following abstract methods:

`load_data`, `generate_prompt`, `self_check`, and `answer_extract`.

`Benchmarks` 类要求您实现以下抽象方法：

`load_data`、`generate_prompt`、`self_check` 和 `answer_extract`。

#### 1. Implement `load_data` / 实现 `load_data`

该方法负责从指定路径加载数据。

```python
def load_data(self, data_path):
    """Loads data from JSONL files into the dataset."""
    for split in ['train', 'val', 'test']:
        with open(os.path.join(data_path, f'newbenchmark_{split}.jsonl'), 'r') as file:
            for line in file:
                item = json.loads(line)
                example = InputExample(
                    guid='{}-{}'.format(item['split'], len(self.examples[item['split']])),
                    text_a=self.process_part_a(item),
                    text_b=self.process_part_b(item),
                    label=0 if split == 'test' else item['label'],
                )
                self.examples[split].append(example)
```

#### 2. Implement `generate_prompt` / 实现 `generate_prompt`

该方法根据当前数据项生成提示。

```python
def generate_prompt(self, init_path, curr, k=1):
    prompt = ""
    with open(init_path, "r") as fi:
        for line in fi.readlines():
            prompt += line
    train_examples = self.examples["train"]
    random.shuffle(train_examples)
    train_examples = train_examples[:k]
    for example in train_examples:
        prompt += self.format_example(example)
    prompt += self.format_example(curr)
    return prompt
```

#### 3. Implement `self_check` / 实现 `self_check`

该方法检查模型输出的完整性，确定需要回答的未完成问题。

```python
def self_check(self, result_dir, model_n):
    """Checks if all questions have been answered by the model."""
    new_test_examples = []
    model_output_path = os.path.join(result_dir, f"{model_n}_res.json")
    if os.path.exists(model_output_path):
        self.logger.info(f"Found existing results file for model-{model_n}, running through question check on {model_output_path}")
        results = load_json(model_output_path)
        for curr in tqdm(self.examples['val']):
            if not check_exist(curr.guid, results, self.logger):
                new_test_examples.append(curr)
        self.logger.info(f"Found {len(self.examples['val']) - len(new_test_examples)} existing answers")
        if not new_test_examples:
            self.logger.info("All questions have existing answers")
            return
    else:
        self.logger.info(f"No existing results file found, running from scratch on model-{model_n}")
        return
    return new_test_examples
```

#### 4. Implement `answer_extract` / 实现 `answer_extract`

该方法从模型输出中提取答案。

```python
def answer_extract(self, text):
    pattern = r"answer is \(?([0-9])\)?"
    match = re.search(pattern, str(text))
    if match:
        return int(match.group(1))
    else:
        self.logger.info("First answer extract failed, attempting again.")
        return self.extract_again(text)
```

### Step 3: Implement Helper Methods / 步骤 3：实现辅助方法

根据需要，您可能需要实现一些辅助方法，如 `process_part_a`, `process_part_b`, 和 `format_example`。

```python
def process_part_a(self, item):
    """Process part a of the context."""
    if 'ctx_a' not in item:
        return item['ctx']
    if 'ctx' not in item:
        return item['ctx_a']
    if len(item['ctx']) == len(item['ctx_a']):
        return item['ctx']
    return item['ctx_a']

def process_part_b(self, item):
    """Process part b of the context and endings."""
    if ('ctx_b' not in item) or len(item['ctx_b']) == 0:
        return item['endings']
    return ['{} {}'.format(item['ctx_b'], x) for x in item['endings']]

def format_example(self, example):
    try:
        choices = ["0", "1", "2", "3", "4", "5"]
        prompt = f"Question {example.guid}:\n"
        question = example.text_a
        options = example.text_b
        prompt += question + "\n"
        prompt += "Options:\n"
        for i, opt in enumerate(options):
            prompt += "{}. {}\n".format(choices[i], opt)
        if "train" in example.guid:
            prompt += f"answer is ({example.label})\n"
        else:
            prompt += f"Let's think step by step. answer is ()\n"
        return prompt
    except Exception as e:
        self.logger.error(f"Error while formatting example: {e}")
```

### Step 4: Update Configuration / 步骤 4：更新配置

确保在 `config/Servers.py` 中配置了新的数据集路径和结果路径。

```python
# config/Servers.py
class Server:
    def __init__(self):
        self.base_path = "/path/to/metabench"
```

### Step 5: Add Dataset Files / 步骤 5：添加数据集文件

将您的新数据集文件（如 `newbenchmark_train.jsonl`, `newbenchmark_val.jsonl`, `newbenchmark_test.jsonl`）放置在 `Benchmark/dataset/` 目录下。

### Step 6: Test the New Benchmark / 步骤 6：测试新的基准

运行您的新基准测试以确保一切正常。

```bash
python NewBenchmark.py
```

确保日志文件中没有错误，并且结果文件已正确生成。

---

## Logging and Results

- **Logging**: Each benchmark module logs its activities to files in the `log` directory.
- **Results Saving**: Output results are saved in the `results` directory. Each model's results are saved in a JSON file named `{model_name}_res.json`.

### Result Contents / 结果内容

- `guid`: Unique identifier for the sample.
- `pred`: Model's prediction.
- `is_equal`: Indicator if the prediction matches the label (1 for correct, 0 for incorrect).
- `model_outputs`: Raw output from the model.

### Accuracy File / 准确率文件

A text file `{model_name}.txt` contains the average accuracy.

一个文本文件 `{model_name}.txt` 包含了平均准确率。

---

## Best Practices / 最佳实践

- **Dataset Preparation**: Ensure the HellaSwag dataset is correctly downloaded and placed in the specified directory.
- **Log Monitoring**: Regularly check log files to monitor the progress and identify potential errors.
- **Result Validation**: Use the `eliminate_redundant` and `check_model_output` methods to ensure the accuracy and completeness of results.
- **Resource Management**: Be mindful of API rate limits and compute resource usage when running batch inferences.

- **数据集准备**: 确保 HellaSwag 数据集已正确下载并放置在指定目录。
- **日志监控**: 定期检查日志文件以监控进度和潜在错误。
- **结果验证**: 使用 `eliminate_redundant` 和 `check_model_output` 方法确保结果的准确性和完整性。
- **资源管理**: 在运行批量推理时，注意 API 速率限制和计算资源的使用，以避免过载或中断。

---

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository.
2. Create a new branch (`git checkout -b feature/your-feature`).
3. Commit your changes (`git commit -am 'Add some feature'`).
4. Push to the branch (`git push origin feature/your-feature`).
5. Open a Pull Request.

欢迎贡献！请按照以下步骤操作：

1. Fork 仓库。
2. 创建新分支 (`git checkout -b feature/your-feature`)。
3. 提交您的更改 (`git commit -am '添加某功能'`)。
4. 推送到分支 (`git push origin feature/your-feature`)。
5. 打开 Pull Request。

---

## License

This project is licensed under the MIT License. See the [LICENSE](../LICENSE) file for details.

本项目采用 MIT 许可证。详见 [LICENSE](../LICENSE) 文件。

---

## Acknowledgments

- **HellaSwag Dataset** by Rowan Zellers and collaborators.
- **Metabench Project Contributors**: Thank you to everyone who has contributed to this project.

- **HellaSwag 数据集** 由 Rowan Zellers 及其合作者创建。
- **Metabench 项目贡献者**: 感谢所有为本项目做出贡献的人。

---

**Disclaimer**: This project is for educational and research purposes only. Please ensure compliance with the terms and conditions of each dataset and API provider when using their services.

**免责声明**: 本项目仅用于教育和研究目的。使用各数据集和 API 提供商的服务时，请确保遵守其服务条款和使用政策。