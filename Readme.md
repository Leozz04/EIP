# Benchmarking AI Models on the HellaSwag Dataset

## Introduction

This project provides a framework to benchmark and compare the performance of different AI language models on the [HellaSwag dataset](https://rowanzellers.com/hellaswag/). The models included are from:

- **OpenAI** (e.g., GPT-4)
- **Google's Gemini models**
- **DeepSeek's models**

The framework uses a common interface (`ModelAPI`) to interact with each model and performs batch inference to evaluate model performance on the HellaSwag dataset.

## Table of Contents

- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Running Benchmark for Gemini Models](#running-benchmark-for-gemini-models)
  - [Running Benchmark for OpenAI Models](#running-benchmark-for-openai-models)
  - [Running Benchmark for DeepSeek Models](#running-benchmark-for-deepseek-models)
- [Code Overview](#code-overview)
  - [ModelAPI.py](#modelapipy)
  - [Gemini_family.py](#gemini_familypy)
  - [OpenAI_family.py](#openai_familypy)
  - [Deepseek_family.py](#deepseek_familypy)
- [Dataset](#dataset)
- [Logging](#logging)
- [Results](#results)
- [Notes](#notes)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Project Structure

```
├── ModelAPI.py
├── Gemini_family.py
├── OpenAI_family.py
├── Deepseek_family.py
├── __pycache__/
│   └── ModelAPI.cpython-311.pyc
├── config/
│   ├── Servers.py
│   └── utils.py
├── Benchmark/
│   └── Hellaswag.py
└── README.md
```

- `ModelAPI.py`: Defines the abstract base class `ModelAPI` which provides the common interface for all models.
- `Gemini_family.py`: Implements the `GeminiAPI` class for interacting with Google's Gemini models.
- `OpenAI_family.py`: Implements the `OpenAI_API` class for interacting with OpenAI's models.
- `Deepseek_family.py`: Implements the `DeepSeekAPI` class for interacting with DeepSeek's models.
- `Benchmark/Hellaswag.py`: Contains the `Hellaswag_Dataset` class for loading and processing the HellaSwag dataset.
- `config/Servers.py`: Contains server configurations.
- `config/utils.py`: Utility functions for the project.

## Requirements

- Python 3.7 or higher
- Required Python packages (listed in `requirements.txt`)

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/yourusername/yourproject.git
   cd yourproject
   ```

2. **Install dependencies**

   Install the required Python packages:

   ```bash
   pip install -r requirements.txt
   ```

   **Required Packages:**

   - `requests`
   - `google-generativeai`
   - `openai`
   - `tqdm`
   - `logging`
   - `multiprocessing`
   - `concurrent.futures`

## Configuration

Before running the project, ensure you have the necessary API keys for the models you intend to use.

- **OpenAI API Key**: Required for interacting with OpenAI models.
- **Google API Key**: Required for interacting with Gemini models.
- **DeepSeek API Key**: Required for interacting with DeepSeek models.

Update the API keys in the respective files:

- In `Gemini_family.py`, update `self.api_key` with your Google API key.
- In `OpenAI_family.py`, update `self.api_key` with your OpenAI API key.
- In `Deepseek_family.py`, update `self.api_key` with your DeepSeek API key.

**Security Note**: Never hardcode API keys in code that will be shared publicly. Consider using environment variables or a configuration file that is not checked into version control.

## Usage

### Running Benchmark for Gemini Models

To run the benchmark for Gemini models:

```bash
python Gemini_family.py
```

This will:

- Instantiate `GeminiAPI` objects for the models `gemini-1.5-pro-latest` and `gemini-1.5-flash-latest`.
- Set up logging.
- Perform batch inference on the HellaSwag dataset.
- Save the results to the specified directory.

### Running Benchmark for OpenAI Models

To run the benchmark for OpenAI models:

```bash
python OpenAI_family.py
```

This will:

- Instantiate `OpenAI_API` objects for the models `gpt4o` and `gpt4o-mini`.
- Set up logging.
- Perform batch inference on the HellaSwag dataset using multiprocessing.
- Save the results to the specified directory.

### Running Benchmark for DeepSeek Models

To run the benchmark for DeepSeek models:

```bash
python Deepseek_family.py
```

This will:

- Instantiate `DeepSeekAPI` objects for the models `deepseek-coder` and `deepseek-chat`.
- Set up logging.
- Perform batch inference on the HellaSwag dataset using multiprocessing.
- Save the results to the specified directory.

## Code Overview

### ModelAPI.py

Defines the abstract base class `ModelAPI`, which provides the following methods:

- `setup_logging()`: Sets up logging for the model.
- `run_batch_inference()`: Runs batch inference and computes accuracy.
- `generate_cot_prompt(curr_item)`: Generates a prompt for the model based on the current item.
- `batch_inference(batch_size=8, test=0)`: Performs batch inference using multithreading.
- `get_single_inference(prompt)`: Abstract method to be implemented by subclasses to get inference from the model.
- `client()`: Abstract method to be implemented by subclasses to return the model client.
- `save_res(results)`: Saves the results and computes accuracy.

**Key Features:**

- **Concurrency**: Uses `ThreadPoolExecutor` for efficient batch processing.
- **Logging**: Each model sets up its own logger to record progress and errors.
- **Error Handling**: Catches and logs exceptions during API calls.
- **Result Saving**: Saves results incrementally and sorts them upon completion.

### Gemini_family.py

Implements `GeminiAPI`, a subclass of `ModelAPI`, for interacting with Gemini models using Google's Generative AI Python client library (`google.generativeai`).

**Key Methods:**

- `client()`: Returns a `GenerativeModel` object for the specified Gemini model.
- `get_single_inference(prompt)`: Sends the prompt to the Gemini model and returns the response.
- `batch_inference()`: Performs batch inference and handles logging.

**Usage:**

- Instantiate `GeminiAPI` with the desired model name.
- Call `batch_inference()` to run the benchmark.

### OpenAI_family.py

Implements `OpenAI_API`, a subclass of `ModelAPI`, for interacting with OpenAI models using the `requests` library.

**Key Methods:**

- `client()`: Returns `None` as the client is not used directly.
- `get_single_inference(prompt)`: Sends the prompt to the OpenAI model via HTTP POST request and returns the response.
- `batch_inference()`: Performs batch inference using multiprocessing.

**Usage:**

- Instantiate `OpenAI_API` with the desired model name.
- Call `batch_inference()` to run the benchmark.

### Deepseek_family.py

Implements `DeepSeekAPI`, a subclass of `ModelAPI`, for interacting with DeepSeek models using the `openai` library with a custom base URL.

**Key Methods:**

- `client()`: Returns an `OpenAI` client configured for DeepSeek's API.
- `get_single_inference(prompt)`: Sends the prompt to the DeepSeek model and returns the response.
- `batch_inference()`: Performs batch inference using multiprocessing.

**Usage:**

- Instantiate `DeepSeekAPI` with the desired model name.
- Call `batch_inference()` to run the benchmark.

## Dataset

The [HellaSwag dataset](https://rowanzellers.com/hellaswag/) is used for benchmarking. It is a commonsense reasoning dataset that requires models to choose the most plausible continuation of a given scenario.

- **Dataset Class**: `Hellaswag_Dataset` in `Benchmark/Hellaswag.py`.
- **Functionality**:
  - Loads and processes the dataset.
  - Provides methods to generate prompts and validate results.

Ensure you have the HellaSwag dataset available in the appropriate directory specified in the `Server` configuration.

## Logging

Logging is set up in each family file to record the progress and any errors during batch inference. Logs are saved in the `log` directory under the base path.

- **Log Format**: Includes timestamp, process name, log level, and message.
- **Log Files**: Separate log files for each model (e.g., `gemini-1.5-pro-latest.log`).

## Results

Results of the benchmarking are saved in the `result` directory under the dataset base path. Each model's results are saved in a JSON file named `{model_name}_res.json`.

- **Result Contents**:
  - `guid`: Unique identifier for the sample.
  - `pred`: Model's prediction.
  - `is_equal`: Indicator if the prediction matches the label (1 for correct, 0 for incorrect).
  - `model_outputs`: Raw output from the model.

- **Accuracy File**: A text file `{model_name}.txt` contains the average accuracy.

## Notes

- **Error Handling**: The code includes error handling to catch and log any exceptions during API calls.
- **Concurrency**: Batch inference is performed using multithreading (`ThreadPoolExecutor`) for efficiency.
- **Multiprocessing**: In some scripts, multiprocessing is used to run inference for multiple models in parallel.
- **Security**: API keys are hardcoded in the code for simplicity, but it's recommended to use environment variables or a secure method to handle API keys in production.

## Contributing

Contributions are welcome! If you find any issues or have suggestions for improvement, please:

- Open an issue on the GitHub repository.
- Submit a pull request with your changes.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **HellaSwag Dataset**: [Rowan Zellers](https://rowanzellers.com/) and collaborators.
- **OpenAI**: For providing the GPT series models.
- **Google's Gemini Models**: For providing advanced AI capabilities.
- **DeepSeek**: For their AI models and APIs.
- **Contributors**: Everyone who has contributed to this project.

---

**Disclaimer**: This project is for research and educational purposes. Ensure you comply with the terms of service and usage policies of the respective AI model providers when using their APIs.