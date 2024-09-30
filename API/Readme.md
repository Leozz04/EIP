# Metabench API Module

## Overview

The `API` directory in the **Metabench** project contains modules that provide a unified interface to interact with various AI language models from different providers. This allows for benchmarking and evaluating these models on datasets like [HellaSwag](https://rowanzellers.com/hellaswag/).

## Contents

```
API/
├── ModelAPI.py
├── Gemini_family.py
├── OpenAI_family.py
├── Deepseek_family.py
└── __pycache__/
```

- `ModelAPI.py`: Abstract base class defining the common interface for all model APIs.
- `Gemini_family.py`: Implementation for interacting with Google's Gemini models.
- `OpenAI_family.py`: Implementation for interacting with OpenAI's models.
- `Deepseek_family.py`: Implementation for interacting with DeepSeek's models.

## Getting Started

### Prerequisites

- Python 3.7 or higher
- Required Python packages (listed in `requirements.txt`)

### Installation

1. **Clone the Repository**

   ```bash
   git clone https://github.com/yourusername/metabench.git
   cd metabench/API
   ```

2. **Install Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

### Configuration

Before running the modules, ensure you have the necessary API keys for each service:

- **OpenAI API Key**
- **Google API Key** (for Gemini models)
- **DeepSeek API Key**

**Important:** Do not hardcode API keys in the code. Instead, use environment variables or a configuration file that's not checked into version control.

#### Setting Up API Keys

- **Environment Variables**:

  ```bash
  export OPENAI_API_KEY='your_openai_api_key'
  export GEMINI_API_KEY='your_google_api_key'
  export DEEPSEEK_API_KEY='your_deepseek_api_key'
  ```

- **Configuration File**:

  Create a `config.py` file in the `config` directory:

  ```python
  # config/api_keys.py
  OPENAI_API_KEY = 'your_openai_api_key'
  GEMINI_API_KEY = 'your_google_api_key'
  DEEPSEEK_API_KEY = 'your_deepseek_api_key'
  ```

  Ensure this file is added to `.gitignore`.

### Usage

Each module can be run individually to benchmark the corresponding models.

#### Benchmarking Gemini Models

```bash
python Gemini_family.py
```

#### Benchmarking OpenAI Models

```bash
python OpenAI_family.py
```

#### Benchmarking DeepSeek Models

```bash
python Deepseek_family.py
```

## Module Descriptions

### ModelAPI.py

This is the abstract base class that defines the common interface and methods used by all model APIs.

#### Key Methods

- `get_single_inference(prompt: str)`: Abstract method to get a single inference from the model.
- `client()`: Abstract method to initialize the model client.
- `batch_inference(batch_size=8, test=0)`: Handles batch processing of inferences.
- `generate_cot_prompt(curr_item)`: Generates a prompt for the model based on the current dataset item.

#### Logging

Each model sets up its own logger to record progress and errors. Logs are stored in the `log` directory.

### Gemini_family.py

Implements the `GeminiAPI` class for interacting with Google's Gemini models.

#### Key Features

- **Client Initialization**: Uses `google.generativeai` to interact with the Gemini models.
- **API Key Configuration**: Reads the API key securely.
- **Error Handling**: Catches and logs exceptions during API calls.

#### Example Usage

```python
if __name__ == '__main__':
    dataset = Hellaswag_Dataset()
    gemini_pro = GeminiAPI(model_name="gemini-1.5-pro-latest", dataset=dataset)
    gemini_flash = GeminiAPI(model_name="gemini-1.5-flash-latest", dataset=dataset)

    gemini_flash.batch_inference()
    gemini_pro.batch_inference()
```

### OpenAI_family.py

Implements the `OpenAI_API` class for interacting with OpenAI's models.

#### Key Features

- **Client Initialization**: Uses the `requests` library to send HTTP requests to OpenAI's API.
- **API Endpoint Configuration**: Configures the endpoint based on the model name.
- **Error Handling**: Catches and logs exceptions during API calls.

#### Example Usage

```python
if __name__ == '__main__':
    dataset = Hellaswag_Dataset()
    gpt4o = OpenAI_API(model_name="gpt4o", dataset=dataset)
    gpt4o_mini = OpenAI_API(model_name="gpt4o-mini", dataset=dataset)

    gpt4o_mini.batch_inference()
    gpt4o.batch_inference()
```

### Deepseek_family.py

Implements the `DeepSeekAPI` class for interacting with DeepSeek's models.

#### Key Features

- **Client Initialization**: Uses the `openai` library with a custom base URL to interact with DeepSeek's API.
- **API Key Configuration**: Reads the API key securely.
- **Multiprocessing**: Utilizes multiprocessing to run inference on multiple models concurrently.

#### Example Usage

```python
if __name__ == '__main__':
    dataset = Hellaswag_Dataset()
    deepseek_coder = DeepSeekAPI(model_name="deepseek-coder", dataset=dataset)
    deepseek_chat = DeepSeekAPI(model_name="deepseek-chat", dataset=dataset)

    # Create and start processes
    p1 = multiprocessing.Process(target=deepseek_coder.batch_inference)
    p2 = multiprocessing.Process(target=deepseek_chat.batch_inference)
    p1.start()
    p2.start()

    # Wait for the processes to finish
    p1.join()
    p2.join()
```

## Dataset Integration

All modules are designed to work with the HellaSwag dataset for benchmarking.

- **Dataset Class**: `Hellaswag_Dataset` (imported from `Benchmark.Hellaswag`)
- **Functionality**:
  - Loads and preprocesses the dataset.
  - Provides methods for generating prompts and extracting answers.

## Logging and Results

- **Logging**: Each module logs its activity to a file in the `log` directory.
- **Results**: Output results are saved in the `result` directory within the dataset's base path.

## Best Practices

- **API Key Security**: Always keep your API keys secure. Do not commit them to version control.
- **Error Handling**: The code includes try-except blocks to handle exceptions gracefully.
- **Resource Management**: Be mindful of API rate limits and compute resources when running batch inferences.

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository.
2. Create a new branch (`git checkout -b feature/your-feature`).
3. Commit your changes (`git commit -am 'Add some feature'`).
4. Push to the branch (`git push origin feature/your-feature`).
5. Open a pull request.

## License

This project is licensed under the MIT License. See the [LICENSE](../LICENSE) file for details.

## Acknowledgments

- **OpenAI** for their language models and APIs.
- **Google** for the Gemini models.
- **DeepSeek** for their AI models.
- **HellaSwag Dataset** by Rowan Zellers and collaborators.

---

**Disclaimer**: This project is for educational and research purposes. Please ensure compliance with the terms and conditions of each API provider when using their services.