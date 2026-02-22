import json
import multiprocessing
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from typing import Any, Dict, List
import google.generativeai as genai
from aiofiles.ospath import exists
from openai import OpenAI
from pyarrow.dataset import dataset
from together import Together
from tqdm import tqdm
import sys
from abc import ABC, abstractmethod
from config.Servers import Server
from Benchmark.script.CoTBench import *
from config.pred_extraction import is_equal, extract_boxed_answer
from config.utils import *


class Model(ABC):
    def __init__(self, model_name: str, **kwargs):
        self.model_name = model_name
        self.base_path = os.path.join(Server().base_path, "API")
        self.logger = setup_logging(self.model_name)
        self.model_settings = kwargs


    @abstractmethod
    def get_single_inference(self, prompt: str):
        pass

    @abstractmethod
    def client(self):
        pass

    def save_res(self, results):
        correct = sum(result['is_equal'] for result in results)
        accuracy = correct / len(results) if results else 0
        return accuracy, correct, len(results) - correct


class GeminiAPI(Model):
    def __init__(self, model_name: str,**kwargs):
        super().__init__(model_name)
        self.dataset = dataset
        self.endpoint = None
        self.api_key = "AIzaSyB5TGhPzT3EkOP0Jx1KG25tMhnNGhKxwsg"
        genai.configure(api_key=self.api_key)
        self.model_settings = kwargs


    def client(self):
        return genai.GenerativeModel(self.model_name)

    def get_single_inference(self, prompt: str):
        start = time.time()
        try:
            model = self.client()
            response = model.generate_content(
                str(prompt),
                generation_config=genai.types.GenerationConfig(
                    # Only one candidate for now.
                    candidate_count=1,
                    # specifies the number of generated responses to return. Currently, this value can only be set to 1. If unset, this will default to 1.
                    # stop_sequences=["x"],   #specifies the set of character sequences (up to 5) that will stop output generation.
                    # If specified, the API will stop at the first appearance of a stop_sequence. The stop sequence won't be included as part of the response.
                    max_output_tokens=2000,
                    temperature=self.model_settings.get("temperature", 0.0),
                ),
            )
            logging.info(f"Costing time: {time.time() - start}")
            generated_text = response.text
            return generated_text
        except requests.RequestException as e:
            logging.error(f"{self.model_name} API call failed: {e}")
            return None, None


class DeepSeekAPI(Model):
    def __init__(self, model_name: str, **kwargs):
        super().__init__(model_name)
        self.dataset = dataset
        self.endpoint = "https://api.deepseek.com"
        self.api_key = "sk-2400cfd3dc35441eae33124c7d89d511"
        self.model_settings = kwargs

    def client(self):
        return OpenAI(api_key=self.api_key, base_url="https://api.deepseek.com")

    def get_single_inference(self, prompt: str):
        start = time.time()
        messages = [
            {"role": "system", "content": "you are a logic expert"},
            {"role": "user", "content": str(prompt)}
        ]
        try:
            client = self.client()
            response = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=2000,
                temperature=self.model_settings.get("temperature", 0.0),

            )
            logging.info(f"Costing time: {time.time() - start}")
            generated_text = response.choices[0].message.content
            return generated_text
        except requests.RequestException as e:
            logging.error(f"{self.model_name} API call failed: {e}")
            return None


class OpenAI_API(Model):
    def __init__(self, model_name: str, endpoint: str = None, api_key: str = None, **kwargs):
        super().__init__(model_name)
        self.endpoint = endpoint or f"https://lair-lab-swedencentral.openai.azure.com/openai/deployments/{self.model_name}/chat/completions?api-version=2024-02-15-preview"
        self.api_key = api_key or "abcd52ed75a14d5ab653de921d0b116a"
        self.model_settings = kwargs


    def client(self):
        return None

    def get_single_inference(self, prompt: str):
        start = time.time()
        headers = {
            "Content-Type": "application/json",
            "api-key": self.api_key,
        }

        payload = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": str(prompt)}
            ],
            "temperature": self.model_settings.get("temperature", 0.0),
            "top_p": 0.95,
            "max_tokens": 2000
        }
        try:
            response = requests.post(self.endpoint, headers=headers, json=payload)
            response.raise_for_status()
            response_data = response.json()
            logging.info(f"Costing time: {time.time() - start}")
            generated_text = response_data["choices"][0]["message"]["content"]

            return  generated_text
        except requests.RequestException as e:
            logging.error(f"{self.model_name} API call failed: {e}")
            return None

class Together_API(Model):
    def __init__(self, model_name: str, **kwargs):
        super().__init__(model_name)
        self.model_settings = kwargs
        self.api_key = "3a538846f2a592b1a8dff19078af87c1eee761cc11716abc701150b53880ec5c"

    def client(self):
        return Together(api_key=self.api_key)

    def get_single_inference(self, prompt: str):
        start = time.time()
        messages = [
            {"role": "user", "content": str(prompt)}
        ]
        try:
            client = self.client()
            response = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=2000,
                temperature=self.model_settings.get("temperature", 0.0),
                stop=["<|eot_id|>", "<|eom_id|>"],

            )
            logging.info(f"Costing time: {time.time() - start}")
            generated_text = response.choices[0].message.content
            return generated_text
        except requests.RequestException as e:
            logging.error(f"{self.model_name} API call failed: {e}")
            return None

class OpenAI_O1(Model):
    def __init__(self, model_name: str, **kwargs):

        super().__init__(model_name)
        self.model_settings = kwargs
        self.api_key = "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"

    def client(self):
        return OpenAI(api_key=self.api_key)

    def get_single_inference(self, prompt: str):
        start = time.time()
        messages = [
            {"role": "user", "content": str(prompt)}
        ]
        try:
            client = self.client()
            response = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_completion_tokens=2000,

            )
            logging.info(f"Costing time: {time.time() - start}")
            generated_text = response.choices[0].message.content
            return generated_text
        except requests.RequestException as e:
            logging.error(f"{self.model_name} API call failed: {e}")
            return None


if __name__ == '__main__':
    kwargs_model = {
        "temperature": 1
    }
    gpt4o_mini = OpenAI_API("gpt4o-mini", **kwargs_model)

    gpt4o = OpenAI_API("gpt4o", **kwargs_model)
    gemini_pro = GeminiAPI("gemini-1.5-pro-latest", **kwargs_model)
    deepseek_coder = DeepSeekAPI("deepseek-coder", **kwargs_model)
    deepseek_chat = DeepSeekAPI("deepseek-chat")
    llama3_8b = Together_API("meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo")
    o1_mini = OpenAI_O1("o1-mini", **kwargs_model)
    data = GPQA()

    kwargs = {
        "CoT_option": "CoT",
        "batch_size": 8,
        "few_shot": 0,
        "test": 5,
        "subject": "",
        "addition": "zero-shot",
        "current_prompt": None
    }

    example = 2
    curr = data.examples["test"][example]
    prompt = data.generate_prompt(curr, **kwargs)
    print(len(prompt))
    print(prompt)
    pred = o1_mini.get_single_inference(prompt)
    print("prediction: ", pred)
    pred = data.extract_answer(pred)
    print(data.is_equal("A", pred=pred))


    