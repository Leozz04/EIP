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
from scipy.sparse.csgraph import maximum_bipartite_matching
from together import Together
from tqdm import tqdm
import sys
from abc import ABC, abstractmethod
from config.Servers import Server
from Benchmark.MetaBench import *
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


class OpenAI_API_LAIR(Model):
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
            "max_tokens": self.model_settings.get("max_tokens", 2000)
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
class GeminiAPI(Model):
    def __init__(self, model_name: str,**kwargs):
        super().__init__(model_name)
        self.dataset = dataset
        self.endpoint = None
        self.api_key = "AIzaSyBnK-lLrX45OCzd_EEPodAPZtpyyBcYscg" or kwargs.get("api_key")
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
                    max_output_tokens=self.model_settings.get("max_tokens", 2000),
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
        self.api_key = "sk-39134aa2faac4dc48ab1a0fa6c8747aa"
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
                max_tokens=self.model_settings.get("max_tokens", 2000),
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
        self.base_url="https://api2.aigcbest.top/v1"
        self.api_key = "sk-W4FhRUsK50EG61M78JJGbVy0e7KKtuMTlcapYT61bjh00Iom"
        self.model = self.client()
        self.model_settings = kwargs


    def client(self):
        return OpenAI(
    api_key=self.api_key,
    base_url=self.base_url
)

    def get_single_inference(self, prompt: str):
        start = time.time()

        try:
            response = self.model.chat.completions.create(
                model="gpt-4o",  # 使用与CURL示例相同的模型名称
                messages=[
                    {"role": "user", "content": str(prompt)}
                ],
                temperature=self.model_settings.get("temperature", 0.0),
                max_tokens=self.model_settings.get("max_tokens", 2000)

            )
            logging.info(f"Costing time: {time.time() - start}")
            print(response)
            generated_text = response.choices[0].message.content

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
                max_tokens=self.model_settings.get("max_tokens", 2000),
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
                max_completion_tokens=self.model_settings.get("max_tokens", 2000),

            )
            logging.info(f"Costing time: {time.time() - start}")
            generated_text = response.choices[0].message.content
            return generated_text
        except requests.RequestException as e:
            logging.error(f"{self.model_name} API call failed: {e}")
            return None


if __name__ == '__main__':
    kwargs_model = {
        "temperature": 0.1,
        "max_tokens": 1024
    }
    deepseek_chat = DeepSeekAPI("deepseek-r1", **kwargs_model)
    data = GPQA()

    kwargs = {
        "CoT_option": "CoT",
        "batch_size": 8,
        "few_shot": 5,
        "test": 5,
        "subject": "",
        "addition": "few-shot",
        "current_prompt": None
    }

    example = 2
    print("Length of test examples: ", len(data.examples["test"]))
    curr = data.examples["test"][example]
    prompt = data.generate_prompt(curr, **kwargs)
    print(prompt)
    pred = deepseek_chat.get_single_inference(prompt)
    print("output: ", pred)
    pred = data.extract_answer(pred)
    print("prediction: ", pred)
    ground_truth = "A"
    print("ground truth: ", ground_truth)
    print("is equal: ", is_equal(pred, ground_truth))



