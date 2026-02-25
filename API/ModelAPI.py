import json
import multiprocessing
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from typing import Any, Dict, List
import google.generativeai as genai
from openai import OpenAI
from tqdm import tqdm
import sys
from abc import ABC, abstractmethod

from config.paths import get_base_path
from Benchmark.Hellaswag import Hellaswag_Dataset
from config.utils import *

class ModelAPI(ABC):
    def __init__(self, model_name: str, dataset):
        self.model_name = model_name
        self.dataset = dataset
        self.base_path = os.path.join(get_base_path(), "API")
        self.logger = setup_logging(self.model_name)


    def run_batch_inference(self, save_dir):
          # Ensure each process sets up its own self.logger
        self.logger.info(f"Running batch inference for {self.model_name}")
        acc, corr, wrong = self.batch_inference(save_dir, self.logger)
        self.logger.info(f"Model: {self.model_name}, Accuracy: {acc}, Correct: {corr}, Wrong: {wrong}")
        return acc, corr, wrong

    def generate_cot_prompt(self, curr_item):
        init_path = os.path.join(self.dataset.data_path, "init_prompt.txt")
        return self.dataset.generate_prompt(init_path, curr_item)

    def batch_inference(self, batch_size=8, test=0):
        path = self.dataset.result_path
        model_output_path = os.path.join(path, f"{self.model_name}_res.json")
        if not os.path.exists(model_output_path):
            open(model_output_path, "w+").close()
        if test == 0:
            new_df = self.dataset.self_check(path, self.model_name)
        else:
            new_df = self.dataset.self_check(path, self.model_name)[:test]

        if not new_df:
            self.logger.info(f"File {model_output_path} is finished")
            res = sorted(json_loader(model_output_path) or [], key=lambda x: int(x["guid"].split('-')[1]))
            write_jsonl(res, model_output_path, mode="w+")
            return None, None, None

        self.logger.info(f"Found {len(new_df)} new questions to answer")
        batch_res = []

        # Initialize the executor once and use it throughout
        with ThreadPoolExecutor(max_workers=8) as executor:
            for i in tqdm(range(0, len(new_df), batch_size)):
                batch_df = new_df[i:i + batch_size]
                futures = {executor.submit(self.get_single_inference, self.generate_cot_prompt(curr)): curr for curr in
                           batch_df}

                # Process the futures as they complete
                for future in as_completed(futures):
                    curr = futures[future].__dict__
                    try:
                        answer_choice, generated_text = future.result()
                        curr['pred'] = answer_choice
                        curr['is_equal'] = 1 if curr['pred'] == curr.get('label') else 0
                        curr['model_outputs'] = generated_text
                        batch_res.append(curr)
                    except Exception as e:
                        self.logger.error(f"Error while processing {curr['guid']}: {e}")
                if batch_res:
                    write_jsonl(batch_res, model_output_path, mode="a+")
                    self.logger.info(f"Generated successfully till {batch_res[-1]['guid']}")
                    batch_res.clear()

        # Load, sort and save results after all processing is done
        res = sorted(json_loader(model_output_path) or [], key=lambda x: int(x["guid"].split('-')[1]))
        write_jsonl(res, model_output_path, mode="w+")

        # Calculate results and update the summary
        accu, corr, wrong = self.save_res(res)
        with open(os.path.join(path, f"{self.model_name}.txt"), 'a') as f:
            f.write("Average accuracy {:.4f}\n".format(accu))

        return accu, corr, wrong

    @abstractmethod
    def get_single_inference(self, prompt: str):
        pass

    @abstractmethod
    def client(self):
        pass


    def save_res(self, results):
        correct = sum(1 for result in results if result['pred'] == result.get('label'))
        accuracy = correct / len(results) if results else 0
        return accuracy, correct, len(results) - correct


