import os
from abc import ABC, abstractmethod
from config.paths import get_base_path
from config.utils import *

class Benchmarks(ABC):
    def __init__(self, dataset_name):
        self.dataset_name = dataset_name
        self.base_path = os.path.join(get_base_path(), "Benchmark", self.dataset_name)
        self.result_path = os.path.join(self.base_path, "results")
        self.data_path = os.path.join(self.base_path, "dataset")
        self.logger = setup_logging("Benchmark")
    @abstractmethod
    def load_data(self, data_path):
        pass

    @abstractmethod
    def generate_prompt(self,init_path, curr, k=1):

        pass

    @abstractmethod
    def self_check(self, result_path, model_name):
        pass

    @abstractmethod
    def answer_extract(self, text):
        pass

    def eliminate_redundant(self):
        root, files, dirs = get_dir_info(self.result_path)
        for file in dirs:
            if ".json" in file:
                res = json_loader(os.path.join(root, file))
                unique_guids = set()
                filtered_res = []
                for item in res:
                    if item['guid'] not in unique_guids:
                        unique_guids.add(item['guid'])
                        filtered_res.append(item)
                write_jsonl(sorted(filtered_res, key=lambda x: int(x["guid"].split('-')[1])), os.path.join(root, file),
                            mode="w+")

    def check_model_output(self):
        root, files, dirs = get_dir_info(self.result_path)
        for file in dirs:
            if ".json" in file:
                res = json_loader(os.path.join(root, file))
                print("Model outputs checked for file before removal: ", file, "results res", len(res))
                for item in res:
                    if item['model_outputs'] is not None:
                        continue
                    else:
                        res.remove(item)
                print("Model outputs checked for file: ", file, "results res", len(res))
                write_jsonl(sorted(res, key=lambda x: int(x["guid"].split('-')[1])), os.path.join(root, file), mode="w+")


