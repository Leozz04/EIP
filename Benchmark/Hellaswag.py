
import random
import re
from tqdm import tqdm
from config.utils import *
from Benchmark.Benchmarks import Benchmarks

class InputExample(object):
    """A single training/test example for simple sequence classification."""

    def __init__(self, guid, text_a, text_b=None, label=None):
        self.guid = guid
        self.text_a = text_a
        self.text_b = text_b
        self.label = label


def _part_a(item):
    """Process part a of the context."""
    if 'ctx_a' not in item:
        return item['ctx']
    if 'ctx' not in item:
        return item['ctx_a']
    if len(item['ctx']) == len(item['ctx_a']):
        return item['ctx']
    return item['ctx_a']


def _part_bs(item):
    """Process part b of the context and endings."""
    if ('ctx_b' not in item) or len(item['ctx_b']) == 0:
        return item['endings']
    return ['{} {}'.format(item['ctx_b'], x) for x in item['endings']]


class Hellaswag_Dataset(Benchmarks):
    def __init__(self):
        super().__init__("hellaswag")
        self.examples = {'train': [], 'val': [], 'test': []}

        self.result_path = os.path.join(self.base_path, "results")
        self.data_path = os.path.join(self.base_path, "dataset")
        self.load_data(self.data_path)
        self.logger = setup_logging("Hellaswag")


    def load_data(self, data_path):
        """Loads data from JSONL files into the dataset."""
        for split in ['train', 'val', 'test']:
            with open(os.path.join(data_path,f'hellaswag_{split}.jsonl'), 'r') as file:
                for line in file:
                    item = json.loads(line)
                    example = InputExample(
                        guid='{}-{}'.format(item['split'], len(self.examples[item['split']])),
                        text_a=_part_a(item),
                        text_b=_part_bs(item),
                        label=0 if split == 'test' else item['label'],
                    )
                    self.examples[split].append(example)

    def generate_prompt(self, init_path, curr, k=1):
        prompt = ""
        with open(init_path, "r") as fi:
            for line in fi.readlines():
                prompt += line
        val_df = self.examples["train"]
        random.shuffle(val_df)
        val_df = val_df[:k]
        #for example in val_df:
            #prompt += format_cot_example(example)
        prompt += format_cot_example(curr)

        return prompt

    def self_check(self, result_dir, model_n):
        """Checks if all questions have been answered by the model."""
        new_test_examples = []
        model_output_path = os.path.join(result_dir, f"{model_n}_res.json")
        if os.path.exists(model_output_path):
            self.logger.info(f"Found existed results file for model-{model_n}, running through question check on {model_output_path}")
            results = json_loader(model_output_path)
            for curr in tqdm(self.examples['val']):
                if not check_exist(curr.guid, results, self.logger):
                    new_test_examples.append(curr)

            self.logger.info(f"Found {len(self.examples['val'])-len(new_test_examples)} existed answer")
            if not new_test_examples:
                self.logger.info("All questions have existing answers")
                return
        else:
            self.logger.info(f"No existing results file found, running from scratch on model-{model_n}")
            return
        return new_test_examples

    def answer_extract(self, text):
        pattern = r"answer is \(?([0-9])\)?"
        match = re.search(pattern, str(text))
        if match:
            return int(match.group(1))
        else:
            # logging.info("1st answer extract failed\n")
            return extract_again(text)

    def __str__(self):
        return self.base_path

def check_exist(q_id, results, logger):
    """Check if the question_id exists in the results and if it has a prediction."""
    for each in results:
        if q_id == each["guid"]:
            if "pred" in each:
                return True
            elif each["pred"] == None or each["model_output"] == None:
                return False
            else:
                logger.info("No results in existing results, error")
                return False

    return False


def load_json(path):
    data_list = []
    with open(path, "r") as file:
        for line in file:
            try:
                # Parse each line as a JSON object
                json_object = json.loads(line)
                data_list.append(json_object)
            except json.JSONDecodeError as e:
                print(f"Error decoding JSON: {e}")
    return data_list

def extract_again(text):
    match = re.search(r'.*[aA]nswer:\s*([0-9])', str(text))
    if match:
        return int(match.group(1))
    else:
        return None

def format_cot_example(example):
    try:
        choices = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15"]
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
        logging.error(f"Error while formatting example: {e}")


if __name__ == '__main__':
    Hellaswag_Dataset = Hellaswag_Dataset()
    print(Hellaswag_Dataset.examples['train'][0].text_a)

