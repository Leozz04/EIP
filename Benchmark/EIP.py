import os.path
import random
import string
import sys
import traceback
from abc import ABC, abstractmethod

from httpx import options

from config.paths import get_base_path
from config.utils import *
from config.prompt import *
from config.pred_extraction import *
from config.log import logger
from config.math_judger import MathJudger
#from config.legalbench_evaluation import *

class InputExample(object):
    def __init__(self, item):
        for key, value in item.items():
            setattr(self, key, value)

Structure  ="""Item Aqua_rat keys:
q_id, str, dataset, str, split, str, question, str, options, str, solution, str, answer, str
Item CommonsenseQA keys:
q_id, str, dataset, str, split, str, question, str, options, str, answer, str, uid, str
Item MATH keys:
q_id, str, dataset, str, split, str, answer, str, question, str, solution, str, level, str, type, str
Item OlympiadBench keys:
q_id, str, dataset, str, split, str, answer, str, question, str, solution, str, id, str, context, str, image_1, str, image_2, str, image_3, str, image_4, str, image_5, str, modality, str, difficulty, str, is_multiple_answer, str, unit, str, answer_type, str, error, str, question_type, str, subfield, str, subject, str, language, str
Item gpqa_diamond keys:
q_id, str, dataset, str, split, str, Pre-Revision Question, str, Pre-Revision Correct Answer, str, Pre-Revision Incorrect Answer 1, str, Pre-Revision Incorrect Answer 2, str, Pre-Revision Incorrect Answer 3, str, Pre-Revision Explanation, str, Self-reported question-writing time (minutes), str, Question, str, Correct Answer, str, Incorrect Answer 1, str, Incorrect Answer 2, str, Incorrect Answer 3, str, Explanation, str, Revision Comments (from Question Writer), str, Subdomain, str, Writer's Difficulty Estimate, str, Extra Revised Question, str, Extra Revised Explanation, str, Extra Revised Correct Answer, str, Extra Revised Incorrect Answer 1, str, Extra Revised Incorrect Answer 2, str, Extra Revised Incorrect Answer 3, str, Non-Expert Validator Accuracy, str, Majority Non-Expert Vals Incorrect, str, Expert Validator Accuracy, str, Record ID, str, High-level domain, str, Question Writer, str, Feedback_EV_1, str, Validator Revision Suggestion_EV_1, str, Is First Validation_EV_1, str, Post hoc agreement_EV_1, str, Sufficient Expertise?_EV_1, str, Understand the question?_EV_1, str, Question Difficulty_EV_1, str, Validator Answered Correctly_EV_1, str, Self-reported time (minutes)_EV_1, str, Probability Correct_EV_1, str, Manual Correctness Adjustment_EV_1, str, Expert Validator_EV_1, str, Feedback_EV_2, str, Validator Revision Suggestion_EV_2, str, Is First Validation_EV_2, str, Post hoc agreement_EV_2, str, Sufficient Expertise?_EV_2, str, Understand the question?_EV_2, str, Question Difficulty_EV_2, str, Validator Answered Correctly_EV_2, str, Self-reported time (minutes)_EV_2, str, Probability Correct_EV_2, str, Manual Correctness Adjustment_EV_2, str, Expert Validator_EV_2, str, Feedback_NEV_1, str, Validator Answered Correctly_NEV_1, str, Explanation_NEV_1, str, Self-reported time (minutes)_NEV_1, str, Websites visited_NEV_1, str, Probability Correct_NEV_1, str, Manual Correctness Adjustment_NEV_1, str, Non-Expert Validator_NEV_1, str, Feedback_NEV_2, str, Validator Answered Correctly_NEV_2, str, Explanation_NEV_2, str, Self-reported time (minutes)_NEV_2, str, Websites visited_NEV_2, str, Probability Correct_NEV_2, str, Manual Correctness Adjustment_NEV_2, str, Non-Expert Validator_NEV_2, str, Feedback_NEV_3, str, Validator Answered Correctly_NEV_3, str, Explanation_NEV_3, str, Self-reported time (minutes)_NEV_3, str, Websites visited_NEV_3, str, Probability Correct_NEV_3, str, Manual Correctness Adjustment_NEV_3, str, Non-Expert Validator_NEV_3, str, Expert Validator Disagreement Category, str, Canary String, str
Item LegalBench keys:
q_id, str, dataset, str, split, str, task_name, str, reasoning_category, str, case id, str, statute, str, description, str, question, str, text, str, answer, str, complexity_score, str
Item LegalBench keys:
q_id, str, dataset, str, split, str, task_name, str, reasoning_category, str, text, str, answer, str, description, str, complexity_score, str
Item HotpotQA keys:
q_id, str, dataset, str, split, str, _id, str, answer, str, question, str, supporting_facts, str, context, str, type, str, level, str"""
class CoTBench(ABC):
    def __init__(self, dataset_name):
        self.dataset_name = dataset_name
        self.base_path = os.path.join(get_base_path(), "Benchmark")

        self.result_path = os.path.join(self.base_path, "EIP", "result")
        self.data_path = os.path.join(self.base_path, "EIP", "data")
        self.examples = {"test": [], "val": []}

        self.subject = ""
        self.load_data()

    @abstractmethod
    def load_data(self):
        test_path =os.path.join(self.data_path, "EIP_test.json")
        test_set = json_loader(test_path)
        if not os.path.exists(test_path):
            logger.error(f"File not found: {test_path}")
        else:
            logger.info(f"Loaded {len(test_set)} examples for dataset {self.dataset_name} from {test_path}")
        test_set = [item for item in test_set if item.get("dataset") == self.dataset_name]

        return test_set

    def extract_answer(self,solution):
        try:#"\boxed{X}"
            ans = extract_boxed_answer(solution)
        except Exception as e:
            logger.error(f"Error extracting answer 1st from solution: {solution}. Error: {e}")
            ans = None
        if ans:
            return ans
        else:
            patterns = [
                r'Answer: \((.)\)',
                r'Answer is \((.)\)',
                r'Answer: (.)',
                r'Answer is (.)',
                r'\((.)\)',
                r'Option (.)',
                r'choice is (.)',
                r'option (.)',
                r'answer is (.)',
                r'answer: (.)',
                r'oxed\{(.)\}'
            ]
            for pattern in patterns:
                match = re.search(pattern, solution, re.IGNORECASE)
                if match:
                    return match.group(1).upper()
                else:
                    return ""




    def init_prompt(self,  CoT_option, subject, few_shot=0):
        init_prompt = f"You are a {subject} expert, and you are tasked with answering questions in {subject} with example to reference."
        end_prompt = """\nNow read the question carefully and answer according to the following guidelines:

1. **Answer Formatting**:
   - **Multiple Choice Questions with Options**: Only select from the provided options (e.g., A, B, C, or D). If you calculate a numerical answer (e.g., "10") that matches an option, respond with the corresponding option letter (e.g., "\\boxed{A}"), **not** the number itself. Failing to select the option will be marked as incorrect.
   - **Short Answer Questions**: Provide the final answer in the format "\\boxed{X}", where X is the correct answer. Do not include any additional formatting or explanations inside "\\boxed{}". Do not answer only the serial number as well, Remember if answer is 1.Henry, respond with "\\boxed{Henry}" but not "\\boxed{1}". 

2. **Answer Example**:
   - For multiple choice: If the calculated answer is 10 and "10" corresponds to option C, respond with "\\boxed{C}".
   - For math questions: If the correct answer is "42," respond with "\\boxed{42}".
   - For short answer question other than math, Remember if answer is 1.Henry, respond with "\\boxed{Henry}" but not "\\boxed{1}".
3. **Additional Instructions**:
   - Place any reasoning or calculations outside of the "\\boxed{}" notation if necessary.
   - Use "\\boxed{}" only for the final answer.
4. **Think step by step and answer carefully**.
   - You must think before answering the question.
   - You must answer step by step."""

        if CoT_option == "CoT":
            end_prompt += ""
        if few_shot > 0:
            init_prompt += ""
            end_prompt = "\nYou've finished reading all example" + end_prompt
        return init_prompt, end_prompt

    def self_check(self, examples, model_output_path):
        #Takes in the examples for given dataset, and the path to model output path, and returns the examples that have not been answered by the model
        new_test_examples = []

        # Support both new/old file name prefixes.
        if "EIP_" in model_output_path:
            model_name = model_output_path.split("EIP_", 1)[1].split(".json")[0]
        elif "MetaBench_" in model_output_path:
            model_name = model_output_path.split("MetaBench_", 1)[1].split(".json")[0]
        else:
            model_name = os.path.splitext(os.path.basename(model_output_path))[0]
        if os.path.exists(model_output_path) and examples["test"]:
            logger.info(
                f"Found existed results file for model-{model_name}, running through question check on {model_output_path}")
            results = json_loader(model_output_path)
            dataset_name = examples["test"][0].dataset
            results = [item for item in results if item.get("dataset") == dataset_name] if type(results) is list else []
            logger.info(f"Found {len(results)} existed answer for dataset {dataset_name}")
            test_df = [item for item in examples["test"] if item.dataset == dataset_name]

            for item in test_df:
                if not self.check_exist(item.q_id, results):
                    new_test_examples.append(item)
            if not new_test_examples:
                logger.info("All questions have existing answers")
                return
        else:
            logger.info(f"No existing results file found, running from scratch on model-{model_name}")
            return
        return new_test_examples

    @staticmethod
    def check_exist(q_id, results):
        """Check if the question_id exists in the results and if it has a prediction."""
        for each in results:
            if q_id == each["q_id"]:
                if "model_outputs" in each and each["model_outputs"] =="":
                    return False
                if "pred" in each and each["pred"] is None:
                    return False
                else:
                    return True
        return False

    @abstractmethod
    def is_equal(self, refer, pred):
        pass

    def generate_prompt(self, curr, few_shot_prompt_format,**kwargs):
        current_prompt = kwargs["current_prompt"]
        few_shot = kwargs.get("few_shot", 0)
        CoT_option = kwargs["CoT_option"]
        """
        父类中的生成提示方法，支持少量示例和当前问题的分开处理。

        参数：
        - curr: 当前的问题项。
        - few_shot_prompt_format: 用于生成少量示例的提示格式函数。
        - few_shot: 少量示例的数量。
        - subject: 学科名称。
        - current_prompt: 用于生成当前问题的提示格式函数。
        """
        base_prompt = ""
        if hasattr(curr, 'subject') :
            self.subject = curr.subject
        else:
            self.subject = self.subject
        try:
            # 初始化提示
            init_prompt, end_prompt = self.init_prompt(CoT_option=CoT_option, subject=self.subject, few_shot=kwargs["few_shot"])
            base_prompt += init_prompt

            # 处理少量示例
            if few_shot > 0:
                item = [item for item in self.examples.get("test", []) if item != curr]
                few_shot_items = random.sample(item,
                                               few_shot)
                for i, val in enumerate(few_shot_items):
                    base_prompt += f"\nExample {i + 1}:\n"
                    base_prompt += few_shot_prompt_format(item=val)
                    base_prompt += "\n"

            # 处理当前问题
            base_prompt += end_prompt + "\nQuestion: "
            if current_prompt:
                base_prompt += current_prompt(item=curr)

        except KeyError as e:
            logger.error(f"KeyError: {e} in dataset {self.dataset_name}")
            return f"Error: missing key {e}"

        except Exception as e:
            logger.error(
                f"Error generating prompt for question {curr.q_id} in dataset {self.dataset_name}. Error: {e}")
            logger.debug(traceback.format_exc())
            return None

        return base_prompt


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
                write_jsonl(sorted(res, key=lambda x: int(x["guid"].split('-')[1])), os.path.join(root, file),
                            mode="w+")

    def get_dataset_structure(self):
        data = [item for item in json_loader(os.path.join(self.data_path, f"CoTBench_test.json")) if item.get("dataset") != self.dataset_name]
        for idx, item in enumerate(data):
            if idx > 0 and item.keys() == data[idx - 1].keys():
                pass
            else:
                dataset = item.get("dataset")
                print(f"Item {dataset} keys:")
                print(", ".join(f"{key}, {type(key).__name__}" for key in item.keys()))


class HellaSwag(CoTBench):
    """
    A subclass for the HellaSwag dataset, integrated into EIP.
    """

    def __init__(self, dataset_name="HellaSwag"):
        """
        Initializes the HellaSwag benchmark class with a default dataset_name of 'HellaSwag'.
        Follows the CoTBench pattern of storing only test examples in self.examples by default.
        """
        self.dataset_name = dataset_name

        # Override the parent example store, or keep the parent's structure
        # which sets self.examples = {"test": []}.
        self.examples = {"test": []}

        # Optionally set a "subject" if you want to label the content domain
        self.subject = "Reading Comprehension"
        super().__init__(self.dataset_name)

    def load_data(self):
        test_set = super().load_data()
        for item in test_set:
            example = InputExample(item)
            self.examples["test"].append(example)

    def generate_prompt(self, curr, **kwargs):
        """
        Builds the final prompt used by your large language model.
        Mirrors the structure you use in GSM8K/MATH, etc.
        """
        base_prompt = ""
        CoT_option = kwargs.get("CoT_option", "CoT")
        few_shot = kwargs.get("few_shot", 0)

        # Initialize with your standard instructions, guidelines, etc.
        init_prompt, end_prompt = self.init_prompt(
            CoT_option=CoT_option,
            subject=self.subject,
            few_shot=few_shot
        )
        base_prompt += init_prompt

        # Define how to format few-shot examples
        few_shot_prompt_format = lambda item: self.prompting(item=item, include_solution=True)

        # Define how to format the *current* question
        current_prompt_format = lambda item: self.prompting(item=item, include_solution=False)

        # Use the parent method to handle few-shot sampling + final prompt
        base_prompt = super().generate_prompt(
            curr,
            few_shot_prompt_format,
            CoT_option=CoT_option,
            few_shot=few_shot,
            subject=self.subject,
            current_prompt=current_prompt_format
        )

        return base_prompt

    def prompting(self, item, include_solution=False):
        """
        Formats an individual item (question + context + options + optionally the correct answer).
        This is the typical pattern used in MATH, GSM8K, etc.
        """
        base_prompt = ""

        # Suppose your item has:
        #   - a text_a field = context/passage
        #   - a text_b field = list of possible endings
        #   - label = correct index, if available
        # or if you used `InputExample(item)`, adapt accordingly.

        if hasattr(item, "ctx") :
            base_prompt += f"{item.ctx}\n"
        else:
            base_prompt += f"{item.ctx_a} {item.ctx_b}\n"
        if hasattr(item, "endings") and isinstance(item.endings, list):
            base_prompt += "Options:\n"
            for idx, opt in enumerate(item.endings):
                base_prompt += f"{idx}. {opt}\n"

        # If we’re showing solutions (few-shot examples), reveal the correct label
        if include_solution and hasattr(item, "label") and item.label is not None:
            # Show the final answer
            base_prompt  += f"Answer: "+"\\boxed{"+f"{item.label}"+"}\n"
        else:
            base_prompt += "Answer: "
        return base_prompt

    def is_equal(self, refer, pred):
        """
        For a multiple-choice dataset, check if the predicted index == the reference index.
        If your predictions come back as strings, convert accordingly.
        """
        # `refer` might be the ground-truth label (e.g., an int), `pred` might be an int or str.
        try:
            refer_int = int(refer)
            if isinstance(pred, str):
                pred_int = int(re.search(r'\d+', pred).group()) if isinstance(pred, str) else pred
            else:
                pred_int = int(pred)
            return refer_int == pred_int
        except:
            return False

class GSM8K(CoTBench):
    # q_id: int, dataset: str, split: str, answer: float, question: str, solution: str
    def __init__(self, dataset_name="GSM8K"):
        self.dataset_name = dataset_name
        self.examples = {"test": []}
        super().__init__("GSM8K")
        self.subject  = "Mathematics"

    def load_data(self):
        test_set = super().load_data()
        for item in test_set:
            example = InputExample(item)
            self.examples["test"].append(example)


    def generate_prompt(self, curr, **kwargs):
        base_prompt = ""
        few_shot = kwargs["few_shot"]
        CoT_option = kwargs["CoT_option"]
        subject =self.subject
        try:
            # Initialize prompt
            init_prompt, end_prompt = self.init_prompt(CoT_option=CoT_option, subject=subject, few_shot=few_shot)
            base_prompt += init_prompt

            # Define the prompting functions
            few_shot_prompting = lambda item: self.prompting(
                item=item,
                include_solution=True  # Few-shot examples always include solution
            )

            current_prompting = lambda item: self.prompting(
                item=item,
                include_solution=False  # Current question does not include solution
            )

            # Pass all necessary kwargs to the base class method
            base_prompt = super().generate_prompt(
                curr,
                few_shot_prompting,  # Prompting function for few-shot examples
                CoT_option=CoT_option,
                few_shot=few_shot,
                subject=subject,
                current_prompt=current_prompting  # Prompting function for current question
            )
        except Exception as e:
            logger.error(
                f"Error generating prompt for question {getattr(curr, 'q_id', 'Unknown')} in dataset {self.dataset_name}. Error: {e}")
            logger.debug(traceback.format_exc())
            return None
        return base_prompt

    def is_equal(self, refer, pred):
        judger = MathJudger()
        precisions = 1e-8
        judge_result = judger.judge(refer, pred, precisions)
        return judge_result

    def prompting(self, item, include_solution=False):
        base_prompt = ""

        # Process the question part
        try:
            if hasattr(item, 'question') and item.question:
                base_prompt += item.question + "\n"
        except Exception as e:
            logger.error(f"Item {item} missing 'question' field.", "Error: ", e)
            return

        # Process the answer part
        if include_solution and hasattr(item, 'solution') and item.solution:
            base_prompt += f"Solution: {item.solution}\n"
            base_prompt += f"Answer: {item.answer}\n"
        elif include_solution:
            logger.warning(f"Item {item} has no 'solution'.")

        return base_prompt

class MATH(CoTBench):
    # q_id: int, dataset: str, split: str, answer: str, question: str, solution: str, level: str, type: str
    def __init__(self, dataset_name="MATH"):
        self.dataset_name = dataset_name
        self.examples = {"test": []}
        super().__init__("MATH")
        self.subject = "Mathematics"


    def load_data(self):
        test_set= super().load_data()
        for item in test_set:
            example = InputExample(item)
            self.examples["test"].append(example)


    def generate_prompt(self, curr,**kwargs):
        base_prompt = ""
        CoT_option = kwargs["CoT_option"]
        few_shot = kwargs["few_shot"]
        subject = self.subject
        try:
            # 初始化提示

            init_prompt, end_prompt = self.init_prompt(CoT_option,subject=subject, few_shot=few_shot)
            base_prompt += init_prompt

            # 定义用于少量示例的 prompting，强制包含答案
            few_shot_prompting = lambda item: self.prompting(
                item=item,
                include_solution=True  # 少量示例始终包含答案
            )

            # 定义用于当前问题的 prompting，不包含答案
            current_prompting = lambda item: self.prompting(
                item=item,
                include_solution=False  # 当前问题不包含答案
            )
            base_prompt = super().generate_prompt(
                curr,
                few_shot_prompting,  # Prompting function for few-shot examples
                CoT_option=CoT_option,
                few_shot=few_shot,
                subject=subject,
                current_prompt=current_prompting  # Prompting function for current question
            )
        except KeyError as e:
            logger.error(f"KeyError: {e} in dataset {self.dataset_name}")
            return f"Error: missing key {e}"

        except Exception as e:
            logger.error(
                f"Error generating prompt for question {getattr(curr, 'q_id', 'Unknown')} in dataset {self.dataset_name}. Error: {e}")
            logger.debug(traceback.format_exc())
            return None
        return base_prompt

    def is_equal(self, refer, pred):
        judger = MathJudger()
        precisions = 1e-8
        judge_result = judger.judge(refer, pred, precisions)
        return judge_result


    def prompting(self, item, include_solution=False):
        base_prompt = ""

        # 处理问题部分
        if hasattr(item, 'question') and item.question:
            base_prompt += item.question + "\n"
        else:
            logger.error(f"Item {item} missing 'question' field.")
            base_prompt += "Question not available.\n"

        # 处理答案部分
        if include_solution and hasattr(item, 'solution') and item.solution:
            base_prompt += f"Solution: {item.solution}\n"
            base_prompt += f"Answer: {item.answer}\n"
        elif include_solution:
            logger.warning(f"Item {item} has no 'solution'.")

        return base_prompt


class OlympiadBench(CoTBench):
    # q_id: int, dataset: str, split: str, answer: list, question: str, solution: list, id: int, modality: str, difficulty: str, is_multiple_answer: bool, unit: NoneType, answer_type: str, error: NoneType, question_type: str, subfield: str, subject: str, language: str
    def __init__(self, dataset_name="OlympiadBench"):
        self.dataset_name = dataset_name
        self.examples = {"validation": [], "test": []}
        super().__init__("OlympiadBench")

    def load_data(self):
        test_set, val_set = super().load_data()
        for item in test_set:
            example = InputExample(item)
            self.examples["test"].append(example)
        for item in val_set:
            example = InputExample(item)
            self.examples["validation"].append(example)

    def generate_prompt(self, curr,**kwargs):
        base_prompt = ""
        CoT_option = kwargs["CoT_option"]
        few_shot = kwargs["few_shot"]
        subject = kwargs["subject"]
        try:
            # 初始化提示

            init_prompt, end_prompt = self.init_prompt(CoT_option=CoT_option,subject=curr.subject, few_shot=few_shot)
            base_prompt += init_prompt

            # 定义用于少量示例的 prompting，强制包含答案
            few_shot_prompting = lambda item: self.prompting(
                item=item,
                include_solution=True  # 少量示例始终包含答案
            )

            # 定义用于当前问题的 prompting，不包含答案
            current_prompting = lambda item: self.prompting(
                item=item,
                include_solution=False  # 当前问题不包含答案
            )
            base_prompt = super().generate_prompt(
                curr,
                few_shot_prompting,  # Prompting function for few-shot examples
                CoT_option=CoT_option,
                few_shot=few_shot,
                subject=subject,
                current_prompt=current_prompting  # Prompting function for current question
            )

        except Exception as e:
            logger.error(
                f"Error generating prompt for question {getattr(curr, 'q_id', 'Unknown')} in dataset {self.dataset_name}. Error: {e}")
            logger.debug(traceback.format_exc())
            return None
        return base_prompt


    def is_equal(self, refer, pred):
        judger = MathJudger()
        precisions = 1e-8
        judge_result = judger.judge(refer, pred, precisions)
        return judge_result

    def prompting(self, item, include_solution=False):
        prompt = ""
        if item.is_multiple_answer == True:
            multiple_answer_text = '\\boxed{multiple answers connected with commas}'
        else:
            multiple_answer_text = '\\boxed{answer}'
        unit_text = ''
        if item.unit:
            multiple_answer_text += '(unit)'
            unit_text = ', note that the unit of the answer should not be included in \\boxed{}'
        answer_type_text = get_answer_type_text(item.answer_type, item.is_multiple_answer)
        prompt += \
            (
                f'The following is an {item.question_type} from an International {item.subject} competition. {answer_type_text}\n')
        prompt += f"Question: {item.question}\n"
        if include_solution and item.solution:
            prompt += "Solution: " + ", ".join(item.solution) + "\n"
            prompt += "Answer: "
            for ans in item.answer:
                prompt += f"\\boxed{{{ans}}}"
        else:
            prompt += f'\nPlease calculate the answer according to the given requirements and the information provided. Please use LaTeX format to represent the variables and formulas used in the solution process and results. Give the result explicitly{unit_text}.'
        return prompt


class GPQA(CoTBench):
    def __init__(self,dataset_name = "GPQA" ):
        self.dataset_name = dataset_name
        self.examples = {"test": []}
        super().__init__(self.dataset_name)

    def load_data(self):
        test_set= super().load_data()
        for item in test_set:
            example = InputExample(item)
            self.examples["test"].append(example)

    def generate_prompt(self, item, **kwargs):
        CoT_option = kwargs.get("CoT_option", None)
        few_shot = kwargs.get("few_shot", 0)
        subject = getattr(item, 'Subdomain', 'General')

        base_prompt = ""
        try:
            init_prompt, end_prompt = self.init_prompt(CoT_option, subject=subject, few_shot=few_shot)
            base_prompt += init_prompt

            if few_shot > 0:
                items = self.examples.get("test", [])
                few_shot_items = random.sample([i for i in items if i != item], few_shot)
                for i, val in enumerate(few_shot_items):
                    base_prompt += f"\nExample {i + 1}:\n"
                    base_prompt += self.format_example(val, include_answer=True)
                    base_prompt += "\n"

            base_prompt += end_prompt + "\nQuestion:\n"
            base_prompt += self.format_example(item, include_answer=False)

        except Exception as e:
            logger.error(f"Error generating prompt for question {item.q_id} in dataset {self.dataset_name}. Error: {e}")
            logger.debug(traceback.format_exc())
            return None

        return base_prompt

    def format_example(self, item, include_answer=False):
        prompt = ""
        item = item.__dict__
        options = [item['Correct Answer'], item['Incorrect Answer 1'], item['Incorrect Answer 2'], item['Incorrect Answer 3']]
        letters = ['A', 'B', 'C', 'D']

        prompt += item['Question'] + "\n"
        for idx, option in enumerate(options):
            prompt += f"{letters[idx]}. {option}\n"
        if include_answer:
            prompt += f"Let's think step by step: \n{item['Explanation']}\n"
            prompt += f"Answer: {letters[0]}\n"  # Correct answer is 'A'
        else:
            prompt += "Answer:"

        return prompt


    def is_equal(self, refer, pred):
        correct_letter = 'A'  # Since the correct answer is always option 'A' in our prompt
        if pred == correct_letter:
            return True
        elif pred == "1":
            return True
        else:
            return False

class MMLU_Pro(CoTBench):
    def __init__(self, dataset_name="MMLU_Pro"):

        self.dataset_name = dataset_name

        super().__init__(self.dataset_name)




    def load_data(self):
        test_set = super().load_data()
        val = json_loader(os.path.join(self.data_path, "mmlu_pro_val.json"))
        for item in test_set:
            example = InputExample(item)
            self.examples["test"].append(example)
        for item in val:
            example = InputExample(item)
            self.examples["val"].append(example)
    def generate_prompt(self, item, **kwargs):
        CoT_option = kwargs.get("CoT_option", None)
        few_shot = kwargs.get("few_shot", 0)
        subject = getattr(item, 'category', 'General')


        base_prompt = ""
        try:
            init_prompt, end_prompt = self.init_prompt(CoT_option, subject=subject, few_shot=few_shot)
            base_prompt += init_prompt

            if few_shot > 0:
                items = self.examples.get("val", [])

                subject = getattr(item, 'category')
                few_shot_items = random.sample([i for i in items if i.category==subject], few_shot)
                for i, val in enumerate(few_shot_items):
                    base_prompt += f"\nExample {i + 1}:\n"
                    base_prompt += self.format_example(val, include_answer=True)
                    base_prompt += "\n"

            base_prompt += end_prompt + "\nQuestion:\n"
            base_prompt += self.format_example(item, include_answer=False)

        except Exception as e:
            logger.error(f"Error generating prompt for question {item.q_id} in dataset {self.dataset_name}. Error: {e}")
            logger.debug(traceback.format_exc())
            return None

        return base_prompt

    def format_example(self, item, include_answer=False):
        prompt = ""

        item = item.__dict__
        letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K']
        if item.get("options"):
            options = [i for i in item["options"] ]
        else:
            options = [i for i in item["solution"] ]

        prompt += item['question'] + "\n"
        for idx, option in enumerate(options):
            prompt += f"{letters[idx]}. {option}\n"
        if include_answer:
            prompt += f"Solution:\n{item.get('cot_content')}\nAnswer: "+"\\boxed{"+item["answer"]+"}\n"  # Correct answer is 'A'
        else:
            prompt += "Answer:"

        return prompt

    def is_equal(self, refer, pred):
        return refer.strip().lower() == pred.strip().lower()


class BBH(CoTBench):
    def __init__(self, dataset_name="BBH"):

        self.dataset_name = dataset_name

        super().__init__(self.dataset_name)
        #self.examples = {"test": {"mcq":[],"free":[]}}
        #self.examples = {"test": []}


    def load_data(self):
        test_set = super().load_data()
        for item in test_set:
            example = InputExample(item)
            self.examples["test"].append(example)
    def generate_prompt(self, item, **kwargs):
        CoT_option = kwargs.get("CoT_option", None)
        few_shot = kwargs.get("few_shot", 0)
        base_prompt = ""
        subject = getattr(item, 'subject', 'General')
        try:
            init_prompt, end_prompt = self.init_prompt(CoT_option, subject=subject, few_shot=few_shot)
            base_prompt += init_prompt

            if few_shot > 0:
                cot_path = os.path.join(self.data_path,f"cot-prompts-BBH/{subject}.txt")
                with open(cot_path, "r", encoding="utf-8") as f:
                    for line in f.readlines():
                        base_prompt += line
            base_prompt += end_prompt + "\nQuestion:\n"
            base_prompt += self.format_example(item, include_answer=False)

        except Exception as e:
            logger.error(f"Error generating prompt for question {item.q_id} in dataset {self.dataset_name}. Error: {e}")
            logger.debug(traceback.format_exc())
            return None

        return base_prompt

    def format_example(self, item, include_answer=False):
        prompt = ""

        item = item.__dict__

        prompt += item['question'] + "\n"
        if include_answer:
            prompt += f"Solution:\n{item.get('cot_content')}\nAnswer: "+"\\boxed{"+item["answer"]+"}\n"  # Correct answer is 'A'
        else:
            prompt += "Answer:"

        return prompt

    def is_equal(self, refer, pred):
        if type (refer)==int and type(pred)==int:
            return refer == pred
        return refer.strip().lower() == pred.strip().lower()



if __name__ == '__main__':
    dataset = GSM8K()
    kwargs = {
        "CoT_option": "CoT",
        "batch_size": 8,
        "few_shot": 5,
        "test": 5,
        "subject": "",
        "addition": "few-shot",
        "current_prompt": None
    }
    #example = 500
    print(f"Data length {len(dataset.examples['test'])}")
    #print(f"{dataset.examples['test'][example].__dict__}")
    data = dataset.examples["test"]
    counter = 0
    for i in data[0:2]:
        print(dataset.generate_prompt(i, **kwargs))
        refer = i.answer
        print(refer)
        answer = "Answer: (A)"
        answer = dataset.extract_answer(answer)
        print(answer)
        print(dataset.is_equal(refer, answer))
        counter += 1
        print(counter)
    dataset.self_check(dataset.examples, "result/EIP_HellaSwag_res.json")
