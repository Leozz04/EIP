import os
from API.Models import *
from Benchmark.MetaBench import *
from config.log import logger

class EvaluationManager:
    def __init__(self, model_name, dataset_name, model_settings=None, dataset_settings=None):
        self.model_settings = model_settings
        self.model = self.create_model(model_name, **self.model_settings)
        self.dataset = self.get_bench_instance(dataset_name)
        self.dataset_settings = dataset_settings

    def run_batch_inference(self, **kwargs):
        # Ensure each process sets up its own logger

        logger.info(f"Running batch inference for {self.model.model_name}")
        acc, corr, wrong = self.batch_inference(**kwargs)
        logger.info(f"Model: {self.model.model_name}, Accuracy: {acc}, Correct: {corr}, Wrong: {wrong}")
        return acc, corr, wrong

    def batch_inference(self, **kwargs):
        #Option is used to specify the type of inference to be done, e.g. 0-shot, 1-shot, 2-shot etc.
        result_dir = self.dataset.result_path
        model_name = self.model.model_name
        save_model_name = model_name.split("/")[-1] if "/" in model_name else model_name
        save_model_name = save_model_name.replace("-", "_")
        dataset_name = self.dataset.dataset_name
        test = kwargs['test']
        batch_size = kwargs['batch_size']
        addition = kwargs['addition']
        CoT_option = kwargs['CoT_option']
        few_shot = kwargs['few_shot']
        if addition == "few-shot":
            option = f"{few_shot}-shot"
        elif addition == "zero-shot":
            option = "0-shot"
        else:
            option = "else"
        if CoT_option == "CoT":
            option = f"{option}-CoT"

        result_path = os.path.join(result_dir, option)
        if model_name == "deepseek-chat":
            model_output_path = os.path.join(result_path, f"MetaBench_Deepseek_Chat_V3.json")
        elif model_name == "gpt-4o":
            model_output_path = os.path.join(result_path, f"MetaBench_gpt4o.json")
        elif model_name == "gpt-4o-mini":
            model_output_path = os.path.join(result_path, f"MetaBench_gpt4o_mini.json")
        else:
            model_output_path = os.path.join(result_path, f"MetaBench_{save_model_name}.json")
        logger.info(
            f"Running batch inference for {save_model_name} on {dataset_name}, args:{kwargs}\n Output path: {model_output_path}")
        if not os.path.exists(result_path):
            print(f"Creating directory {result_path}")
            try:
                os.makedirs(result_path)
            except Exception as e:
                logger.error(f"Error creating directory: {e}")
        if not os.path.exists(model_output_path):
            open(model_output_path, "w+").close()

        test_df = self.dataset.examples #test and validation data
        if test == 0:
            new_df = self.dataset.self_check(test_df, model_output_path)
        else:
            new_df = self.dataset.self_check(test_df, model_output_path)
            if new_df is not None:
                new_df = new_df[:test]
        if new_df is None:
            logger.info(f"File {model_output_path} is finished")
            res = sorted(json_loader(model_output_path), key=lambda x: int(x["q_id"]))
            write_jsonl(res, model_output_path, mode="w+")
            # Calculate results and update the summary
            accu, corr, wrong = self.save_res(res)
            with open(os.path.join(result_dir, option, f"{save_model_name}-{option}.txt"), 'a') as f:
                f.write("Average accuracy for dataset {}-{:.4f}\n".format(dataset_name,accu))
            return None, None, None

        logger.info(f"Found {len(new_df)} new questions to answer")
        batch_res = []
        # Initialize the executor once and use it throughout
        with ThreadPoolExecutor(max_workers=8) as executor:
            for i in tqdm(range(0, len(new_df), batch_size)):
                batch_df = new_df[i:i + batch_size]
                #print("First prompt", self.dataset.generate_prompt(batch_df[0], **kwargs))
                futures = {
                    executor.submit(self.model.get_single_inference, self.dataset.generate_prompt(curr, **kwargs)): curr
                    for curr in batch_df}
                # Process the futures as they complete
                for future in as_completed(futures):
                    curr = futures[future]
                    try:
                        generated_text = future.result()
                        print("Generated text: ", generated_text)
                        answer_choice = self.dataset.extract_answer(generated_text)
                        print("Answer choice: ", answer_choice)
                        if self.dataset.dataset_name == "OlympiadBench":
                            ground_truth = curr.answer[0]
                        elif self.dataset.dataset_name == "GPQA":
                            ground_truth = "A"
                        elif self.dataset.dataset_name == "HellaSwag":
                            ground_truth = curr.label
                        else:
                            try:
                                ground_truth = curr.answer
                            except:
                                ground_truth = curr["answer"]
                        curr_item = curr
                        curr = curr.__dict__
                        print("Ground truth: ", ground_truth)
                        print("Is equal: ", self.dataset.is_equal(pred=answer_choice, refer=ground_truth))
                        if self.dataset.dataset_name == "GPQA":
                            curr['pred'] = answer_choice
                            curr['is_equal'] = 1 if self.dataset.is_equal(refer="A", pred=curr['pred']) else 0
                            curr['model_outputs'] = generated_text
                        else:
                            curr['pred'] = answer_choice
                            curr['is_equal'] = 1 if self.dataset.is_equal(pred=curr['pred'], refer=ground_truth) else 0
                            curr['model_outputs'] = generated_text
                        batch_res.append(curr)
                    except Exception as e:
                        logger.error(f"Error while processing: {e}")
                if batch_res:
                    write_jsonl(batch_res, model_output_path, mode="a+")
                    logger.info(f"Generated successfully till {batch_res[-1]['q_id']}")
                    batch_res.clear()
        # Load, sort and save results after all processing is done
        res = sorted(json_loader(model_output_path), key=lambda x: int(x["q_id"]))
        write_jsonl(res, model_output_path, mode="w+")

        # Calculate results and update the summary
        accu, corr, wrong = self.save_res(res)
        with open(os.path.join(result_path, f"{save_model_name}-{option}.txt"), 'a') as f:
            f.write("Average accuracy for dataset {}-{:.4f}\n".format(dataset_name,accu))

        return accu, corr, wrong

    def create_model(self, model_name: str, **kwargs):
        model_name = model_name.lower()
        if model_name == "gpt-4o-mini" or model_name == "gpt4o":
            return OpenAI_O1(model_name, **kwargs)
        elif model_name.startswith("gemini"):
            return GeminiAPI(model_name, **kwargs)
        elif model_name.startswith("deepseek"):
            return DeepSeekAPI(model_name, **kwargs)
        elif model_name.startswith("meta-llama"):
            return Together_API(model_name, **kwargs)
        elif model_name.startswith("o1"):
            return OpenAI_O1(model_name, **kwargs)
        else:
            raise ValueError(f"Unknown model name: {model_name}")

    def get_bench_instance(self, dataset_name):
        if dataset_name == "GSM8K":
            return GSM8K()
        elif dataset_name == "MATH":
            return MATH()
        elif dataset_name == "HellaSwag":
            return HellaSwag()
        elif dataset_name == "GPQA":
            return GPQA()
        elif dataset_name == "BBH":
            return BBH()
        elif dataset_name == "MMLU_Pro":
            return MMLU_Pro()
        else:
            raise ValueError(f"Unknown dataset name: {dataset_name}")

    def calculate_metrics(self, results):
        # Calculate accuracy, F1 score, or other relevant metrics
        pass

    def save_res(self, results):
        correct = sum(result['is_equal'] for result in results)
        accuracy = correct / len(results) if results else 0
        return accuracy, correct, len(results) - correct


if __name__ == '__main__':
    #datasets = ["GSM8K", "HotpotQA", "MATH", "Aqua_rat", "LegalBench", "OlympiadBench"]
    math_datasets= [ "MATH", "GPQA", "BBH", "MMLU_Pro","HellaSwag", "GSM8K"]

    kwargs = {
        "CoT_option": "CoT",
        "batch_size": 16,
        "few_shot": 5,
        "test": 0,
        "subject": "",
        "addition": "few-shot",
        "current_prompt": None
    }
    model_setting = {
        "temperature": 0.1,
        "max_tokens": 1024
    }
    for dataset_name in math_datasets:

        eval = EvaluationManager("gemini-1.5-flash-002", dataset_name, model_settings=model_setting)
        eval.run_batch_inference(**kwargs)


