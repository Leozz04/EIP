import os
from API.Models import *
from Benchmark.script.CoTBench import *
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
        dataset_name = self.dataset.dataset_name
        option = ''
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
        model_output_path = os.path.join(result_path, f"CoTBench_{save_model_name}-{option}_res.json")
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
                futures = {
                    executor.submit(self.model.get_single_inference, self.dataset.generate_prompt(curr, **kwargs)): curr
                    for curr in batch_df}
                # Process the futures as they complete
                for future in as_completed(futures):
                    curr = futures[future]
                    try:
                        generated_text = future.result()
                        answer_choice = self.dataset.extract_answer(generated_text)
                        if self.dataset.dataset_name == "OlympiadBench":
                            ground_truth = curr.answer[0]
                        elif self.dataset.dataset_name == "gpqa_diamond":
                            ground_truth = "A"
                        else:
                            try:
                                ground_truth = curr.answer
                            except:
                                ground_truth = curr["answer"]
                        curr_item = curr
                        curr = curr.__dict__
                        if self.dataset.dataset_name == "HotpotQA":
                            f1, precision, recall, normalized_prediction = self.dataset.pred_normalize(answer_choice,
                                                                                                       ground_truth)
                            curr['pred'] = normalized_prediction
                            curr['is_equal'] = 1 if self.dataset.is_equal(f1) else 0
                            curr["f1_score"] = f1
                            curr[
                                "pred_precision"] = precision  # how many of the predicted token are same as the ground truth
                            curr["pred_recall"] = recall  # how many of the ground truth tokens are predicted correctly
                            curr['model_outputs'] = generated_text # how many of the ground truth tokens are predicted correctly
                        elif self.dataset.dataset_name == "LegalBench":
                            curr['pred'] = answer_choice
                            curr['is_equal'] = 1 if self.dataset.is_equal(curr['pred'], curr_item) else 0
                            curr['model_outputs'] = generated_text
                        elif self.dataset.dataset_name == "gpqa_diamond":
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
        if model_name == "gpt4o-mini" or model_name == "gpt4o":
            return OpenAI_API(model_name, **kwargs)
        elif model_name == "gemini-1.5-pro-latest":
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
        elif dataset_name == "HotpotQA":
            return HotpotQA()
        elif dataset_name == "CommonsenseQA":
            return CommonsenseQA()
        elif dataset_name == "MATH":

            return MATH()
        elif dataset_name == "GPQA":
            return GPQA()
        elif dataset_name == "Aqua_rat":
            return Aqua_rat()
        elif dataset_name == "LegalBench":
            return LegalBench()
        elif dataset_name == "OlympiadBench":
            print("OlympiadBench")
            return OlympiadBench()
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
    math_datasets= ["Aqua_rat", "OlympiadBench","GSM8K", "MATH", "GPQA","CommonsenseQA", "HotpotQA"]

    kwargs = {
        "CoT_option": "CoT",
        "batch_size": 2,
        "few_shot": 5,
        "test": 0,
        "subject": "",
        "addition": "few-shot",
        "current_prompt": None
    }
    model_setting = {
        "temperature": 0.0
    }
    for dataset_name in math_datasets:
        eval = EvaluationManager("o1-mini", dataset_name, model_settings=model_setting)
        eval.run_batch_inference(**kwargs)
    for dataset_name in math_datasets:
        eval = EvaluationManager("o1-preview", dataset_name, model_settings=model_setting)
        eval.run_batch_inference(**kwargs)
