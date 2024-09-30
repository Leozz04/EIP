from ModelAPI import *


class OpenAI_API(ModelAPI):
    def __init__(self, model_name: str, dataset):
        super().__init__(model_name, dataset)
        self.dataset=dataset
        self.endpoint = f"https://lair-lab-swedencentral.openai.azure.com/openai/deployments/{self.model_name}/chat/completions?api-version=2024-02-15-preview"
        self.api_key = "abcd52ed75a14d5ab653de921d0b116a"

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
            "temperature": 0,
            "top_p": 0.95,
            "max_tokens": 1024
        }
        #print(format(str(prompt)))
        try:
            response = requests.post(self.endpoint, headers=headers, json=payload)
            response.raise_for_status()
            response_data = response.json()
            print(format(response_data))
            logging.info(f"Costing time: {time.time() - start}")
            generated_text = response_data["choices"][0]["message"]["content"]
            print(generated_text)
            answer_choice = self.dataset.answer_extract(generated_text)
            return answer_choice, generated_text
        except requests.RequestException as e:
            logging.error(f"{self.model_name} API call failed: {e}")
            return None, None


# Example usage


if __name__ == '__main__':

    dataset = Hellaswag_Dataset()
    gpt4o = OpenAI_API(model_name="gpt4o", dataset=dataset)
    gpt4o_mini = OpenAI_API(model_name="gpt4o-mini", dataset=dataset)

    gpt4o_mini.batch_inference(4)
    gpt4o.batch_inference(4)

