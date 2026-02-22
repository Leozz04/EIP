from ModelAPI import *


class DeepSeekAPI(ModelAPI):
    def __init__(self, model_name: str,dataset):
        super().__init__(model_name, dataset)
        self.dataset = dataset
        self.endpoint = "https://api.deepseek.com"
        self.api_key = "sk-1d288ec1dc93400092bc3aef9d51e26b"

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
                max_tokens=1024,
                temperature=0,
            )
            logging.info(f"Costing time: {time.time() - start}")
            generated_text = response.choices[0].message.content
            answer_choice = self.dataset.answer_extract(generated_text)
            return answer_choice, generated_text
        except requests.RequestException as e:
            logging.error(f"{self.model_name} API call failed: {e}")
            return None, None


# Example usage


if __name__ == '__main__':
    logging.info('Main program started.')
    dataset = Hellaswag_Dataset()
    #deepseek_coder = DeepSeekAPI(model_name="deepseek-coder-v3", dataset=dataset)
    deepseek_chat = DeepSeekAPI(model_name="deepseek-chat", dataset=dataset)
    deepseek_chat.get_single_inference("What is the capital of France?")
    # Create and start processes
    #p1 = multiprocessing.Process(target=deepseek_coder.batch_inference, args=())
    #p2 = multiprocessing.Process(target=deepseek_chat.batch_inference, args=())
    #p1.start()
    #p2.start()

    # Wait for the processes to finish
    #p1.join()
    #p2.join()

    logging.info('Main program completed.')
