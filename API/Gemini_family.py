from ModelAPI import *


class GeminiAPI(ModelAPI):
    def __init__(self, model_name: str, dataset):
        super().__init__(model_name, dataset)
        self.dataset = dataset
        self.endpoint = None
        self.api_key = "AIzaSyB5TGhPzT3EkOP0Jx1KG25tMhnNGhKxwsg"
        genai.configure(api_key=self.api_key)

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
                    max_output_tokens=512,
                    temperature=0,
                ),
            )
            logging.info(f"Costing time: {time.time() - start}")
            generated_text = response.text
            answer_choice = self.dataset.answer_extract(generated_text)
            return answer_choice, generated_text
        except requests.RequestException as e:
            logging.error(f"{self.model_name} API call failed: {e}")
            return None, None


if __name__ == '__main__':
    logging.info('Main program started.')
    dataset = Hellaswag_Dataset()
    gemini_pro = GeminiAPI(model_name="gemini-1.5-pro-latest", dataset=dataset)
    gemini_flash = GeminiAPI(model_name="gemini-1.5-flash-latest", dataset=dataset)

    gemini_flash.batch_inference(4)
    gemini_pro.batch_inference(4)