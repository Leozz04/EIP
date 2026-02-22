from Models import *



if __name__ == '__main__':
    kwargs_model = {
        "temperature": 0.7,
        "max_tokens": 20000
    }
    r1 = DeepSeekAPI("deepseek-reasoner",**kwargs_model )
    o1  = OpenAI_O1("o1",**kwargs_model)
    with open("prompt.txt", "r", encoding="utf-8") as f:
        prompt = f.read()
    pred = o1.get_single_inference(prompt)
    print(pred)