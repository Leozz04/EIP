from openai import OpenAI

# 设置API基础URL
client = OpenAI(
    api_key="sk-W4FhRUsK50EG61M78JJGbVy0e7KKtuMTlcapYT61bjh00Iom",
    base_url="https://api2.aigcbest.top/v1"  # 使用新的API地址
)

response = client.chat.completions.create(
    model="gpt-4o-mini",  # 使用与CURL示例相同的模型名称
    messages=[
        {"role": "user", "content": "what is 1+1?"}
    ],
    temperature=0.7  # 添加temperature参数
)

print(response.choices[0].message.content)