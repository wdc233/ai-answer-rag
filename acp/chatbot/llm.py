import os
from openai import OpenAI
from openai import APIError, APIConnectionError, AuthenticationError, RateLimitError
from typing import Optional, Iterator

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)


def invoke(user_message: str, model_name: str = "qwen-plus") -> str:
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": user_message}]
        )
        content = completion.choices[0].message.content
        return content if content else ""
    except AuthenticationError as e:
        raise ValueError(f"API Key认证失败: {str(e)}")
    except RateLimitError as e:
        raise ValueError(f"请求频率超限，请稍后重试: {str(e)}")
    except APIConnectionError as e:
        raise ValueError(f"网络连接失败，请检查网络: {str(e)}")
    except APIError as e:
        raise ValueError(f"API调用异常: {str(e)}")
    except Exception as e:
        raise ValueError(f"未知错误: {str(e)}")


def invoke_with_stream_log(user_message: str, model_name: str = "qwen-plus") -> str:
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": user_message}],
            stream=True
        )
        result = ""
        for response in completion:
            delta_content = response.choices[0].delta.content
            if delta_content:
                result += delta_content
                print(delta_content, end="", flush=True)
        return result
    except AuthenticationError as e:
        raise ValueError(f"API Key认证失败: {str(e)}")
    except RateLimitError as e:
        raise ValueError(f"请求频率超限，请稍后重试: {str(e)}")
    except APIConnectionError as e:
        raise ValueError(f"网络连接失败，请检查网络: {str(e)}")
    except APIError as e:
        raise ValueError(f"API调用异常: {str(e)}")
    except Exception as e:
        raise ValueError(f"未知错误: {str(e)}")


def invoke_with_stream_iterator(user_message: str, model_name: str = "qwen-plus") -> Iterator[str]:
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": user_message}],
            stream=True
        )
        for response in completion:
            delta_content = response.choices[0].delta.content
            if delta_content:
                yield delta_content
    except AuthenticationError as e:
        raise ValueError(f"API Key认证失败: {str(e)}")
    except RateLimitError as e:
        raise ValueError(f"请求频率超限，请稍后重试: {str(e)}")
    except APIConnectionError as e:
        raise ValueError(f"网络连接失败，请检查网络: {str(e)}")
    except APIError as e:
        raise ValueError(f"API调用异常: {str(e)}")
    except Exception as e:
        raise ValueError(f"未知错误: {str(e)}")
