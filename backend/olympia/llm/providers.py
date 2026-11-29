"""The LLM providers Olympia can connect to, as data. Each becomes a connector ``llm_<key>`` (connectors/llm.py).

Two wire protocols cover them: Anthropic's Messages API, and the OpenAI-compatible chat completions API that
OpenAI, Gemini, Grok, OpenRouter, DeepSeek, GLM and Ollama all serve. Adding a provider that speaks one of
them is one entry here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Provider:
    key: str
    label: str
    description: str
    protocol: Literal["openai", "anthropic"]
    base_url: str
    key_url: str = ""                 # where to create an API key ("" = no key needed)
    model_hint: str = ""              # shown under the model field
    max_tokens_param: str = "max_tokens"
    test_path: str = "models"         # GET this to check the key (also the model list, unless it's OpenRouter's key check)
    base_url_help: str = ""
    env_key: str = ""                 # the environment variable exported scripts read the key from
    supports_seed: bool = False       # the chat API takes a "seed" (OpenAI-compatible APIs that document one)

    @property
    def needs_key(self) -> bool:
        return bool(self.key_url)


PROVIDERS: dict[str, Provider] = {p.key: p for p in [
    Provider("anthropic", "Claude (Anthropic)", "Anthropic's Claude models.", "anthropic", "https://api.anthropic.com/v1",
             key_url="https://console.anthropic.com/settings/keys", env_key="ANTHROPIC_API_KEY", model_hint="e.g. claude-sonnet-5-5, claude-haiku-5-5"),
    Provider("openai", "OpenAI", "OpenAI's GPT and reasoning models.", "openai", "https://api.openai.com/v1",
             key_url="https://platform.openai.com/api-keys", env_key="OPENAI_API_KEY", max_tokens_param="max_completion_tokens", supports_seed=True),
    Provider("gemini", "Gemini (Google)", "Google's Gemini models, through their OpenAI-compatible endpoint.", "openai",
             "https://generativelanguage.googleapis.com/v1beta/openai", key_url="https://aistudio.google.com/apikey", env_key="GEMINI_API_KEY"),
    Provider("xai", "Grok (xAI)", "xAI's Grok models.", "openai", "https://api.x.ai/v1", key_url="https://console.x.ai", env_key="XAI_API_KEY", supports_seed=True),
    Provider("openrouter", "OpenRouter", "Hundreds of models from many providers behind one key.", "openai",
             "https://openrouter.ai/api/v1", key_url="https://openrouter.ai/keys", env_key="OPENROUTER_API_KEY", model_hint="provider/model, e.g. anthropic/claude-sonnet-5-5",
             test_path="key"),  # OpenRouter's model list is public: check the key itself
    Provider("deepseek", "DeepSeek", "DeepSeek's chat and reasoning models.", "openai", "https://api.deepseek.com",
             key_url="https://platform.deepseek.com/api_keys", env_key="DEEPSEEK_API_KEY", supports_seed=True),
    Provider("glm", "GLM (Zhipu / Z.ai)", "Zhipu's GLM models.", "openai", "https://open.bigmodel.cn/api/paas/v4",
             key_url="https://open.bigmodel.cn/usercenter/apikeys", env_key="ZHIPUAI_API_KEY", model_hint="e.g. glm-4.6",
             base_url_help="Outside mainland China use Z.ai: https://api.z.ai/api/paas/v4"),
    Provider("ollama", "Ollama (local)", "Models running on your own machine with Ollama: nothing leaves it.", "openai",
             "http://localhost:11434/v1", model_hint="a model you pulled, e.g. llama3.2 (ollama pull llama3.2)",
             base_url_help="Another machine's Ollama: http://<host>:11434/v1", supports_seed=True),
]}
