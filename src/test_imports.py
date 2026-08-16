"""配置层单元测试。

测试验证本地默认模式可以在没有 API Key 的情况下加载配置；不初始化
Embedding、Cross-Encoder、Chroma、Ollama 或 Streamlit，因此适合快速运行。
"""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


class ConfigTests(unittest.TestCase):
    def test_local_defaults_do_not_require_api_key(self):
        from config import GLM_API_KEY, USE_ONLINE_LLM, USE_ONLINE_EMBEDDING

        self.assertIsInstance(GLM_API_KEY, str)
        if not USE_ONLINE_LLM and not USE_ONLINE_EMBEDDING:
            self.assertEqual(os.getenv("GLM_API_KEY", ""), GLM_API_KEY)


if __name__ == "__main__":
    unittest.main()
