import os
import unittest
from unittest.mock import patch

from agent.graph import build_graph
from agent.model_config import ModelSpec, build_model_options, default_specs
from agent.ollama_backend import OllamaBackend
from app.session import ChatSession


class ModelRoleTests(unittest.TestCase):
    def test_role_models_are_independent_and_local_needs_no_cloud_factory(self):
        variables = {"FLAVOR_OFFLINE": "1", "FLAVOR_OLLAMA_ROUTER": "router:small",
                     "FLAVOR_OLLAMA_ANSWERER": "answerer:large", "FLAVOR_OLLAMA_URL": "http://127.0.0.1:11434"}
        with patch.dict(os.environ, variables), patch("agent.model_config.create_groq_model") as cloud:
            specs = default_specs("Ollama")
            options = build_model_options(*specs)
            self.assertEqual(options["router"].__self__.model, "router:small")
            self.assertEqual(options["answerer"].__self__.model, "answerer:large")
            cloud.assert_not_called()
            chat = ChatSession(provider="Ollama")
            self.addCleanup(chat.close)
            turn = chat.ask("Thanks!")
            self.assertEqual(turn["telemetry"]["model_call_count"], 0)
            self.assertIsNone(turn["telemetry"]["ttft_ms"])
            cloud.assert_not_called()

    def test_offline_boundary_rejects_cloud_models_and_remote_mcp(self):
        with patch.dict(os.environ, {"FLAVOR_OFFLINE": "1"}), patch("agent.model_config.create_groq_model") as cloud:
            with self.assertRaisesRegex(ValueError, "Offline mode"):
                build_model_options(ModelSpec("groq", "cloud"), ModelSpec("ollama", "local"))
            with self.assertRaisesRegex(ValueError, "loopback MCP"):
                build_graph("http://example.invalid:8000/mcp")
            with self.assertRaisesRegex(ValueError, "Remote Ollama"):
                OllamaBackend("qwen:cloud")
            cloud.assert_not_called()

    def test_ui_can_switch_to_custom_models_and_reset_session(self):
        from streamlit.testing.v1 import AppTest
        from evaluation.reporting import ROOT
        with patch.dict(os.environ, {"FLAVOR_OFFLINE": "0"}):
            app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=45).run()
            app.toggle(key="developer_mode").set_value(True).run()
            next(v for v in app.selectbox if v.label == "Model provider").set_value("Custom").run()
            next(v for v in app.text_input if v.label == "Router").set_value("ollama:qwen2.5:0.5b").run()
            next(v for v in app.text_input if v.label == "Answerer").set_value("ollama:qwen3.5:2b").run()
            chat = app.session_state["chat"]
            self.assertEqual([s.model for s in chat.model_specs], ["qwen2.5:0.5b", "qwen3.5:2b"])
            self.assertFalse(app.exception)
