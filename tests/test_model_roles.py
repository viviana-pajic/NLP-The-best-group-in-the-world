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
        with patch.dict(os.environ, {"FLAVOR_OFFLINE": "0", "GROQ_API_KEY": "test-key"}):
            os.environ.pop("FLAVOR_ROUTER_MODEL", None)
            os.environ.pop("FLAVOR_ANSWERER_MODEL", None)
            app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=45).run()
            app.toggle(key="developer_mode").set_value(True).run()
            provider = app.selectbox(key="control_provider")
            self.assertEqual(provider.options, ["Groq", "Ollama", "Custom"])
            self.assertEqual(provider.value, "Groq")
            groq_models = ["groq:openai/gpt-oss-20b"] * 2
            self.assertEqual([str(s) for s in app.session_state["chat"].model_specs], groq_models)

            provider.set_value("Custom").run()
            custom_models = ["ollama:qwen2.5:3b", "ollama:qwen3.5:9b-q4_K_M"]
            self.assertEqual(app.text_input(key="control_router").value, custom_models[0])
            self.assertEqual(app.text_input(key="control_answerer").value, custom_models[1])
            original_chat = app.session_state["chat"]
            self.assertEqual([str(s) for s in original_chat.model_specs], custom_models)

            app.text_input(key="control_answerer").set_value("ollama:qwen3.5:2b").run()
            chat = app.session_state["chat"]
            self.assertIsNot(chat, original_chat)
            self.assertEqual([str(s) for s in chat.model_specs], [custom_models[0], "ollama:qwen3.5:2b"])

            app.text_input(key="control_router").set_value("ollama:qwen2.5:0.5b").run()
            app.text_input(key="control_answerer").set_value("groq:openai/gpt-oss-120b").run()
            edited_models = ["ollama:qwen2.5:0.5b", "groq:openai/gpt-oss-120b"]
            self.assertEqual([str(s) for s in app.session_state["chat"].model_specs], edited_models)

            for preset in ("Groq", "Ollama"):
                with self.subTest(preset=preset):
                    app.selectbox(key="control_provider").set_value(preset).run()
                    if preset == "Groq":
                        self.assertEqual([str(s) for s in app.session_state["chat"].model_specs], groq_models)
                    app.selectbox(key="control_provider").set_value("Custom").run()
                    self.assertEqual(app.text_input(key="control_router").value, edited_models[0])
                    self.assertEqual(app.text_input(key="control_answerer").value, edited_models[1])
                    self.assertEqual([str(s) for s in app.session_state["chat"].model_specs], edited_models)
            self.assertFalse(app.exception)

    def test_ui_explains_why_strict_offline_hides_cloud_options(self):
        from streamlit.testing.v1 import AppTest
        from evaluation.reporting import ROOT
        with patch.dict(os.environ, {"FLAVOR_OFFLINE": "1"}), patch("agent.model_config.create_groq_model") as cloud:
            app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=45).run()
            app.toggle(key="developer_mode").set_value(True).run()
            self.assertEqual(app.selectbox(key="control_provider").options, ["Ollama"])
            self.assertTrue(any("FLAVOR_OFFLINE=0" in caption.value for caption in app.caption))
            cloud.assert_not_called()
            self.assertFalse(app.exception)
