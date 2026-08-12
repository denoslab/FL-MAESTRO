# tests/test_model_backend.py
"""Tests for model backend configuration (local vLLM vs OpenAI API)."""
import pytest
from unittest.mock import patch, MagicMock
from src.agent.specialists import create_model_backend, ModelBackendConfig


def test_default_backend_is_openai():
    """Default config should use OpenAI platform."""
    config = ModelBackendConfig()
    assert config.platform_name == "openai"
    assert config.model_type == "gpt-4.1-mini"


def test_local_backend_config():
    """Local backend should set VLLM platform and model path."""
    config = ModelBackendConfig(
        platform_name="vllm",
        model_type="Qwen/Qwen2.5-7B-Instruct",
        api_base_url="http://localhost:8000/v1",
    )
    assert config.platform_name == "vllm"
    assert config.model_type == "Qwen/Qwen2.5-7B-Instruct"
    assert config.api_base_url == "http://localhost:8000/v1"


def test_create_model_backend_openai():
    """create_model_backend with default config should use OpenAI."""
    config = ModelBackendConfig()
    with patch("src.agent.specialists.ModelFactory") as mock_factory:
        mock_factory.create.return_value = MagicMock()
        model = create_model_backend(config)
        mock_factory.create.assert_called_once()
        call_kwargs = mock_factory.create.call_args
        assert call_kwargs.kwargs.get("model_platform").value == "openai"


def test_create_model_backend_vllm():
    """create_model_backend with vllm config should use VLLM platform."""
    config = ModelBackendConfig(
        platform_name="vllm",
        model_type="Qwen/Qwen2.5-7B-Instruct",
        api_base_url="http://localhost:8000/v1",
    )
    with patch("src.agent.specialists.ModelFactory") as mock_factory:
        mock_factory.create.return_value = MagicMock()
        model = create_model_backend(config)
        mock_factory.create.assert_called_once()
        call_kwargs = mock_factory.create.call_args
        assert call_kwargs.kwargs.get("model_platform").value == "vllm"


def test_coordinator_accepts_backend_config():
    """OrchestrationCoordinator should accept ModelBackendConfig."""
    from src.agent.coordinator import OrchestrationCoordinator
    config = ModelBackendConfig(
        platform_name="vllm",
        model_type="Qwen/Qwen2.5-7B-Instruct",
        api_base_url="http://localhost:8000/v1",
    )
    with patch("src.agent.specialists.ModelFactory") as mock_spec, \
         patch("src.agent.coordinator.ModelFactory") as mock_coord, \
         patch("src.agent.specialists.ChatAgent"), \
         patch("src.agent.coordinator.ChatAgent"):
        mock_spec.create.return_value = MagicMock()
        mock_coord.create.return_value = MagicMock()
        coord = OrchestrationCoordinator(backend_config=config)
        # All 4 model instances created via specialists.ModelFactory (create_model_backend)
        assert mock_spec.create.call_count == 4  # 3 specialists + 1 coordinator
        for call in mock_spec.create.call_args_list:
            assert call.kwargs.get("model_platform").value == "vllm"


def test_coupled_strategy_accepts_backend_config():
    """JointFLCoupled should pass backend config through."""
    from src.agent.coordinator import JointFLCoupled
    config = ModelBackendConfig(
        platform_name="vllm",
        model_type="Qwen/Qwen2.5-7B-Instruct",
        api_base_url="http://localhost:8000/v1",
    )
    with patch("src.agent.specialists.ModelFactory") as mock_spec, \
         patch("src.agent.coordinator.ModelFactory") as mock_coord, \
         patch("src.agent.specialists.ChatAgent"), \
         patch("src.agent.coordinator.ChatAgent"):
        mock_spec.create.return_value = MagicMock()
        mock_coord.create.return_value = MagicMock()
        strategy = JointFLCoupled(backend_config=config)
        assert strategy.name == "JointFL-Coupled"
