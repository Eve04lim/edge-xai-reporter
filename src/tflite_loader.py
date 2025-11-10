import os
from typing import Optional, Any, Tuple

def _try_import(module_path: str, class_name: str = "Interpreter") -> Optional[Any]:
    """Try to import a specific interpreter class and return it, or None."""
    try:
        if module_path == "ai_edge_litert.interpreter":
            # Google AI Edge LiteRT (recommended)
            from ai_edge_litert.interpreter import Interpreter  # type: ignore
            return Interpreter
        if module_path == "tflite_runtime.interpreter":
            # Lightweight TFLite runtime (e.g., Raspberry Pi)
            import tflite_runtime.interpreter as tflite  # type: ignore
            return tflite.Interpreter
        if module_path == "tensorflow.lite":
            # Fallback to full TensorFlow Lite
            import tensorflow as tf  # type: ignore
            return tf.lite.Interpreter
    except Exception:
        return None
    return None

def get_interpreter(model_path: str):
    """
    Return a TFLite/LiteRT interpreter with robust fallback strategy.
    Priority:
      1) ai-edge-litert (LiteRT, recommended)
      2) tflite_runtime (lightweight)
      3) tensorflow.lite (heaviest fallback)
    """
    candidates = [
        ("ai_edge_litert.interpreter", "Google AI Edge LiteRT (recommended)"),
        ("tflite_runtime.interpreter", "TFLite Runtime (lightweight)"),
        ("tensorflow.lite", "TensorFlow Lite (fallback)"),
    ]
    for module_path, description in candidates:
        InterpreterClass = _try_import(module_path)
        if InterpreterClass is not None:
            try:
                return InterpreterClass(model_path=model_path)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load model '{model_path}' with {description}: {e}"
                ) from e
    raise ImportError(get_installation_guide())

def check_interpreter_availability() -> Tuple[bool, str]:
    """Return (available, description) for the first available interpreter."""
    for module_path, description in [
        ("ai_edge_litert.interpreter", "Google AI Edge LiteRT"),
        ("tflite_runtime.interpreter", "TFLite Runtime"),
        ("tensorflow.lite", "TensorFlow Lite"),
    ]:
        if _try_import(module_path) is not None:
            return True, description
    return False, "No interpreter available"

def get_installation_guide() -> str:
    """Markdown guide for installing a Lite interpreter."""
    return (
        "### TFLite / LiteRT Installation Guide\n\n"
        "**Development (Windows/macOS)**\n"
        "```bash\npip install ai-edge-litert\n```\n\n"
        "**Raspberry Pi (lightweight)**\n"
        "```bash\npip install --no-cache-dir tflite-runtime\n```\n\n"
        "**Compatibility (heavier)**\n"
        "```bash\npip install tensorflow-cpu\n```\n\n"
        "_Note: Packages differ by Python version / architecture. If one fails, try another._"
    )