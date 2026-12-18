from dotenv import load_dotenv
from src.config.secrets import get_config_value

load_dotenv()


GEMINI_API_KEY = get_config_value("GEMINI_API_KEY")
GEMINI_MODEL = get_config_value("GEMINI_MODEL")
GROQ_API_KEY = get_config_value("GROQ_API_KEY")
GROQ_MODEL = get_config_value("GROQ_MODEL")


if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from Streamlit Secrets or the local environment")

if not GEMINI_MODEL:
    raise ValueError("GEMINI_MODEL is missing from Streamlit Secrets or the local environment")
