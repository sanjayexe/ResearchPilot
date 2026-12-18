"""Read deployment secrets from Streamlit, with environment fallback for local use."""

import os


def get_config_value(name: str, default: str | None = None) -> str | None:
    try:
        import streamlit as st
        value = st.secrets.get(name)
        if value is not None:
            return str(value)
    except Exception:
        # Outside Streamlit, or before local secrets are configured, use .env/env.
        pass
    return os.getenv(name, default)
