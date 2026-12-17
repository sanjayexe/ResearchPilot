"""Fail-closed Streamlit OIDC identity helpers."""

from __future__ import annotations

import hashlib


def is_authenticated(user) -> bool:
    """Handle both configured and unconfigured Streamlit UserInfoProxy objects."""
    if user is None:
        return False
    try:
        return bool(user["is_logged_in"])
    except (AttributeError, KeyError, TypeError):
        return False


def authenticated_user_id(user) -> str:
    """Return a stable opaque ID from the trusted OIDC issuer and subject claims."""
    if not is_authenticated(user):
        raise PermissionError("Sign in is required.")
    claims = user.to_dict()
    subject = claims.get("sub")
    issuer = claims.get("iss")
    if not subject or not issuer:
        raise PermissionError("The identity provider did not return a stable OIDC identity.")
    return hashlib.sha256(f"{issuer}\0{subject}".encode()).hexdigest()
