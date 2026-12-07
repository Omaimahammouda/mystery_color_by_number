"""Comptes stockés dans les Secrets Streamlit : [users."email"] salt / hash / admin (PBKDF2-SHA256, 100 000 itérations)."""
import hashlib
import hmac
import secrets
import streamlit as st


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return salt, h


def users():
    try:
        raw = st.secrets.get("users", {})
    except Exception:
        return {}
    out = {}
    for email, u in dict(raw).items():
        try:
            out[email.strip().lower()] = dict(salt=str(u["salt"]), hash=str(u["hash"]),
                                              admin=bool(u.get("admin", False)))
        except Exception:
            continue
    return out


def login(email, password):
    email = (email or "").strip().lower()
    u = users().get(email)
    if not u:
        return None
    _, h = hash_password(password or "", u["salt"])
    if hmac.compare_digest(h, u["hash"]):
        return dict(email=email, admin=u["admin"])
    return None


def secrets_block(email, password, admin):
    salt, h = hash_password(password)
    return f'[users."{email.strip().lower()}"]\nsalt = "{salt}"\nhash = "{h}"\nadmin = {"true" if admin else "false"}\n'


def make_token(email):
    """Jeton signé gardé dans l'URL : reste connecté après actualisation (F5)."""
    import base64
    u = users().get(email)
    if not u:
        return ""
    sig = hmac.new(u["hash"].encode(), email.encode(), hashlib.sha256).hexdigest()[:32]
    return base64.urlsafe_b64encode(f"{email}|{sig}".encode()).decode().rstrip("=")


def verify_token(token):
    import base64
    try:
        raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode()
        email, sig = raw.rsplit("|", 1)
    except Exception:
        return None
    u = users().get(email)
    if not u:
        return None
    good = hmac.new(u["hash"].encode(), email.encode(), hashlib.sha256).hexdigest()[:32]
    return dict(email=email, admin=u["admin"]) if hmac.compare_digest(sig, good) else None
