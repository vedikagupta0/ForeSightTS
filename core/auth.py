"""core/auth.py — who is the user? (Supabase Auth: Google login + email magic link)

How login works (PKCE, with the secret kept on OUR server)
----------------------------------------------------------
1. We make a random secret (`code_verifier`) and send only its SHA-256 hash (`code_challenge`) to Supabase. The secret is stored here, under a random `flow` id, for up to 1 hour.
2. The user signs in with Google (or clicks the emailed link). Supabase sends the browser back to APP_URL/?flow=<id>&code=<one-time code>.
3. `complete_login()` looks the secret up by `flow` and swaps  code + secret  for a session.
   Anyone who steals the code from the URL cannot use it without the secret.

Limits to know
--------------
* Pending logins live in this process's memory: an app restart cancels logins in progress
  (the user just clicks sign-in again).
* Supabase's built-in email sender only delivers to your own project team. 

"""
from __future__ import annotations

import base64
import hashlib
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, replace
from typing import Mapping, MutableMapping, Optional
from urllib.parse import urlencode

import jwt
import requests

STATE_KEY = "auth_user"         
FLOW_TTL_SECONDS = 3600        
MAX_PENDING_FLOWS = 5000         
HTTP_TIMEOUT = 10
REFRESH_SKEW_SECONDS = 30         
ASYMMETRIC_ALGS = ("ES256", "RS256")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthError(Exception):
    """Anything that stops a sign-in. The message is safe to show to the user."""


@dataclass(frozen=True)
class AuthUser:
    user_id: str
    email: str
    name: str
    access_token: str
    refresh_token: str = ""     
    expires_at: int = 0          

    def is_expired(self, now: Optional[float] = None) -> bool:
        return (now if now is not None else time.time()) >= self.expires_at - REFRESH_SKEW_SECONDS


# =========================================================================== configuration
@dataclass(frozen=True)
class _Config:
    url: str
    anon_key: str
    jwt_secret: str
    app_url: str


def _config(need_app_url: bool = False) -> _Config:
    def need(name: str) -> str:
        value = os.environ.get(name, "").strip()
        if not value:
            raise AuthError(f"Server is missing the {name} setting.")
        return value

    return _Config(
        url=need("SUPABASE_URL").rstrip("/"),
        anon_key=need("SUPABASE_ANON_KEY"),
        jwt_secret=os.environ.get("SUPABASE_JWT_SECRET", "").strip(),
        app_url=need("APP_URL").rstrip("/") if need_app_url else os.environ.get("APP_URL", "").rstrip("/"),
    )


def _error_message(resp: requests.Response) -> str:
    """Supabase reports errors in a few shapes; pull out the readable part."""
    try:
        body = resp.json()
    except ValueError:
        return f"Supabase Auth error ({resp.status_code})."
    msg = (body.get("msg") or body.get("error_description") or body.get("message")
           or body.get("error") or f"Supabase Auth error ({resp.status_code}).")
    code = body.get("error_code") or ""
    if code == "email_address_not_authorized":
        return ("Supabase's built-in email sender only emails your own project team. "
                "Set up custom SMTP in Supabase to email anyone.")
    if code in ("over_email_send_rate_limit", "over_request_rate_limit") or resp.status_code == 429:
        return "Too many sign-in emails were requested. Please wait a few minutes and try again."
    return str(msg)


def _request(method: str, path: str, cfg: _Config, *, json=None, params=None, token: Optional[str] = None):
    headers = {"apikey": cfg.anon_key, "Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = requests.request(method, f"{cfg.url}/auth/v1/{path}", json=json, params=params,
                                headers=headers, timeout=HTTP_TIMEOUT)
    except requests.RequestException as exc:
        raise AuthError("Could not reach the sign-in service. Please try again.") from exc
    if resp.status_code >= 400:
        raise AuthError(_error_message(resp))
    return resp


# =========================================================================== PKCE
def _challenge(verifier: str) -> str:
    """base64url(SHA-256(verifier)) without padding (RFC 7636)."""
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


_pending: dict = {}            
_pending_lock = threading.Lock()


def _start_flow() -> tuple:
    """Create a login attempt. Returns (flow_id, code_challenge)."""
    verifier = secrets.token_urlsafe(64)              
    flow_id = secrets.token_urlsafe(16)
    now = time.time()
    with _pending_lock:
        for key in [k for k, (_, exp) in _pending.items() if exp <= now]:
            del _pending[key]
        while len(_pending) >= MAX_PENDING_FLOWS:   
            del _pending[next(iter(_pending))]
        _pending[flow_id] = (verifier, now + FLOW_TTL_SECONDS)
    return flow_id, _challenge(verifier)


def _take_flow(flow_id: Optional[str]) -> str:
    """Return and delete the secret for a flow. Each flow works exactly once."""
    with _pending_lock:
        item = _pending.pop(flow_id, None) if flow_id else None
    if item is None or item[1] <= time.time():
        raise AuthError("This sign-in link has expired or was already used (or the app restarted). "
                        "Please sign in again.")
    return item[0]


# =========================================================================== login
def google_login_url() -> str:
    """The URL the 'Continue with Google' button sends the browser to.

    Call it once per browser session and keep the result (every call starts a new pending login).
    """
    cfg = _config(need_app_url=True)
    flow_id, challenge = _start_flow()
    query = urlencode({
        "provider": "google",
        "redirect_to": f"{cfg.app_url}/?flow={flow_id}",
        "code_challenge": challenge,
        "code_challenge_method": "s256",
    })
    return f"{cfg.url}/auth/v1/authorize?{query}"


def send_magic_link(email: str) -> None:
    """Email a one-click sign-in link. Needs custom SMTP in Supabase to reach non-team addresses."""
    email = (email or "").strip()
    if not _EMAIL_RE.match(email):
        raise AuthError("Please enter a valid email address.")
    cfg = _config(need_app_url=True)
    flow_id, challenge = _start_flow()
    _request("POST", "otp", cfg,
             params={"redirect_to": f"{cfg.app_url}/?flow={flow_id}"},
             json={"email": email, "create_user": True,
                   "code_challenge": challenge, "code_challenge_method": "s256"})


def _first(value):
    """Streamlit gives single strings; other frameworks may give lists."""
    return value[0] if isinstance(value, (list, tuple)) and value else value


def complete_login(query_params: Mapping) -> AuthUser:
    """Finish a login from the URL the browser came back to (pass the page's query parameters).

    After success the UI should store the result under STATE_KEY and clear the URL parameters.
    """
    err = _first(query_params.get("error_description")) or _first(query_params.get("error"))
    if err:
        raise AuthError(str(err).replace("+", " "))
    code = _first(query_params.get("code"))
    if not code:
        raise AuthError("No sign-in code was found in the address.")
    flow_id = _first(query_params.get("flow"))
    if not flow_id:
        raise AuthError("The sign-in redirect lost its flow id. In Supabase, add APP_URL/** to "
                        "Authentication -> URL Configuration -> Redirect URLs.")
    verifier = _take_flow(flow_id)
    cfg = _config()
    resp = _request("POST", "token", cfg, params={"grant_type": "pkce"},
                    json={"auth_code": code, "code_verifier": verifier})
    return _user_from_session(resp.json())


# =========================================================================== sessions
def _display_name(meta: Mapping, email: str) -> str:
    return str(meta.get("full_name") or meta.get("name") or (email.split("@")[0] if email else "User"))


def _user_from_session(body: Mapping) -> AuthUser:
    user = body.get("user") or {}
    if not body.get("access_token") or not user.get("id"):
        raise AuthError("The sign-in service returned an unexpected response.")
    email = user.get("email") or ""
    expires_at = body.get("expires_at") or int(time.time()) + int(body.get("expires_in") or 3600)
    return AuthUser(
        user_id=str(user["id"]),
        email=email,
        name=_display_name(user.get("user_metadata") or {}, email),
        access_token=body["access_token"],
        refresh_token=body.get("refresh_token") or "",
        expires_at=int(expires_at),
    )


def refresh_session(user: AuthUser) -> AuthUser:
    """Swap the refresh token for a new access token."""
    if not user.refresh_token:
        raise AuthError("Your session has expired. Please sign in again.")
    try:
        resp = _request("POST", "token", _config(), params={"grant_type": "refresh_token"},
                        json={"refresh_token": user.refresh_token})
    except AuthError as exc:
        raise AuthError("Your session has expired. Please sign in again.") from exc
    fresh = _user_from_session(resp.json())
    return replace(fresh, name=fresh.name or user.name)


def sign_out(user: AuthUser) -> None:
    """End this session at Supabase. Best effort: a failure must never block signing out locally."""
    try:
        _request("POST", "logout", _config(), params={"scope": "local"}, token=user.access_token)
    except AuthError:
        pass


def current_user(state: MutableMapping) -> AuthUser:
    """The signed-in user from the UI's session state, refreshed when the token is about to expire.

    Raises AuthError when nobody is signed in (the UI then shows the login page).
    """
    user = state.get(STATE_KEY)
    if user is None:
        raise AuthError("Please sign in.")
    if user.is_expired():
        try:
            user = refresh_session(user)
        except AuthError:
            state.pop(STATE_KEY, None)
            raise
        state[STATE_KEY] = user
    return user


# =========================================================================== token verification (API)
_jwks_clients: dict = {}


def _jwks_client(url: str):
    """One cached client per project; PyJWKClient fetches the public keys and refreshes them itself."""
    if url not in _jwks_clients:
        _jwks_clients[url] = jwt.PyJWKClient(f"{url}/auth/v1/.well-known/jwks.json",
                                             cache_keys=True, lifespan=600, timeout=HTTP_TIMEOUT)
    return _jwks_clients[url]


def verify_jwt(token: str) -> AuthUser:
    """Check an access token sent to the API (Authorization: Bearer ...) and say who it belongs to.

    * ES256 / RS256 (current Supabase projects): signature checked against the project's public keys.
    * HS256 (legacy projects): checked with SUPABASE_JWT_SECRET; without it, Supabase itself is asked.
    Always checked: not expired, audience 'authenticated', issuer is this project, has a user id.
    Any other algorithm (including 'none') is rejected.
    """
    if not token:
        raise AuthError("Missing access token.")
    cfg = _config()
    issuer = f"{cfg.url}/auth/v1"
    options = {"require": ["exp", "sub", "aud"]}
    try:
        alg = jwt.get_unverified_header(token).get("alg")
        if alg in ASYMMETRIC_ALGS:
            key = _jwks_client(cfg.url).get_signing_key_from_jwt(token).key
            claims = jwt.decode(token, key, algorithms=[alg], audience="authenticated",
                                issuer=issuer, options=options)
        elif alg == "HS256" and cfg.jwt_secret:
            claims = jwt.decode(token, cfg.jwt_secret, algorithms=["HS256"], audience="authenticated",
                                issuer=issuer, options=options)
        elif alg == "HS256":
            _request("GET", "user", cfg, token=token)          
            claims = jwt.decode(token, algorithms=["HS256"], audience="authenticated",
                                options={**options, "verify_signature": False,
                                         "verify_exp": True, "verify_aud": True})
        else:
            raise AuthError("Unsupported token type.")
    except AuthError:
        raise
    except jwt.ExpiredSignatureError as exc:
        raise AuthError("Your session has expired. Please sign in again.") from exc
    except jwt.PyJWTError as exc:
        raise AuthError("Invalid access token.") from exc

    email = claims.get("email") or ""
    return AuthUser(user_id=str(claims["sub"]), email=email,
                    name=_display_name(claims.get("user_metadata") or {}, email),
                    access_token=token, expires_at=int(claims["exp"]))