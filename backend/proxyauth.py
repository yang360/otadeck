"""Sign-in by an authenticating reverse proxy (for example Organizr behind Traefik's forwardAuth).

The proxy checks the visitor first and then says who it is in request headers. Off unless PROXY_AUTH_USER_HEADER and
PROXY_AUTH_PEERS are both set. Rules:

* The headers are believed only when the TCP connection itself comes from PROXY_AUTH_PEERS. X-Forwarded-For never
  counts, and from any other address the headers are ignored and the normal sign-in applies.
* A request from such a proxy WITHOUT a usable name is refused (401), whatever cookie it carries: a proxy that forgot
  its login check must not fall back to an older session.
* The proxy must drop these headers when a visitor sends them. Traefik's forwardAuth does so for every header listed
  in authResponseHeaders. A repeated header is refused here as well.
* Existing OTADeck accounts are never claimed by name; each proxy user gets an account of their own.

Local sign-in stays possible from other addresses, for example through `kubectl port-forward`.
"""

from __future__ import annotations

import ipaddress
import logging
import secrets
from dataclasses import dataclass

from fastapi import Request
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend import config
from backend.models import OidcIdentity, User
from backend.proxy import tcp_peer

logger = logging.getLogger("otadeck.audit")

ISSUER = "reverse-proxy"  # the oidc_identities issuer that links a proxy user name to an OTADeck user
MAX_NAME = 128


class Refused(Exception):
    """The request came from the proxy but does not carry an acceptable identity."""


@dataclass(frozen=True)
class ProxyIdentity:
    name: str
    group: str

    @property
    def subject(self) -> str:
        return self.name.lower()

    @property
    def session_id(self) -> str:
        """Marks this person's "view as" cookie; the prefix keeps it apart from Home Assistant ids."""
        return f"proxy:{self.subject}"

    @property
    def is_admin(self) -> bool:
        return self.group in config.PROXY_AUTH_ADMIN_GROUPS


def from_auth_proxy(peer: str | None) -> bool:
    if not config.PROXY_AUTH_USER_HEADER or not config.PROXY_AUTH_PEERS or not peer:
        return False
    try:
        ip = ipaddress.ip_address(peer)
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return any(ip in net for net in config.PROXY_AUTH_PEERS)


def _single(request: Request, header: str) -> str:
    values = request.headers.getlist(header) if header else []
    if len(values) > 1:
        raise Refused(f"{header} sent more than once")
    raw = values[0].strip() if values else ""
    try:
        return raw.encode("latin-1").decode("utf-8")  # header values arrive as latin-1
    except UnicodeError:
        return raw


def identity(request: Request) -> ProxyIdentity | None:
    """Who the proxy says this is; None when the request isn't from the proxy. Raises Refused otherwise."""
    if not from_auth_proxy(tcp_peer(request.scope)):
        return None
    name = _single(request, config.PROXY_AUTH_USER_HEADER)
    group = _single(request, config.PROXY_AUTH_GROUP_HEADER)
    if not name or len(name) > MAX_NAME or not name.isprintable():
        raise Refused("no usable user name")
    if config.PROXY_AUTH_ALLOWED_GROUPS and group not in config.PROXY_AUTH_ALLOWED_GROUPS:
        raise Refused(f"group {group!r} is not allowed")
    return ProxyIdentity(name, group)


async def _find(db: AsyncSession, who: ProxyIdentity) -> User | None:
    return (
        await db.execute(
            select(User)
            .join(OidcIdentity, OidcIdentity.user_id == User.id)
            .where(OidcIdentity.issuer == ISSUER, OidcIdentity.subject == who.subject)
        )
    ).scalar_one_or_none()


async def _create(db: AsyncSession, who: ProxyIdentity) -> User | None:
    from backend.auth import hash_password  # (auth imports this module lazily; avoid the import cycle)
    from backend.oidc import _unique_username, clean_username

    orphan = (
        await db.execute(select(OidcIdentity).where(OidcIdentity.issuer == ISSUER, OidcIdentity.subject == who.subject))
    ).scalar_one_or_none()
    if orphan is not None:  # its account was deleted
        await db.delete(orphan)
        await db.flush()
    user = User(
        username=await _unique_username(db, clean_username(who.name, who.subject)),
        hashed_password=hash_password(secrets.token_urlsafe(32)),  # nobody knows it: the proxy signs them in
        role="admin" if who.is_admin else "viewer",
    )
    db.add(user)
    await db.flush()
    db.add(OidcIdentity(issuer=ISSUER, subject=who.subject, user_id=user.id))
    await db.commit()
    logger.info("audit: created %s from proxy user %s", user.username, who.subject)
    return user


async def sign_in(db: AsyncSession, who: ProxyIdentity) -> User | None:
    """The OTADeck user linked to this proxy user (created on first visit); None if it is disabled.

    The role follows the group on every request; the last active admin is never demoted."""
    user = await _find(db, who)
    if user is None:
        try:
            user = await _create(db, who)
        except IntegrityError:  # the first page load sends several requests at once: another one was faster
            await db.rollback()
            user = await _find(db, who)
    if user is None or not user.is_active:
        return None
    target = "admin" if who.is_admin else "viewer"
    if user.role != target:
        admins = await db.scalar(
            select(func.count()).select_from(User).where(User.role == "admin", User.is_active.is_(True))
        )
        if user.role == "admin" and (admins or 0) <= 1:
            logger.warning("proxy sign-in: kept %s as admin (the last active admin is never demoted)", user.username)
        else:
            logger.info("audit: %s is now %s (from the proxy's group)", user.username, target)
            user.role = target
            await db.commit()
    return user
