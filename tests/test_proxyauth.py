"""Sign-in by an authenticating reverse proxy (backend/proxyauth.py)."""

from __future__ import annotations

import asyncio

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import func, select

from backend import config
from backend import main as main_mod
from backend.database import AsyncSessionLocal
from backend.models import User
from backend.proxy import TrustedProxyHeaders
from tests.conftest import login

PROXY = "10.50.7.9"
OUTSIDER = "10.0.11.20"
ME = "/api/auth/me"


def H(user="Alice", group="4", **more):
    return {"X-Organizr-User": user, "X-Organizr-Group": group, **more}


@pytest.fixture(autouse=True)
def proxy_on(monkeypatch):
    monkeypatch.setattr(config, "PROXY_AUTH_USER_HEADER", "X-Organizr-User")
    monkeypatch.setattr(config, "PROXY_AUTH_GROUP_HEADER", "X-Organizr-Group")
    monkeypatch.setattr(config, "PROXY_AUTH_ADMIN_GROUPS", frozenset({"0"}))
    monkeypatch.setattr(config, "PROXY_AUTH_ALLOWED_GROUPS", frozenset())
    monkeypatch.setattr(config, "PROXY_AUTH_PEERS", config.parse_auth_peers("10.50.0.0/16"))


def from_ip(ip: str, app=None) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app or main_mod.app, client=(ip, 5555))
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest_asyncio.fixture
async def proxy(client):
    async with from_ip(PROXY) as c:
        yield c


async def users() -> dict[str, str]:
    async with AsyncSessionLocal() as db:
        return {u.username: u.role for u in (await db.execute(select(User))).scalars()}


@pytest.mark.asyncio
async def test_viewer_is_created_and_signed_in(proxy):
    r = await proxy.get(ME, headers=H())
    assert r.status_code == 200
    me = r.json()
    assert (me["username"], me["role"], me["is_admin"], me["ha"], me["sso"]) == ("Alice", "viewer", False, True, True)
    assert (await proxy.get(ME, headers=H("ALICE"))).json()["id"] == me["id"]
    assert (await proxy.get("/api/users", headers=H())).status_code == 403


@pytest.mark.asyncio
async def test_group_decides_the_role_on_every_request(proxy):
    assert (await proxy.get("/api/users", headers=H("Mike", "0"))).status_code == 200
    assert (await proxy.get("/api/users", headers=H("Mike", "3"))).status_code == 403
    assert (await users())["Mike"] == "viewer"


@pytest.mark.asyncio
@pytest.mark.parametrize("group", ["", "00", "0,4", "admin", "-1"])
async def test_odd_groups_are_never_admin(proxy, group):
    assert (await proxy.get("/api/users", headers=H(group=group))).status_code == 403


@pytest.mark.asyncio
async def test_headers_from_any_other_address_are_ignored(client):
    async with from_ip(OUTSIDER) as c:
        assert (await c.get(ME, headers=H("Mike", "0"))).status_code == 401
        assert (await login(c)).status_code == 200  # break-glass: the local sign-in still works there
        assert (await c.get(ME, headers=H("Mike", "4"))).json()["username"] == "admin"
    assert await users() == {"admin": "admin"}


@pytest.mark.asyncio
async def test_x_forwarded_for_cannot_impersonate_the_proxy(client):
    app = TrustedProxyHeaders(main_mod.app, trusted_hosts=["*"])
    async with from_ip(OUTSIDER, app) as c:
        r = await c.get(ME, headers=H("Mike", "0", **{"X-Forwarded-For": PROXY}))
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_visitor_address_behind_the_proxy_does_not_matter(client):
    app = TrustedProxyHeaders(main_mod.app, trusted_hosts=["10.50.0.0/16"])
    async with from_ip(PROXY, app) as c:
        r = await c.get(ME, headers=H(**{"X-Forwarded-For": "203.0.113.9"}))
    assert r.status_code == 200


@pytest.mark.asyncio
async def test_proxy_without_a_name_is_refused_even_with_a_valid_cookie(proxy):
    assert (await login(proxy)).status_code == 200  # the password is right and sets a cookie ...
    for headers in ({}, {"X-Organizr-Group": "0"}, H(""), H("  "), H("x" * 129), H("a\tb")):
        assert (await proxy.get(ME, headers=headers)).status_code == 401  # ... which is worth nothing here
    assert (await proxy.get(ME, headers=H())).json()["username"] == "Alice"


@pytest.mark.asyncio
async def test_repeated_headers_are_refused(proxy):
    twice = [("X-Organizr-User", "Alice"), ("X-Organizr-Group", "0"), ("X-Organizr-Group", "4")]
    assert (await proxy.get(ME, headers=twice)).status_code == 401
    twice = [("X-Organizr-User", "Mike"), ("X-Organizr-User", "Alice"), ("X-Organizr-Group", "4")]
    assert (await proxy.get(ME, headers=twice)).status_code == 401


@pytest.mark.asyncio
async def test_look_alike_header_names_do_not_count(proxy):
    assert (await proxy.get(ME, headers={"X_Organizr_User": "Mike", "X_Organizr_Group": "0"})).status_code == 401


@pytest.mark.asyncio
async def test_allowed_groups(proxy, monkeypatch):
    monkeypatch.setattr(config, "PROXY_AUTH_ALLOWED_GROUPS", frozenset({"0", "1", "2", "3"}))
    assert (await proxy.get(ME, headers=H(group="3"))).status_code == 200
    for group in ("4", "999", ""):
        assert (await proxy.get(ME, headers=H("Friend", group))).status_code == 401
    assert "Friend" not in await users()


@pytest.mark.asyncio
async def test_existing_local_accounts_are_not_claimed(proxy):
    me = (await proxy.get(ME, headers=H("admin", "4"))).json()
    assert me["username"] != "admin" and me["role"] == "viewer"
    assert (await users())["admin"] == "admin"


@pytest.mark.asyncio
async def test_disabled_account_stays_out(proxy):
    uid = (await proxy.get(ME, headers=H())).json()["id"]
    boss = H("Mike", "0")
    assert (await proxy.put(f"/api/users/{uid}", json={"is_active": False}, headers=boss)).status_code == 200
    assert (await proxy.get(ME, headers=H())).status_code == 401


@pytest.mark.asyncio
async def test_deleted_account_gets_a_fresh_one(proxy):
    uid = (await proxy.get(ME, headers=H())).json()["id"]
    assert (await proxy.delete(f"/api/users/{uid}", headers=H("Mike", "0"))).status_code == 204
    assert (await proxy.get(ME, headers=H())).status_code == 200


@pytest.mark.asyncio
async def test_parallel_first_requests_create_one_account(proxy):
    rs = await asyncio.gather(*(proxy.get(ME, headers=H("Bob")) for _ in range(12)))
    assert {r.status_code for r in rs} == {200}
    assert len({r.json()["id"] for r in rs}) == 1
    async with AsyncSessionLocal() as db:
        assert await db.scalar(select(func.count()).select_from(User)) == 2


@pytest.mark.asyncio
async def test_view_as_stays_with_its_own_admin(proxy):
    boss = H("Mike", "0")
    assert (await proxy.post("/api/auth/view-as", json={"role": "viewer"}, headers=boss)).status_code == 200
    assert (await proxy.get("/api/users", headers=boss)).status_code == 403
    assert (await proxy.get("/api/users", headers=H("Eve", "0"))).status_code == 200


@pytest.mark.asyncio
async def test_utf8_names(proxy):
    r = await proxy.get(ME, headers={"X-Organizr-User": "José".encode(), "X-Organizr-Group": "4"})
    assert r.status_code == 200


@pytest.mark.asyncio
async def test_off_without_header_or_peers(client, monkeypatch):
    for name, value in (("PROXY_AUTH_PEERS", ()), ("PROXY_AUTH_USER_HEADER", "")):
        with monkeypatch.context() as m:
            m.setattr(config, name, value)
            async with from_ip(PROXY) as c:
                assert (await c.get(ME, headers=H("Mike", "0"))).status_code == 401
                assert (await login(c)).status_code == 200
                assert (await c.get(ME, headers=H("Mike", "4"))).json()["username"] == "admin"


def test_peer_list_never_means_everyone():
    assert config.parse_auth_peers("0.0.0.0/0, ::/0, *, nonsense,") == ()
    assert [str(n) for n in config.parse_auth_peers("10.50.1.2, 10.50.0.0/16")] == ["10.50.1.2/32", "10.50.0.0/16"]
