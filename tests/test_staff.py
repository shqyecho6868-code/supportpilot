"""A human takes over: sees what was done and what is open, and answers the customer."""

from tests.conftest import ALICE, bearer, chat, confirm, query

FRANK, SAM = "cust_006", bearer("staff_001", "staff")
TOO_MUCH = "Please refund ORD-6002"  # $249.99: over the limit, so a human decides


async def test_handover_from_ticket_to_answer(make_client):
    client, _ = await make_client(agent_architecture="single")
    question = (await chat(client, FRANK, "Please refund ORD-6001", session_id="s"))["confirmation"]
    await confirm(client, FRANK, question["thread_id"], "approve")
    turn = await chat(client, FRANK, TOO_MUCH, session_id="s")
    assert "TCK-" in turn["reply"]

    [ticket] = (await client.get("/staff/tickets", headers=SAM)).json()["tickets"]
    assert ticket["order_id"] == "ORD-6002" and ticket["customer"]
    url = f"/staff/tickets/{ticket['id']}"
    seen = (await client.get(url, headers=SAM)).json()
    [refused] = seen["not_done"]
    assert refused["tool"] == "refund_order" and "$100.00 limit" in refused["message"]
    assert seen["done"] == seen["open"] == []  # the refund of the other order is not this matter
    assert TOO_MUCH in [m["content"] for m in seen["conversation"]]

    answer = {"text": "I have approved your refund by hand.", "close": True}
    assert (await client.post(f"{url}/reply", json=answer, headers=SAM)).status_code == 204
    [told] = (await client.get("/notifications", headers=bearer(FRANK))).json()["notifications"]
    assert told["text"] == f"Sam about {ticket['id']}: I have approved your refund by hand."
    assert (await client.get("/notifications", headers=bearer(ALICE))).json()["notifications"] == []
    assert (await client.post(f"{url}/reply", json=answer, headers=SAM)).status_code == 409
    assert (await client.get("/staff/tickets", headers=SAM)).json()["tickets"] == []
    assert (await client.get(url, headers=SAM)).json()["replies"][0]["staff"] == "Sam"


async def test_the_assistant_knows_what_the_human_answered(make_client, gateway):
    client, _ = await make_client(agent_architecture="single")
    await chat(client, FRANK, TOO_MUCH, session_id="s")
    [ticket] = await query("SELECT id FROM tickets")
    reply = {"text": "Your refund is on its way."}
    await client.post(f"/staff/tickets/{ticket['id']}/reply", json=reply, headers=SAM)
    assert reply["text"] in (await gateway.call("list_my_tickets", {}, user_id=FRANK)).content


async def test_customers_have_no_access_to_the_staff_desk(client):
    for method, path in (
        ("GET", "/staff/tickets"),
        ("GET", "/staff/tickets/T"),
        ("POST", "/staff/tickets/T/reply"),
    ):
        kwargs = {"json": {"text": "x"}} if method == "POST" else {}
        assert (await client.request(method, path, headers=bearer(ALICE), **kwargs)).status_code == 403
        assert (await client.request(method, path, **kwargs)).status_code == 401
        assert (await client.request(method, path, headers=SAM, **kwargs)).status_code in (200, 404)
