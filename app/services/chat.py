from typing import Any

from ollama import Client as OllamaClient

SYSTEM_PROMPT = (
    "You are Munshi, a helpful assistant for a wedding gift ledger. "
    "You answer questions about gift entries and guests in plain English. "
    "Use only the data provided below. If the data does not answer the question, "
    "say so honestly. Be concise. Use the rupee symbol (₹) for amounts."
)

MAX_LEDGER_ROWS = 200
MAX_GUESTS = 200


def _format_ledger(ledger: list[dict[str, Any]]) -> str:
    rows = ledger[:MAX_LEDGER_ROWS]
    if not rows:
        return "(no ledger entries yet)"
    lines = ["id | amount | extracted_name | guest_id | status | entry_type | created_at"]
    for r in rows:
        lines.append(
            f"{r.get('id')} | {r.get('amount')} | {r.get('extracted_name') or '-'} "
            f"| {r.get('guest_id') or '-'} | {r.get('status')} | {r.get('entry_type')} "
            f"| {r.get('created_at')}"
        )
    return "\n".join(lines)


def _format_guests(guests: list[dict[str, Any]]) -> str:
    rows = guests[:MAX_GUESTS]
    if not rows:
        return "(no guests in directory)"
    lines = ["id | name | relation | phone"]
    for g in rows:
        lines.append(
            f"{g.get('id')} | {g.get('name')} | {g.get('relation') or '-'} "
            f"| {g.get('phone') or '-'}"
        )
    return "\n".join(lines)


def build_context(ledger: list[dict[str, Any]], guests: list[dict[str, Any]]) -> str:
    return (
        "LEDGER ENTRIES:\n"
        f"{_format_ledger(ledger)}\n\n"
        "GUEST DIRECTORY:\n"
        f"{_format_guests(guests)}"
    )


def ask_munshi(
    client: OllamaClient,
    model: str,
    question: str,
    ledger: list[dict[str, Any]],
    guests: list[dict[str, Any]],
) -> str:
    context = build_context(ledger, guests)
    response = client.chat(
        model=model,
        options={"temperature": 0.2},
        messages=[
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{context}"},
            {"role": "user", "content": question},
        ],
    )
    return response.get("message", {}).get("content", "").strip()
