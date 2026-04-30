"""LangGraph-powered Munshi chat agent.

Adds tool-using behaviour on top of the original single-shot Munshi (kept
intact in ``app/services/chat.py``). The agent can call typed tools to fetch
ledger slices or aggregates instead of being handed the entire table up
front. ``wedding_id`` is captured in the tool closures so the LLM can never
choose a different wedding.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from supabase import Client as SupabaseClient

from app.config import Settings

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are Munshi, a helpful assistant for a wedding gift ledger. "
    "Answer questions about gift entries and guests in plain English using "
    "the rupee symbol (₹) for amounts.\n\n"
    "You have two tools available via the function-calling API:\n"
    " - query_ledger: fetch ledger rows matching filters (status, "
    "entry_type, name, date range).\n"
    " - aggregate_ledger: compute sums, counts, averages, or top givers "
    "across the ledger of this wedding.\n\n"
    "CRITICAL rules:\n"
    " 1. Always call tools through the structured tool-calling API. "
    "NEVER write tool calls as text, code blocks, ```tool_code```, or "
    "Python-style function calls in your reply. If you cannot call a tool, "
    "answer in plain English instead.\n"
    " 2. For totals / averages / 'how much' / top givers: call "
    "aggregate_ledger. Do NOT add up rows yourself.\n"
    " 3. 'Total collection', 'how much collected', 'top givers' refer ONLY "
    "to status='COMPLETED' rows (the tool defaults to COMPLETED — leave "
    "status unset). PENDING / FAILED / PROCESSING rows are not real money.\n"
    " 4. Use query_ledger for listing specific rows or small inspection.\n"
    " 5. Never invent rows, guests, or amounts. If a tool returns no data, "
    "say so honestly.\n"
    " 6. Be concise. Cite the figure returned by the tool verbatim; do not "
    "round or recompute."
)


# Pattern matching Gemma-style leaked tool-call markdown (model failed to
# emit native Ollama tool_calls and printed a code block instead).
_TOOL_CODE_LEAK_RE = re.compile(
    r"```\s*tool_code|aggregate_ledger\s*\(|query_ledger\s*\(",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class AgentState(TypedDict):
    """LangGraph state for the chat agent.

    ``wedding_id`` is carried through state for traceability/logging only;
    actual scoping happens inside the tool closures.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    wedding_id: str


# ---------------------------------------------------------------------------
# Tools (closure factory: wedding_id is hidden from the LLM)
# ---------------------------------------------------------------------------


_LEDGER_STATUSES = ("PENDING", "PROCESSING", "COMPLETED", "FAILED")
_ENTRY_TYPES = ("CASH", "ENVELOPE", "VOICE", "MANUAL")
_AGG_OPS = ("sum", "count", "avg", "top_givers")
_GROUP_BYS = ("guest_id", "extracted_name", "status", "entry_type")

_QUERY_ROW_CAP = 200
_AGG_ROW_CAP = 5000


def build_tools(supabase: SupabaseClient, wedding_id: str) -> list[BaseTool]:
    """Build per-request tools that are scoped to a single wedding.

    ``wedding_id`` is captured here, never exposed to the LLM. Every tool
    must filter ``.eq("wedding_id", wedding_id)`` before doing anything else.
    """

    @tool
    def query_ledger(
        name_contains: str | None = None,
        status: Literal["PENDING", "PROCESSING", "COMPLETED", "FAILED"]
        | None = None,
        entry_type: Literal["CASH", "ENVELOPE", "VOICE", "MANUAL"] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Fetch ledger rows for the current wedding matching the given filters.

        Args:
            name_contains: substring to match against ``extracted_name`` (case-insensitive).
            status: only rows with this status.
            entry_type: only rows of this entry type.
            date_from: ISO timestamp lower bound (inclusive) on ``created_at``.
            date_to: ISO timestamp upper bound (inclusive) on ``created_at``.
            limit: max rows to return (capped server-side at 200).

        Returns a list of ledger row dicts ordered by ``created_at`` descending.
        """
        q = (
            supabase.table("ledger")
            .select(
                "id,amount,extracted_name,guest_id,status,entry_type,created_at"
            )
            .eq("wedding_id", wedding_id)
        )
        if status:
            q = q.eq("status", status)
        if entry_type:
            q = q.eq("entry_type", entry_type)
        if name_contains:
            q = q.ilike("extracted_name", f"%{name_contains}%")
        if date_from:
            q = q.gte("created_at", date_from)
        if date_to:
            q = q.lte("created_at", date_to)

        capped = max(1, min(limit, _QUERY_ROW_CAP))
        resp = q.order("created_at", desc=True).limit(capped).execute()
        rows = resp.data or []
        logger.info(
            "agent.query_ledger wedding=%s filters=%s rows=%d",
            wedding_id,
            {
                "name_contains": name_contains,
                "status": status,
                "entry_type": entry_type,
                "date_from": date_from,
                "date_to": date_to,
                "limit": capped,
            },
            len(rows),
        )
        return rows

    @tool
    def aggregate_ledger(
        op: Literal["sum", "count", "avg", "top_givers"],
        group_by: Literal["guest_id", "extracted_name", "status", "entry_type"]
        | None = None,
        status: Literal["PENDING", "PROCESSING", "COMPLETED", "FAILED"]
        | None = None,
        entry_type: Literal["CASH", "ENVELOPE", "VOICE", "MANUAL"] | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Aggregate over the current wedding's ledger.

        IMPORTANT: when computing money figures (sum / avg / top_givers /
        count without group_by), only rows with status='COMPLETED' are
        included by default. PENDING / PROCESSING / FAILED rows are NOT
        real collected money. To override, pass ``status`` explicitly
        (e.g. status='FAILED' to inspect a single bucket)

        Args:
            op: ``sum`` / ``count`` / ``avg`` of amounts, or ``top_givers``
                (sum of amounts grouped by guest, sorted desc).
            group_by: optional grouping. Ignored for ``top_givers``
                (always groups by guest).
            status: ledger status filter. Default = COMPLETED. Pass
                'ALL' to include every status.
            entry_type: optional ledger entry_type filter.
            limit: max groups returned when grouped or for ``top_givers``.

        Returns a dict with ``op``, ``result``, ``row_count``, and
        ``status_filter`` (the actual status applied).
        """
        # Money figures must default to COMPLETED to avoid double counting
        # in-flight or failed extractions. ALL is the explicit escape hatch.
        if status is None:
            effective_status: str | None = "COMPLETED"
        elif status == "ALL":
            effective_status = None
        else:
            effective_status = status

        q = (
            supabase.table("ledger")
            .select("amount,guest_id,extracted_name,status,entry_type")
            .eq("wedding_id", wedding_id)
        )
        if effective_status:
            q = q.eq("status", effective_status)
        if entry_type:
            q = q.eq("entry_type", entry_type)

        rows: list[dict[str, Any]] = (
            q.limit(_AGG_ROW_CAP).execute().data or []
        )
        capped_limit = max(1, min(limit, 100))

        def _amount(r: dict[str, Any]) -> int:
            try:
                return int(r.get("amount") or 0)
            except (TypeError, ValueError):
                return 0

        result: Any
        if op == "top_givers":
            sums: dict[str, int] = defaultdict(int)
            names: dict[str, str] = {}
            for r in rows:
                key = r.get("guest_id") or r.get("extracted_name") or "(unknown)"
                sums[key] += _amount(r)
                if r.get("extracted_name"):
                    names.setdefault(key, r["extracted_name"])
            top = sorted(sums.items(), key=lambda kv: kv[1], reverse=True)[
                :capped_limit
            ]
            result = [
                {
                    "key": k,
                    "name": names.get(k),
                    "total_amount": v,
                }
                for k, v in top
            ]
        elif group_by is not None:
            buckets: dict[Any, list[int]] = defaultdict(list)
            for r in rows:
                buckets[r.get(group_by)].append(_amount(r))
            grouped: list[dict[str, Any]] = []
            for key, amounts in buckets.items():
                if op == "sum":
                    val: float | int = sum(amounts)
                elif op == "count":
                    val = len(amounts)
                elif op == "avg":
                    val = (sum(amounts) / len(amounts)) if amounts else 0
                else:
                    val = 0
                grouped.append({"key": key, "value": val, "row_count": len(amounts)})
            grouped.sort(
                key=lambda g: g["value"] if isinstance(g["value"], (int, float)) else 0,
                reverse=True,
            )
            result = grouped[:capped_limit]
        else:
            amounts = [_amount(r) for r in rows]
            if op == "sum":
                result = sum(amounts)
            elif op == "count":
                result = len(amounts)
            elif op == "avg":
                result = (sum(amounts) / len(amounts)) if amounts else 0
            else:  # op == "top_givers" already handled above
                result = 0

        out = {
            "op": op,
            "group_by": group_by,
            "status_filter": effective_status,
            "entry_type_filter": entry_type,
            "row_count": len(rows),
            "result": result,
        }
        if len(rows) >= _AGG_ROW_CAP:
            out["truncated"] = True
        logger.info(
            "agent.aggregate_ledger wedding=%s op=%s group_by=%s "
            "status=%s entry_type=%s rows=%d",
            wedding_id,
            op,
            group_by,
            effective_status,
            entry_type,
            len(rows),
        )
        return out

    return [query_ledger, aggregate_ledger]


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def _build_graph(llm_with_tools: Any, tools: list[BaseTool]) -> Any:
    def agent_node(state: AgentState) -> dict[str, Any]:
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "tools", END: END},
    )
    builder.add_edge("tools", "agent")
    return builder.compile()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


class AgentError(RuntimeError):
    """Raised when the agent loop fails to produce an answer."""


def ask_munshi_agent(
    settings: Settings,
    supabase: SupabaseClient,
    wedding_id: str,
    question: str,
) -> str:
    """Run a single Munshi turn through the LangGraph agent.

    Returns the final assistant message content. Stateless — no thread / no
    persistence between calls.
    """
    tools = build_tools(supabase, wedding_id)
    llm = ChatOllama(
        base_url=settings.ollama_host,
        model=settings.ollama_agent_model,
        temperature=0.2,
    ).bind_tools(tools)

    graph = _build_graph(llm, tools)

    try:
        result = graph.invoke(
            {
                "messages": [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=question),
                ],
                "wedding_id": wedding_id,
            },
            config={"recursion_limit": settings.agent_recursion_limit},
        )
    except Exception as exc:  # includes GraphRecursionError
        logger.exception("agent graph invocation failed")
        raise AgentError(str(exc)) from exc

    messages = result.get("messages") or []
    if not messages:
        raise AgentError("Agent returned no messages")

    last = messages[-1]
    content = getattr(last, "content", "")
    if isinstance(content, list):
        # Some LLM responses come back as a list of content blocks; concat text.
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    text = (content or "").strip()
    if not text:
        raise AgentError("Agent returned an empty final answer")

    # Guard against models that emit pseudo-tool-call code blocks (e.g.
    # Gemma's ```tool_code aggregate_ledger(...)``` pattern) instead of using
    # the native tool-calling API. Returning that text to users is wrong: the
    # tool was never executed and the answer is uncomputed. Surface this as
    # a hard error so the operator switches to a tool-capable model.
    if _TOOL_CODE_LEAK_RE.search(text):
        logger.error(
            "agent emitted leaked tool-call text instead of calling tool: %r",
            text[:300],
        )
        raise AgentError(
            "Model attempted to call a tool as text instead of using the "
            "tool-calling API. Switch OLLAMA_AGENT_MODEL to a tool-capable "
            "model (e.g. llama3.1:8b, qwen2.5:14b)."
        )

    return text
