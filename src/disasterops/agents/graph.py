"""The workflow: a fixed LangGraph state machine, not a conversation between agents.

    intake -> situation awareness -+-> damage ------+
                                   +-> humanitarian +-> allocation -> executive -> (human)
                                   +-> exposure ----+
                 not triggered -> monitoring

The path is decided by code and data, never by model output, and has a fixed length. That
is deliberate: long free-form agent chains fail far more often than short ones.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from disasterops.agents import allocation, awareness, damage, executive, exposure, humanitarian, intake
from disasterops.agents.context import RunContext
from disasterops.geo.network import RoadNetwork
from disasterops.llm import draft_narrative

STEPS = (
    ("intake", "Check data feeds"),
    ("awareness", "Map water and set alert level"),
    ("damage", "Assess buildings"),
    ("humanitarian", "Read public reports"),
    ("exposure", "Count people exposed"),
    ("allocation", "Plan shelters"),
    ("executive", "Write and verify report"),
)
MAX_STEPS = 12


def _merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {**left, **right}


class State(TypedDict):
    done: Annotated[dict[str, Any], _merge]


Progress = Callable[[str, str, float | None], None]


def register_tools(ctx: RunContext) -> None:
    """Bind the only functions agents can reach. Permissions are checked on every call."""

    def routes(demand, shelters, extents):
        assert ctx.pack.roads is not None
        network = RoadNetwork(ctx.pack.roads)
        network.apply_flood([(e.sector, e.probability, e.outer, e.permanent) for e in extents])
        ctx.results["network"] = network
        return allocation.plan_routes(network, demand, shelters)

    def classify(texts):
        p = ctx.models.social.probabilities(texts)
        return p, ctx.models.social.sets(p)

    tools: dict[str, Callable[..., Any]] = {
        "hydrology.return_levels": awareness.return_levels,
        "flood.segment": lambda: awareness.segment(ctx),
        "flood.optical_compare": lambda extents: awareness.optical_compare(ctx, extents),
        "damage.classify": lambda tile: damage.classify_tile(ctx, tile),
        "exposure.buildings": lambda extents: damage.count_buildings(ctx, extents),
        "exposure.population": lambda extents: exposure.count_people(ctx, extents),
        "exposure.homes": lambda extents: exposure.count_in_buildings(ctx, extents),
        "social.classify": classify,
        "social.casualties": humanitarian.casualty_figures,
        "social.locate": lambda posts, categories: humanitarian.locate(ctx, posts, categories),
        "roads.routes": routes,
        "plan.optimise": allocation.optimise,
        "knowledge.search": lambda query, k=4, kinds=None: ctx.knowledge.search(
            query, as_of=ctx.as_of, k=k, kinds=kinds
        ),
        "narrative.draft": lambda claims: draft_narrative(ctx.settings, claims),
    }
    for name, function in tools.items():
        ctx.tools.register(name, function)


def build(ctx: RunContext, progress: Progress = lambda step, state, seconds: None):
    """Compile the graph for one run."""
    register_tools(ctx)
    r = ctx.results

    def node(name: str, work: Callable[[], Any]):
        def step(_state: State) -> dict[str, Any]:
            progress(name, "running", None)
            started = time.perf_counter()
            try:
                r[name] = work()
            except Exception:
                progress(name, "failed", time.perf_counter() - started)
                raise
            seconds = time.perf_counter() - started
            ctx.audit.append("agent.completed", actor=name, run_id=ctx.run_id, seconds=round(seconds, 2))
            progress(name, "done", seconds)
            return {"done": {name: True}}

        return step

    graph = StateGraph(State)
    graph.add_node("intake", node("intake", lambda: intake.run(ctx)))
    graph.add_node("awareness", node("awareness", lambda: awareness.run(ctx, r["intake"])))
    graph.add_node("damage", node("damage", lambda: damage.run(ctx, r["intake"], r["awareness"])))
    graph.add_node("humanitarian", node("humanitarian", lambda: humanitarian.run(ctx, r["intake"])))
    graph.add_node("exposure", node("exposure", lambda: exposure.run(ctx, r["intake"], r["awareness"])))
    graph.add_node(
        "allocation", node("allocation", lambda: allocation.run(ctx, r["intake"], r["awareness"], r["exposure"]))
    )
    graph.add_node("executive", node("executive", lambda: executive.run(ctx)))
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "awareness")
    specialists = ["damage", "humanitarian", "exposure"]
    graph.add_conditional_edges(
        "awareness", lambda _s: specialists if r["awareness"].triggered else END, [*specialists, END]
    )
    graph.add_edge(specialists, "allocation")
    graph.add_edge("allocation", "executive")
    graph.add_edge("executive", END)
    return graph.compile()


def execute(ctx: RunContext, progress: Progress = lambda step, state, seconds: None) -> dict[str, Any]:
    build(ctx, progress).invoke({"done": {}}, {"recursion_limit": MAX_STEPS})
    return ctx.results
