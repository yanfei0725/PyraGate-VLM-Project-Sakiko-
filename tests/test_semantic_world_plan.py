import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.ast_compiler_adapter import ASTCompilerAdapter, GraphEdge, GraphNode, SceneGraph
from model.semantic_world_plan import compile_semantic_world_plan
from model_causal.causal_graph import CAUSES, CONTACTS, CONTRADICTS, PRECEDES
from model_hwm.world_state import WorldState, WorldObjectState, encode_world_state, field_slice


def _graph():
    return SceneGraph(
        nodes=[GraphNode("actor:cart", "actor", "cart", confidence=0.85, region=(0.1, 0.2, 0.3, 0.4)),
               GraphNode("actor:ball", "actor", "ball", confidence=0.95),
               GraphNode("part:push", "part", "push", role="action", time_range=(0.0, 0.4)),
               GraphNode("part:roll", "part", "roll", role="event", time_range=(0.4, 1.0))],
        edges=[GraphEdge("actor:cart", "actor:ball", "left_of", 0.9),
               GraphEdge("actor:cart", "actor:ball", CONTACTS, 0.91, (0.25, 0.75)),
               GraphEdge("part:push", "part:roll", CAUSES, 0.92),
               GraphEdge("part:push", "part:roll", PRECEDES, 0.93)],
    )


def test_ast_roles_and_world_adjacency_are_aligned():
    plan = compile_semantic_world_plan("", scene_graph=_graph(), n_obj=3)
    world = plan.world_state
    geometry = plan.n3d_view()
    assert world.meta["node_ids"] == ("actor:ball", "actor:cart")
    assert world.mask.tolist() == [[1.0, 1.0, 0.0]]
    assert world.relations[0, 1, 0].item() == pytest.approx(0.85)
    assert not world.relations[0, 0, 1]
    assert geometry.features.shape == (1, 3, 11)
    assert geometry.geometry_known.tolist() == [[False, True, False]]
    assert not geometry.visibility_known.any()
    assert not geometry.features[0, 0].any()
    assert geometry.features[0, 1, :4].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4])
    expected = encode_world_state(WorldState([WorldObjectState("actor:cart")]), n_obj=1)
    assert torch.equal(world.states[0, 1, field_slice("id")], expected.states[0, 0, field_slice("id")])
    assert plan.diagnostics()["event_count"] == 2
    json.dumps(plan.diagnostics())


def test_explicit_transition_uses_video_time_and_distinguishes_edge_kinds():
    plan = compile_semantic_world_plan("", scene_graph=_graph())
    before = plan.cda_view(frame_index=0, num_frames=5)
    during = plan.cda_view(time=0.5)
    after = plan.cda_view(frame_index=4, num_frames=5)
    assert before.active_event_ids == ("part:push",)
    assert during.active_event_ids == ("part:roll",)
    assert during.active_cause_pairs == (("part:push", "part:roll"),)
    assert before.features[0, 4:7].tolist() == [0.0, 0.0, 0.0]
    assert during.features[0, 4:7].tolist() == pytest.approx([0.92, 0.93, 0.85])
    assert after.features[0, 6].item() == 0.0
    assert torch.equal(plan.cda_view(frame_index=2, num_frames=5).features, during.features)
    with pytest.raises(ValueError):
        plan.cda_view()
    with pytest.raises(ValueError):
        plan.cda_view(time=0.5, frame_index=2, num_frames=5)
    with pytest.raises(ValueError):
        plan.cda_view(time=float("nan"))


def test_contradictions_and_low_confidence_stay_soft():
    graph = _graph()
    graph.edges.extend([GraphEdge("actor:cart", "actor:ball", "right_of"),
                        GraphEdge("part:roll", "part:push", CONTRADICTS, 1.0)])
    graph.edges[1].confidence = 0.2
    plan = compile_semantic_world_plan("", scene_graph=graph)
    assert all(item.soft for item in plan.edges)
    view = plan.cda_view(time=0.5)
    assert not view.active_cause_pairs
    assert view.features[0, 4].item() == pytest.approx(0.92 * 0.25)
    assert view.features[0, 7].item() == pytest.approx(0.25)
    assert plan.world_state.relations.max().item() == pytest.approx(0.85 * 0.25)


def test_compiled_scene_keeps_recoverable_ids_without_guessing_causes():
    graph = _graph()
    graph.edges = [GraphEdge("part:push", "part:roll", "follows"), graph.edges[2]]
    compiled_scene = ASTCompilerAdapter().compile(graph)
    plan = compile_semantic_world_plan("ball and cart", compiled_scene=compiled_scene)
    assert plan.world_state.meta["node_ids"][:2] == ("actor:ball", "actor:cart")
    assert all(item.soft for item in plan.edges)
    assert CAUSES not in plan.diagnostics()["edge_types"]
    assert PRECEDES in plan.diagnostics()["edge_types"]
    assert not plan.cda_view(time=0.5).active_cause_pairs


@pytest.mark.parametrize("prompt, kind", [
    ("A boy touches a ball and then the ball rolls", PRECEDES),
    ("A boy pushes the ball, causing the ball to roll", CAUSES),
    ("The ball rolls because the boy pushes the ball", CAUSES),
    ("男孩推球，导致球滚动", CAUSES),
])
def test_weak_prompt_events_do_not_claim_geometry_or_hard_causes(prompt, kind):
    plan = compile_semantic_world_plan(prompt, n_obj=4)
    view = plan.cda_view(time=0.6)
    assert kind in plan.diagnostics()["edge_types"]
    assert plan.diagnostics()["event_count"] == 2
    assert plan.diagnostics()["sources"] == ["prompt_weak"]
    assert all(item.soft for item in plan.edges)
    assert not view.active_cause_pairs
    assert view.features[0, 4 if kind == CAUSES else 5] > 0
    assert not plan.n3d_view().geometry_known.any()
    assert not plan.n3d_view().visibility_known.any()


def test_weak_plan_is_bounded_and_leaves_rng_untouched():
    rng = torch.random.get_rng_state()
    plan = compile_semantic_world_plan("A boy touches a ball, then drops a cup", n_obj=2,
                                       max_nodes=3, max_edges=1)
    assert len(plan.nodes) <= 3
    assert len(plan.edges) <= 1
    assert plan.world_state.states.device.type == "cpu"
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not compile_semantic_world_plan("").world_state.mask.any()
