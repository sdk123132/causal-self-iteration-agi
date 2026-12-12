"""M0-2 CausalIR 确定性序列化契约。纲领坐标：Q1/L0。"""

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var


def node(nid: str, inputs: tuple[str, ...] = ()) -> Node:
    body = Lit(0) if not inputs else Op("add", (Var(inputs[0]), Lit(1)))
    return Node(nid, "variable", inputs, body, {"source": "serialization-test"})


def diamond() -> list[Node]:
    return [
        node("d", ("b", "c")),
        node("c", ("a",)),
        node("e"),
        node("b", ("a",)),
        node("a"),
    ]


def test_json_is_independent_of_input_node_order() -> None:
    graph = CausalIR(diamond())
    reversed_graph = CausalIR(reversed(diamond()))

    assert graph.to_json() == reversed_graph.to_json()
    assert [item["nid"] for item in graph.to_dict()["nodes"]] == list(
        graph.topological_order
    )


def test_dict_and_json_roundtrip_preserve_structure() -> None:
    graph = CausalIR(diamond())

    assert CausalIR.from_dict(graph.to_dict()) == graph
    assert CausalIR.from_json(graph.to_json()) == graph
    assert CausalIR.from_json(graph.to_json()).to_json() == graph.to_json()


def test_empty_graph_roundtrip() -> None:
    graph = CausalIR([])
    assert graph.to_dict() == {"nodes": []}
    assert graph.to_json() == '{"nodes":[]}'
    assert CausalIR.from_json(graph.to_json()) == graph


def test_serialization_returns_defensive_fresh_data() -> None:
    graph = CausalIR([node("a")])
    exported = graph.to_dict()
    exported["nodes"][0]["nid"] = "changed"
    exported["nodes"][0]["body"]["value"] = 99
    exported["nodes"][0]["meta"]["source"] = "changed"

    assert graph.node("a").body == Lit(0)
    assert graph.node("a").meta == {"source": "serialization-test"}


def test_structure_equality_is_json_scalar_type_sensitive() -> None:
    int_graph = CausalIR([Node("a", "variable", (), Lit(1), {"flag": True})])
    bool_graph = CausalIR([Node("a", "variable", (), Lit(True), {"flag": 1})])

    assert int_graph != bool_graph
    assert CausalIR.from_json(int_graph.to_json()) == int_graph


def test_structure_equality_preserves_signed_zero() -> None:
    positive = CausalIR([Node("a", "variable", (), Lit(0.0), {})])
    negative = CausalIR([Node("a", "variable", (), Lit(-0.0), {})])

    assert positive != negative
    assert CausalIR.from_json(negative.to_json()) == negative


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        ([], TypeError, "必须是 dict"),
        ({}, ValueError, r"缺少=\['nodes'\]"),
        ({"nodes": [], "extra": 0}, ValueError, r"额外=\['extra'\]"),
        ({"nodes": ()}, TypeError, "nodes 必须是 list"),
        ({"nodes": [0]}, TypeError, "序列化 Node 必须是 dict"),
    ],
)
def test_from_dict_rejects_malformed_schema(value, error, match) -> None:
    with pytest.raises(error, match=match):
        CausalIR.from_dict(value)


def test_from_json_rejects_duplicate_keys_and_non_object_root() -> None:
    with pytest.raises(ValueError, match="重复键: 'nodes'"):
        CausalIR.from_json('{"nodes":[],"nodes":[]}')
    with pytest.raises(ValueError, match="顶层必须是 JSON 对象"):
        CausalIR.from_json("[]")


def test_deserialization_revalidates_graph_invariants() -> None:
    payload = {
        "nodes": [
            {
                "nid": "a",
                "kind": "variable",
                "inputs": ["a"],
                "body": {"type": "lit", "value": 0},
                "meta": {},
            }
        ]
    }
    with pytest.raises(ValueError, match="非法环"):
        CausalIR.from_dict(payload)


def test_arbitrary_precision_int_hash_and_roundtrip() -> None:
    value = 10**5000
    graph = CausalIR([Node("a", "variable", (), Lit(value), {"big": value})])

    assert len(graph.content_hash()) == 64
    assert CausalIR.from_json(graph.to_json()) == graph


def test_lone_surrogate_hash_and_roundtrip() -> None:
    value = chr(0xD800)
    graph = CausalIR([Node("a", "variable", (), Lit(value), {"text": value})])

    assert graph.to_json().isascii()
    assert len(graph.content_hash()) == 64
    assert CausalIR.from_json(graph.to_json()) == graph
