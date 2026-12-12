"""M0-2 CausalIR 图索引、依赖与拓扑序的可失败契约。纲领坐标：Q1/L0。"""

import pytest

from causal_rsi.ir import CausalIR, If, Lit, Node, Op, Var


def node(nid: str, inputs: tuple[str, ...] = ()) -> Node:
    body = Lit(0) if not inputs else Op("add", (Var(inputs[0]), Lit(1)))
    return Node(nid, "variable", inputs, body, {"source": "graph-test"})


def diamond() -> list[Node]:
    return [
        node("d", ("b", "c")),
        node("c", ("a",)),
        node("e"),
        node("b", ("a",)),
        node("a"),
    ]


def test_index_dependencies_and_topological_order_are_deterministic() -> None:
    graph = CausalIR(diamond())
    reversed_graph = CausalIR(reversed(diamond()))

    assert len(graph) == 5
    assert "a" in graph
    assert "unknown" not in graph
    assert 1 not in graph
    assert tuple(graph.index) == ("a", "b", "c", "d", "e")
    assert tuple(item.nid for item in graph.nodes) == ("a", "b", "c", "d", "e")
    assert graph.node("d").inputs == ("b", "c")
    assert graph.dependencies("d") == ("b", "c")
    assert graph.topological_order == ("a", "b", "c", "d", "e")
    assert reversed_graph.topological_order == graph.topological_order
    assert reversed_graph.nodes == graph.nodes


def test_every_node_follows_all_of_its_dependencies() -> None:
    graph = CausalIR(diamond())
    positions = {nid: index for index, nid in enumerate(graph.topological_order)}
    for item in graph.nodes:
        assert all(positions[dep] < positions[item.nid] for dep in item.inputs)


def test_repeated_dependency_does_not_corrupt_indegree() -> None:
    graph = CausalIR([node("b", ("a", "a")), node("a")])
    assert graph.dependencies("b") == ("a", "a")
    assert graph.topological_order == ("a", "b")


def test_empty_graph_is_valid() -> None:
    graph = CausalIR([])
    assert len(graph) == 0
    assert graph.nodes == ()
    assert graph.topological_order == ()


def test_duplicate_node_id_is_rejected_even_for_equal_nodes() -> None:
    with pytest.raises(ValueError, match="重复节点 id.*'a'"):
        CausalIR([node("a"), node("a")])


def test_dangling_references_are_rejected_deterministically() -> None:
    with pytest.raises(ValueError) as caught:
        CausalIR([node("b", ("missing-b",)), node("a", ("missing-a",))])
    message = str(caught.value)
    assert "悬空引用" in message
    assert message.index("'a' -> 'missing-a'") < message.index("'b' -> 'missing-b'")


def test_ast_variables_must_be_declared_as_node_inputs() -> None:
    undeclared = Node("a", "variable", (), Var("b"), {})
    with pytest.raises(ValueError, match="未在 inputs 声明.*'b'"):
        CausalIR([undeclared, node("b")])


def test_all_nested_ast_variables_are_checked_deterministically() -> None:
    invalid = Node(
        "a",
        "variable",
        ("x",),
        If(Var("x"), Var("z"), Op("add", (Var("y"), Lit(1)))),
        {},
    )
    with pytest.raises(ValueError) as caught:
        CausalIR([invalid, node("x"), node("y"), node("z")])
    message = str(caught.value)
    assert "未在 inputs 声明" in message
    assert message.index("'y'") < message.index("'z'")


@pytest.mark.parametrize(
    "nodes",
    [
        [node("a", ("a",))],
        [node("a", ("b",)), node("b", ("a",))],
        [node("root"), node("a", ("c",)), node("b", ("a",)), node("c", ("b",))],
    ],
)
def test_cycles_are_rejected(nodes: list[Node]) -> None:
    with pytest.raises(ValueError, match="非法环"):
        CausalIR(nodes)


def test_unknown_or_malformed_node_lookup_fails_explicitly() -> None:
    graph = CausalIR([node("a")])
    with pytest.raises(KeyError, match="未知节点 id"):
        graph.node("missing")
    with pytest.raises(KeyError, match="未知节点 id"):
        graph.dependencies("missing")
    with pytest.raises(TypeError, match="节点 id 必须是字符串"):
        graph.node(1)


def test_graph_and_accessors_isolate_mutable_nodes() -> None:
    original = node("a")
    graph = CausalIR([original])

    original.nid = "changed"
    original.meta["source"] = "external-mutation"
    assert graph.node("a").nid == "a"
    assert graph.node("a").meta == {"source": "graph-test"}

    exposed = graph.node("a")
    exposed.body = Lit(99)
    exposed.meta["source"] = "accessor-mutation"
    assert graph.node("a").body == Lit(0)
    assert graph.node("a").meta == {"source": "graph-test"}

    index = graph.index
    index["a"].nid = "index-mutation"
    assert graph.node("a").nid == "a"
    with pytest.raises(TypeError):
        index["b"] = node("b")


def test_construction_revalidates_publicly_mutated_node() -> None:
    invalid = node("a")
    invalid.nid = ""
    with pytest.raises(ValueError, match="Node.nid"):
        CausalIR([invalid])


def test_non_node_members_are_rejected() -> None:
    with pytest.raises(TypeError, match="仅接受 Node"):
        CausalIR([node("a"), object()])
