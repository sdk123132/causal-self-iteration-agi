"""M0-1 统一 Node 的种类、结构、序列化及元数据边界契约。"""

import pytest

from causal_rsi.ir import If, Lit, Node, Op, Var


def variable_node() -> Node:
    return Node(
        nid="y",
        kind="variable",
        inputs=("x",),
        body=If(Op("gt", (Var("x"), Lit(0))), Lit("正"), Lit("非正")),
        meta={"source": "unit-test", "evidence": ["e0"], "confidence": 0.5},
    )


@pytest.mark.parametrize("kind", ["variable", "rule"])
def test_unified_node_supports_variable_and_rule_roundtrip(kind: str) -> None:
    original = variable_node()
    node = Node(original.nid, kind, original.inputs, original.body, original.meta)

    assert Node.from_dict(node.to_dict()) == node
    assert Node.from_json(node.to_json()) == node
    assert Node.from_json(node.to_json()).to_json() == node.to_json()
    assert node.to_dict()["inputs"] == ["x"]


def test_node_structural_equality_observes_body_kind_and_meta() -> None:
    node = variable_node()
    assert Node.from_dict(node.to_dict()) == node
    assert Node(node.nid, "rule", node.inputs, node.body, node.meta) != node
    assert Node(node.nid, node.kind, node.inputs, Lit(1), node.meta) != node
    changed_meta = node.to_dict()["meta"]
    changed_meta["confidence"] = 0.75
    assert Node(node.nid, node.kind, node.inputs, node.body, changed_meta) != node


@pytest.mark.parametrize("other", [True, 1.0])
def test_node_meta_equality_distinguishes_json_scalar_types(other) -> None:
    left = Node("n", "variable", (), Lit(0), {"nested": [{"value": 1}]})
    right = Node("n", "variable", (), Lit(0), {"nested": [{"value": other}]})
    assert left != right
    assert left.to_json() != right.to_json()


def test_node_meta_equality_distinguishes_signed_zero() -> None:
    left = Node("n", "variable", (), Lit(0), {"value": 0.0})
    right = Node("n", "variable", (), Lit(0), {"value": -0.0})
    assert left != right
    assert left.to_json() != right.to_json()


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"nid": "", "kind": "variable", "inputs": (), "body": Lit(1)}, ValueError),
        ({"nid": "x", "kind": "external", "inputs": (), "body": Lit(1)}, ValueError),
        ({"nid": "x", "kind": "variable", "inputs": [], "body": Lit(1)}, TypeError),
        ({"nid": "x", "kind": "variable", "inputs": ("",), "body": Lit(1)}, ValueError),
        ({"nid": "x", "kind": "variable", "inputs": (), "body": object()}, TypeError),
        ({"nid": "x", "kind": "variable", "inputs": (), "body": Lit(1), "meta": []}, TypeError),
        ({"nid": "x", "kind": "variable", "inputs": (), "body": Lit(1), "meta": {1: "bad"}}, TypeError),
        ({"nid": "x", "kind": "variable", "inputs": (), "body": Lit(1), "meta": {"x": float("nan")}}, ValueError),
    ],
)
def test_node_rejects_illegal_kind_body_inputs_and_meta(kwargs, error) -> None:
    with pytest.raises(error):
        Node(**kwargs)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("nid", "", ValueError),
        ("kind", "external", ValueError),
        ("inputs", ("",), ValueError),
        ("body", object(), TypeError),
        ("meta", {"bad": float("nan")}, ValueError),
    ],
)
def test_serialization_revalidates_fields_after_public_mutation(field, value, error) -> None:
    node = variable_node()
    setattr(node, field, value)
    with pytest.raises(error):
        node.to_dict()


def test_node_subclass_cannot_expand_kind_whitelist() -> None:
    class ExternalNode(Node):
        KINDS = frozenset({"external"})

    payload = variable_node().to_dict()
    payload["kind"] = "external"
    with pytest.raises(ValueError):
        ExternalNode.from_dict(payload)


def test_meta_is_validated_and_defensively_deep_copied() -> None:
    source = {"evidence": ["e0"]}
    node = Node("x", "variable", (), Lit(1), source)
    source["evidence"].append("external-mutation")
    assert node.meta == {"evidence": ["e0"]}

    exported = node.to_dict()
    exported["meta"]["evidence"].append("export-mutation")
    assert node.meta == {"evidence": ["e0"]}


def test_default_meta_is_not_shared_between_nodes() -> None:
    left = Node("left", "variable", (), Lit(1))
    right = Node("right", "rule", (), Lit(2))
    left.meta["source"] = "left-only"
    assert right.meta == {}


@pytest.mark.parametrize(
    "payload,error",
    [
        ({"nid": "x", "kind": "variable", "inputs": [], "body": {"type": "lit", "value": 1}, "extra": 0}, ValueError),
        ({"nid": "x", "kind": "variable", "body": {"type": "lit", "value": 1}}, ValueError),
        ({"nid": "x", "kind": "variable", "inputs": (), "body": {"type": "lit", "value": 1}}, TypeError),
        ({"nid": "x", "kind": "variable", "inputs": [], "body": {"type": "python", "code": "1"}}, ValueError),
    ],
)
def test_node_deserialization_rejects_malformed_payloads(payload, error) -> None:
    with pytest.raises(error):
        Node.from_dict(payload)


def test_node_meta_defaults_to_empty_when_deserializing_legacy_shape() -> None:
    payload = variable_node().to_dict()
    del payload["meta"]
    restored = Node.from_dict(payload)
    assert restored.meta == {}
