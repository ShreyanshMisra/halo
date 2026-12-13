from textwrap import dedent

from scripts.verify_python_tasks import reference_outputs


def test_reference_oracle_preserves_python_literals_and_rebuilds_arguments():
    source = dedent("""
        def classify(items, label):
            print('routine stdout')
            if not items:
                return None
            return items.pop(), {label: {1, 3}}
        """)
    arguments = [[[1, 2], ("part", 14)], [[], "empty"]]
    assert reference_outputs(source, "classify", arguments) == [
        (True, (2, {("part", 14): {1, 3}})),
        (True, None),
    ]
    assert arguments == [[[1, 2], ("part", 14)], [[], "empty"]]


def test_reference_oracle_rejects_failed_nonliteral_and_inconsistent_results():
    source = dedent("""
        calls = []

        def score(kind):
            if kind == "invalid":
                raise ValueError("undefined")
            if kind == "opaque":
                return object()
            if kind == "unstable":
                calls.append(kind)
                return len(calls)
            return 42
        """)
    arguments = [["invalid"], ["opaque"], ["unstable"], ["stable"]]
    assert reference_outputs(source, "score", arguments) == [(False, None)] * 3 + [(True, 42)]
