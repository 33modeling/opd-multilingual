from opdgrid.v27_table import table


def test_every_finished_problem_count_is_printed():
    s = lambda n, r: {"seeds": n, "r": r}     # noqa: E731
    cell = {"controls": {"before": s(8, 95.0), "after": s(3, 60.5), "prompt": s(0, None)},
            "arms": {"full": {"levels": {"2": {"test": s(2, 71.25)}, "4": {"test": s(0, None)}}}}}
    text = table({"measured": {"mgsm-bn 1.7b": cell}})
    assert "after [3 seeds] r 60.50" in text and "full 2 problems [2 seeds] r 71.25" in text
    assert "4 problems" not in text and "prompt" not in text
    assert "none finished yet" in table({"measured": {}})
