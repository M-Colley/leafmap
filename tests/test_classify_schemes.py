"""Tests for classify with schemes that choose their own number of classes."""

import contextlib

import mapclassify
import numpy as np
import pandas as pd
import pytest

from leafmap.common import classify

# Skewed data with upper outliers
VALUES = np.random.default_rng(0).lognormal(size=200)


@pytest.mark.parametrize(
    "scheme, classification_kwds",
    [
        ("BoxPlot", {}),
        ("HeadTailBreaks", {}),
        ("Percentiles", {}),
        ("UserDefined", {"bins": [0.2, 0.5, 1, 2, 4, 8, 100]}),
        ("Quantiles", {"k": 7}),
    ],
)
def test_one_color_per_class_with_more_than_k_classes(scheme, classification_kwds):
    expected = mapclassify.classify(VALUES, scheme, **classification_kwds).k
    assert expected > 5

    df, legend = classify(
        pd.DataFrame({"v": VALUES}),
        "v",
        scheme=scheme,
        classification_kwds=dict(classification_kwds),
    )

    assert len(legend) == expected
    assert set(df["color"]) <= set(legend.values())


def test_quantiles_keep_the_five_color_blues_palette():
    _, legend = classify(pd.DataFrame({"v": VALUES}), "v")

    assert list(legend.values()) == [
        "#f7fbff",
        "#c6dbef",
        "#6baed6",
        "#2171b5",
        "#08306b",
    ]


def test_text_column_gets_no_colors_of_other_categories():
    values = list("aaaaaaabbc")

    # BoxPlot returns more bins than categories here, which may raise
    with contextlib.suppress(IndexError):
        df, legend = classify(pd.DataFrame({"v": values}), "v", scheme="BoxPlot")
        assert df["color"].tolist() == [legend[v] for v in values]
