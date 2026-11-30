import math

import numpy as np
import pytest

from oscardp.stage07.articulation import at, inside, own_speech, pearson


def test_own_speech_groups_word_spans_by_speaker():
    alignment = {"utterances": [{"speaker": "Ann", "words": [{"start": 2., "end": 2.5}, {"start": 1., "end": 1.5}]},
                                {"speaker": "Bob", "words": [{"start": 3., "end": 3.2}]}]}
    assert own_speech(alignment) == {"ANN": [(1., 1.5), (2., 2.5)], "BOB": [(3., 3.2)]}


def test_inside_sorted_spans():
    spans = [(1., 1.5), (2., 2.5)]
    assert inside(1.2, spans) and inside(2., spans)
    assert not inside(1.5, spans) and not inside(0.5, spans) and not inside(3., spans)


def test_interpolate_frame_series_on_movie_time():
    values = at(np.array([0., 10., 20.]), start=100., fps=10., t=np.array([100.05, 100.2, 99.]))
    assert values[0] == pytest.approx(5.) and values[1] == pytest.approx(20.) and math.isnan(values[2])


def test_pearson_ignores_missing_values():
    assert pearson(np.array([1., 2., 3., np.nan]), np.array([2., 4., 6., 1.])) == pytest.approx(1.)
