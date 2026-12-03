import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from model_utils import FEATURES, load_bundle, predict, to_frame  # noqa: E402

BASE = {
    "CGPA": 7.5, "Internships": 1, "Projects": 1, "Workshops/Certifications": 1,
    "AptitudeTestScore": 75, "SoftSkillsRating": 4.0,
    "ExtracurricularActivities": "No", "PlacementTraining": "No",
    "SSC_Marks": 70, "HSC_Marks": 72,
}


@pytest.fixture(scope="module")
def bundle():
    return load_bundle()


def test_column_order_matches_model(bundle):
    assert list(to_frame(BASE).columns) == FEATURES == bundle["features"]


def test_missing_feature_fails_loudly():
    bad = dict(BASE)
    bad.pop("HSC_Marks")
    with pytest.raises(KeyError):
        to_frame(bad)


def test_dict_order_does_not_matter(bundle):
    reversed_dict = dict(reversed(list(BASE.items())))
    assert predict(bundle, reversed_dict) == pytest.approx(predict(bundle, BASE))


@pytest.mark.parametrize("feature,low,high", [
    ("CGPA", 6.6, 9.0),
    ("AptitudeTestScore", 62, 88),
    ("SSC_Marks", 56, 88),
    ("HSC_Marks", 58, 86),
    ("Projects", 0, 3),
])
def test_more_is_never_worse(bundle, feature, low, high):
    lo = predict(bundle, {**BASE, feature: low})
    hi = predict(bundle, {**BASE, feature: high})
    assert hi >= lo


def test_cgpa_actually_matters(bundle):
    # the old app gave 99.31% for both CGPA 5 and 9.9
    assert predict(bundle, {**BASE, "CGPA": 9.0}) > predict(bundle, {**BASE, "CGPA": 6.6}) + 0.03


def test_weak_profile_is_not_high(bundle):
    weak = {**BASE, "CGPA": 6.6, "Projects": 0, "Internships": 0, "AptitudeTestScore": 60,
            "SSC_Marks": 56, "HSC_Marks": 58,
            "ExtracurricularActivities": "Yes", "PlacementTraining": "Yes"}
    assert predict(bundle, weak) < 0.5


def test_strong_profile_is_high(bundle):
    strong = {**BASE, "CGPA": 9.0, "Projects": 3, "Internships": 2, "AptitudeTestScore": 90,
              "SoftSkillsRating": 4.8, "SSC_Marks": 88, "HSC_Marks": 86,
              "ExtracurricularActivities": "Yes", "PlacementTraining": "Yes"}
    assert predict(bundle, strong) > 0.7
