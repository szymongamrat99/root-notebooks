import math
import unittest

import ROOT

from utils.hist_utils import (
    fill_1D_histogram_simple, fill_2D_histogram_simple,
    interference_weighting_channels,
)


ROOT.gInterpreter.AddIncludePath("/workspace/KLOE/src/Include/Codes/inc")
if ROOT.gSystem.Load("/workspace/KLOE/Include/Codes/libLibRec.so") < 0:
    raise RuntimeError("Cannot load LibRec")
if not ROOT.gInterpreter.Declare("#include <interference.h>"):
    raise RuntimeError("Cannot load interference.h")


class InterferenceHistogramTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            (1, 0.5, -1.0, True), (1, 1.5, 4.0, True),
            (7, 0.5, 1.0, True), (7, 1.5, 5.0, True),
            (1, 0.5, 2.0, False), (1, 1.5, 6.0, False),
            (7, 0.5, 2.0, False), (7, 1.5, 7.0, False),
            (3, 0.5, 3.0, True), (3, 1.5, 3.0, False),
        ]
        self.df = (
            ROOT.RDataFrame(len(self.events))
            .Define("mctruth", "std::array<int, 10>{1,1,7,7,1,1,7,7,3,3}[rdfentry_]")
            .Define("x", "std::array<double, 10>{0.5,1.5,0.5,1.5,0.5,1.5,0.5,1.5,0.5,1.5}[rdfentry_]")
            .Define("y", "std::array<double, 10>{0.5,1.5,1.5,0.5,1.5,0.5,0.5,1.5,0.5,1.5}[rdfentry_]")
            .Define("Delta_t_MC", "std::array<double, 10>{-1.,4.,1.,5.,2.,6.,2.,7.,3.,3.}[rdfentry_]")
            .Define("hasKsPM", "std::array<bool, 10>{true,true,true,true,false,false,false,false,true,false}[rdfentry_]")
        )
        self.model = {"cut": {
            "full": {"x": {"n_bins": 2, "range_x": [0, 2]},
                     "y": {"n_bins": 2, "range_x": [0, 2]}},
            "zoom": {"x": {"n_bins": 1, "range_x": [0, 1]},
                     "y": {"n_bins": 1, "range_x": [0, 1]}},
        }}

    def expected(self, events, truth, upper):
        selected = [e for e in events if e[0] == truth]
        interference = ROOT.KLOE.interference()
        function = (interference.fit_function if truth == 1
                    else interference.fit_function_symmetric)
        weights = [function(e[2]) for e in selected]
        factor = len(selected) / sum(weights) if weights else 0
        return [
            (sum(w * factor for e, w in zip(selected, weights) if int(e[1]) == bin_index),
             math.sqrt(sum((w * factor) ** 2 for e, w in zip(selected, weights)
                           if int(e[1]) == bin_index)))
            for bin_index in range(upper)
        ]

    def test_channels_preserve_integral_and_weighted_errors(self):
        result = fill_1D_histogram_simple(
            self.df, self.df, {1: "one", 7: "seven", 3: "other", 0: "Data"},
            self.model, "cut", "true", scaling_factor=2,
            interference_weighting=True,
        )
        for truth, channel in ((1, "one"), (7, "seven")):
            for mode, upper in (("full", 2), ("zoom", 1)):
                hist = result["x"][channel][mode]
                for index, (content, error) in enumerate(self.expected(self.events, truth, upper), 1):
                    self.assertAlmostEqual(hist.GetBinContent(index), 2 * content)
                    self.assertAlmostEqual(hist.GetBinError(index), 2 * error)
        self.assertAlmostEqual(result["x"]["MC sum"]["full"].Integral(), 20)
        self.assertEqual(result["x"]["Data"]["full"].Integral(), 0)

    def test_flag_subsets_and_unweighted_mode(self):
        channels = {"true": "Data", "hasKsPM": "yes", "!hasKsPM": "no"}
        weighted = fill_1D_histogram_simple(
            self.df, self.df, channels, self.model, "cut", "true",
            scaling_factor=2, division="tag", interference_weighting=True,
        )
        plain = fill_1D_histogram_simple(
            self.df, self.df, channels, self.model, "cut", "true",
            scaling_factor=2, division="tag",
        )
        for flag, channel in ((True, "yes"), (False, "no")):
            events = [event for event in self.events if event[3] == flag]
            for mode, upper in (("full", 2), ("zoom", 1)):
                hist = weighted["x"][channel][mode]
                for index in range(1, upper + 1):
                    expected = sum(self.expected(events, truth, upper)[index - 1][0]
                                   for truth in (1, 7))
                    expected += sum(e[0] == 3 and int(e[1]) == index - 1 for e in events)
                    self.assertAlmostEqual(hist.GetBinContent(index), 2 * expected)
                self.assertAlmostEqual(hist.Integral(0, hist.GetNbinsX() + 1),
                                       plain["x"][channel][mode].Integral(0, hist.GetNbinsX() + 1))
        self.assertAlmostEqual(weighted["x"]["MC sum"]["full"].Integral(), 20)
        self.assertAlmostEqual(weighted["x"]["Data"]["full"].Integral(), 10)
        self.assertNotAlmostEqual(weighted["x"]["yes"]["full"].GetBinContent(1),
                                  plain["x"]["yes"]["full"].GetBinContent(1))

    def test_zero_weight_with_nonzero_integral_fails(self):
        df = ROOT.RDataFrame(1).Define("mctruth", "1").Define("x", "0.5").Define("Delta_t_MC", "0.")
        with self.assertRaisesRegex(ValueError, "Zerowa całka"):
            fill_1D_histogram_simple(
                df, df, {1: "one"}, self.model, "cut", "true",
                variables=["x"], compute_mc_sum=False, interference_weighting=True,
            )

    def test_selection_and_truth_only_histogram(self):
        result = fill_1D_histogram_simple(
            self.df, self.df, {7: "seven"}, self.model, "cut", "hasKsPM",
            fiducial_filters={"x": "Delta_t_MC < 4"},
            compute_mc_sum=False, interference_weighting=True,
        )
        self.assertNotIn("MC sum", result["x"])
        self.assertAlmostEqual(result["x"]["seven"]["full"].Integral(), 1)
        self.assertAlmostEqual(result["x"]["seven"]["full"].GetBinContent(1), 1)
        self.assertAlmostEqual(result["x"]["seven"]["full"].GetBinContent(2), 0)

    def test_select_individual_truth_in_1d(self):
        for selected in (1, 7):
            with self.subTest(selected=selected):
                result = fill_1D_histogram_simple(
                    self.df, self.df, {1: "one", 7: "seven"},
                    self.model, "cut", "true", variables=["x"],
                    compute_mc_sum=False,
                    interference_weighting={1: selected == 1, 7: selected == 7},
                )
                for truth, channel in ((1, "one"), (7, "seven")):
                    hist = result["x"][channel]["full"]
                    expected = self.expected(self.events, truth, 2)
                    for i in (1, 2):
                        value = expected[i - 1][0] if truth == selected else 2
                        self.assertAlmostEqual(hist.GetBinContent(i), value)

    def test_2d_flag_components_and_axis_ranges(self):
        ys = [0.5, 1.5, 1.5, 0.5, 1.5, 0.5, 0.5, 1.5, 0.5, 1.5]
        modes = {"x_y": {"full": ("full", "full"), "yzoom": ("full", "zoom")}}
        interference = ROOT.KLOE.interference()
        functions = {1: interference.fit_function, 7: interference.fit_function_symmetric}
        for selected in ((), (1,), (7,), (1, 7)):
            with self.subTest(selected=selected):
                histograms = fill_2D_histogram_simple(
                    self.df, self.df, {"true": "Data", "hasKsPM": "yes", "!hasKsPM": "no"},
                    self.model, "cut", [("x", "y")], "true", scaling_factor=2,
                    division="tag", modes_2d=modes,
                    interference_weighting={1: 1 in selected, 7: 7 in selected},
                )["x_y"]
                for flag, channel in ((True, "yes"), (False, "no")):
                    for mode, ymax in (("full", 2), ("yzoom", 1)):
                        hist = histograms[channel][mode]
                        events = [(e, y) for e, y in zip(self.events, ys) if e[3] == flag]
                        scales = {}
                        for truth in selected:
                            group = [e for e, y in events if e[0] == truth]
                            scales[truth] = (len(group) / sum(functions[truth](e[2]) for e in group)
                                             if group else 0)
                        for xbin in (1, 2):
                            for ybin in range(1, ymax + 1):
                                contributions = [
                                    (functions[e[0]](e[2]) * scales[e[0]]
                                     if e[0] in selected else 1)
                                    for e, y in events
                                    if int(e[1]) == xbin - 1 and int(y) == ybin - 1
                                ]
                                self.assertAlmostEqual(hist.GetBinContent(xbin, ybin),
                                                       2 * sum(contributions))
                                self.assertAlmostEqual(hist.GetBinError(xbin, ybin),
                                                       2 * math.sqrt(sum(w * w for w in contributions)))
                        self.assertAlmostEqual(hist.Integral(0, 3, 0, ymax + 1), 2 * len(events))
                self.assertAlmostEqual(histograms["MC sum"]["full"].Integral(), 20)
                self.assertAlmostEqual(histograms["Data"]["full"].Integral(), 10)

    def test_2d_truth_only_filter_and_zero_weight(self):
        hist = fill_2D_histogram_simple(
            self.df, self.df, {7: "seven"}, self.model, "cut", [("x", "y")],
            "hasKsPM", compute_mc_sum=False,
            fiducial_filters={"x_y": "Delta_t_MC < 4"},
            interference_weighting={7: True},
        )["x_y"]["seven"]["full"]
        self.assertAlmostEqual(hist.Integral(), 1)
        self.assertAlmostEqual(hist.GetBinContent(1, 2), 1)
        df = (ROOT.RDataFrame(1).Define("mctruth", "1").Define("x", "0.5")
              .Define("y", "0.5").Define("Delta_t_MC", "0."))
        with self.assertRaisesRegex(ValueError, "Zerowa całka"):
            fill_2D_histogram_simple(
                df, df, {1: "one"}, self.model, "cut", [("x", "y")], "true",
                compute_mc_sum=False, interference_weighting={1: True},
            )

    def test_2d_channels_sum_and_disabled_component(self):
        result = fill_2D_histogram_simple(
            self.df, self.df, {1: "one", 7: "seven", 3: "other", 0: "Data"},
            self.model, "cut", [("x", "y")], "true", scaling_factor=2,
            interference_weighting={1: True, 7: False},
        )["x_y"]
        one = result["one"]["full"]
        seven = result["seven"]["full"]
        self.assertAlmostEqual(one.Integral(), 8)
        self.assertAlmostEqual(seven.Integral(), 8)
        self.assertAlmostEqual(seven.GetBinContent(1, 2), 2)
        self.assertAlmostEqual(seven.GetBinContent(2, 1), 2)
        self.assertNotAlmostEqual(one.GetBinContent(1, 1), 2)
        for xbin in (1, 2):
            for ybin in (1, 2):
                self.assertAlmostEqual(
                    result["MC sum"]["full"].GetBinContent(xbin, ybin),
                    sum(result[channel]["full"].GetBinContent(xbin, ybin)
                        for channel in ("one", "seven", "other")),
                )

    def test_invalid_weighting_configuration(self):
        for config in ({1: "true"}, {3: True}, {"1": True}, None, 1):
            with self.subTest(config=config), self.assertRaises(ValueError):
                interference_weighting_channels(config)

    def test_flow_bins_including_2d_corners_and_empty_visible_range(self):
        df = (
            ROOT.RDataFrame(4)
            .Define("mctruth", "1")
            .Define("x", "std::array<double, 4>{-1., 0.5, 2., -1.}[rdfentry_]")
            .Define("y", "std::array<double, 4>{-1., 2., 0.5, 2.}[rdfentry_]")
            .Define("Delta_t_MC", "std::array<double, 4>{1., 2., 3., 4.}[rdfentry_]")
        )
        interference = ROOT.KLOE.interference()
        weights = [interference.fit_function(dt) for dt in (1., 2., 3., 4.)]
        factor = 4 / sum(weights)
        one = fill_1D_histogram_simple(
            df, df, {1: "one"}, self.model, "cut", "true", variables=["x"],
            scaling_factor=3, interference_weighting={1: True},
        )["x"]["one"]["full"]
        self.assertAlmostEqual(one.Integral(0, 3), 12)
        self.assertAlmostEqual(one.GetBinContent(0), 3 * factor * (weights[0] + weights[3]))
        self.assertAlmostEqual(one.GetBinContent(3), 3 * factor * weights[2])
        two = fill_2D_histogram_simple(
            df, df, {1: "one"}, self.model, "cut", [("x", "y")], "true",
            scaling_factor=3, interference_weighting={1: True},
        )["x_y"]["one"]["full"]
        self.assertAlmostEqual(two.Integral(), 0)
        self.assertAlmostEqual(two.Integral(0, 3, 0, 3), 12)
        for xbin, ybin, weight in ((0, 0, weights[0]), (1, 3, weights[1]),
                                   (3, 1, weights[2]), (0, 3, weights[3])):
            self.assertAlmostEqual(two.GetBinContent(xbin, ybin), 3 * factor * weight)
            self.assertAlmostEqual(two.GetBinError(xbin, ybin), 3 * factor * weight)

    def test_zero_weight_only_in_flow_bins_fails(self):
        df = (ROOT.RDataFrame(1).Define("mctruth", "1").Define("x", "-1.")
              .Define("y", "3.").Define("Delta_t_MC", "0."))
        with self.assertRaisesRegex(ValueError, "Zerowa całka"):
            fill_1D_histogram_simple(
                df, df, {1: "one"}, self.model, "cut", "true",
                variables=["x"], compute_mc_sum=False, interference_weighting=True,
            )
        with self.assertRaisesRegex(ValueError, "Zerowa całka"):
            fill_2D_histogram_simple(
                df, df, {1: "one"}, self.model, "cut", [("x", "y")], "true",
                compute_mc_sum=False, interference_weighting=True,
            )


if __name__ == "__main__":
    unittest.main()
