"""The three statistics of Table 2 (bottom) that indicate, before training, whether optical prototypes can help a weak
class against the class it is most often confused with (paper Sec. 2.4). Computed from the report that
prototypes.compute writes next to the prototype file (frozen features, validation tokens):

- separation ratio: angle between the two classes' optical prototypes / angle between their SAR prototypes
  (do optical features separate classes that SAR conflates?);
- reachability: share of the weak class's SAR tokens whose nearest optical prototype is its own
  (do SAR tokens start close to the correct anchor?);
- precision: share of the SAR tokens nearest the weak class's optical prototype that belong to the class
  (does the anchor attract tokens of other classes?).

    python -m sar_optical_prototype.prototypes.criteria results/prototypes/earthmiss_web_l23.json Agricultural Barren
"""

import argparse
import json
from pathlib import Path


def criteria(report, weak, confused):
    classes = report["classes"]
    w, c = classes.index(weak), classes.index(confused)
    conf = report["confusion"]["sar_to_optical"]
    column = sum(row[w] for row in conf)
    return {"weak": weak, "confused": confused,
            "angle_optical": report["angles"]["optical"][w][c], "angle_sar": report["angles"]["sar"][w][c],
            "separation_ratio": round(report["angles"]["optical"][w][c] / report["angles"]["sar"][w][c], 2),
            "reachability": round(100 * conf[w][w] / sum(conf[w]), 1),
            "precision": round(100 * conf[w][w] / column, 1) if column else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", help="the .json written next to a prototype file")
    ap.add_argument("weak")
    ap.add_argument("confused")
    args = ap.parse_args(argv)
    print(json.dumps(criteria(json.loads(Path(args.report).read_text()), args.weak, args.confused), indent=1))


if __name__ == "__main__":
    main()
