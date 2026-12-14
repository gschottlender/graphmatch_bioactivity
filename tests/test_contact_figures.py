"""Check the figure-to-ranking mapping without downloading the paper data."""
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
from matplotlib.figure import Figure

from reproducibility.figures import plot_structural_contact_ratios as contacts


def test_contact_figures(tmp_path, monkeypatch):
    source = tmp_path / "contacts"
    output = tmp_path / "figures"
    rankings = {"mean_rank": "Figure_4", "attention": "supplement/Figure_S8",
                "occlusion": "supplement/Figure_S9"}
    frame = pd.MultiIndex.from_product(
        [contacts.TARGETS, contacts.CONTACTS], names=["protein", "kind"]
    ).to_frame(index=False)
    frame["family"] = "PF00001"
    frame["n_ligands"] = 12
    frame["p_holm"] = 0.05
    for index, ranking in enumerate(rankings, 1):
        (source / ranking).mkdir(parents=True)
        frame["hh_over_ll"] = [float(index), 0.0, float("inf"), float("nan")] * len(contacts.TARGETS)
        frame.loc[frame.kind != "hbond", "p_holm"] = 1.0
        frame.to_csv(source / ranking / "statistics.tsv", sep="\t", index=False)

    rendered = {}

    def capture(figure, path, **kwargs):
        rendered[path.relative_to(output).as_posix()] = [t.get_text() for t in figure.axes[0].texts]

    monkeypatch.setattr(Figure, "savefig", capture)
    contacts.draw(source, output)
    assert len(rendered) == 9
    for index, stem in enumerate(rankings.values(), 1):
        for extension in ("pdf", "svg", "png"):
            labels = rendered[f"{stem}.{extension}"]
            for value in (f"{index:.2f}×*", "0.00×", "LRF = 0", "—"):
                assert labels.count(value) == len(contacts.TARGETS)

    frame.iloc[1:].to_csv(source / "mean_rank" / "statistics.tsv", sep="\t", index=False)
    with pytest.raises(ValueError, match="mean_rank"):
        contacts.draw(source, output)
