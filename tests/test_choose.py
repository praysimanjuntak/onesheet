import json

import numpy as np
import pytest

from choose import choices, choose


def test_links_have_real_endpoint_ids_and_ties_never_join(tmp_path):
    triples = np.array(
        [
            [[11, 15, 23], [26, 15, 23], [23, 15, 32]],
            [[11, 15, 23], [23, 15, 32], [26, 15, 23]],
            [[11, 15, 23], [26, 15, 23], [11, 30, 23]],
            [[11, 15, 23], [11, 15, 35], [11, 15, 11]],
        ],
        float,
    )
    ct = np.broadcast_to(
        (np.arange(19)[:, None, None] % 9 < 4).astype("u1") * 170, (4, 3, 19, 19, 19)
    )
    data = tmp_path / "triples.npz"
    output = tmp_path / "decisions"
    np.savez(data, xyz=triples, ct=ct)
    choose(data, output)
    with np.load(output / "choices.npz") as result:
        assert result["choice"].tolist() == [1, 2, 0, 0]
        assert result["passed"][2:].tolist() == [[True, True], [False, False]]
    cols = json.loads((output / "onesheet_links.json").read_text())["collections"]
    assert len(cols) == 2 and cols["2"]["points"]["3"]["p"] == [26, 15, 23]
    np.savez(data, xyz=triples, ct=ct, prior=[2, 0, 1, 2])
    choose(data, tmp_path / "hybrid")
    with np.load(tmp_path / "hybrid/choices.npz") as result:
        assert result["choice"].tolist() == [1, 0, 1, 2]
    with pytest.raises(FileExistsError):
        choose(data, output)
    with pytest.raises(ValueError):
        choices(triples, ct[..., 1:])
    triples[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        choices(triples, ct)
