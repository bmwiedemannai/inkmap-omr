"""reader_train.load_index finds the strips of pages with six-digit numbers."""
import json
import os

from inkmap_omr import reader_train as TR
from inkmap_omr import reader_tokens as T


def test_strip_page():
    assert TR.strip_page("p20001-0.npz") == 20001
    assert TR.strip_page("p150001-0.npz") == 150001
    assert TR.strip_page("p100000-3.npz") == 100000


def test_load_index_six_digit_pages(tmp_path):
    tok = [t for t in T.VOCAB][:4]
    os.mkdir(tmp_path / "strips")
    meta = {}
    with open(tmp_path / "labels-0of1.jsonl", "w") as f:
        for page in (20001, 150001, 150020):
            f.write(json.dumps({"page": page, "staves": [
                {"tokens": tok, "src": "random"}]}) + "\n")
            name = f"p{page}-0.npz"
            open(tmp_path / "strips" / name, "w").close()
            meta[name] = [[100, True]]
    json.dump(meta, open(tmp_path / "meta.json", "w"))
    items = TR.load_index(str(tmp_path), 448)
    assert sorted(it[2] for it in items) == [20001, 150001, 150020]
    assert TR.load_index.stat["strips"] == 3
