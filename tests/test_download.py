"""Exercise the data cache without using the public dataset or the network."""
import hashlib
import urllib.error
from pathlib import Path

import pytest

from demand import data

CSV = b"date,store,item,sales\n2017-01-01,1,7,4\n"


@pytest.mark.parametrize("failure", ["interrupted", "corrupt"])
def test_failed_first_download_can_be_retried(tmp_path, monkeypatch, failure):
    target = tmp_path / "cache" / "train.csv"
    monkeypatch.setattr(data, "SHA256_PREFIX", hashlib.sha256(CSV).hexdigest()[:16])
    attempts = []

    def retrieve(url, filename):
        attempts.append(url)
        if len(attempts) == 1:
            Path(filename).write_bytes(CSV[:8])
            if failure == "interrupted":
                raise urllib.error.ContentTooShortError("transfer cut short", None)
        else:
            Path(filename).write_bytes(CSV)

    monkeypatch.setattr(data.urllib.request, "urlretrieve", retrieve)
    error = urllib.error.ContentTooShortError if failure == "interrupted" else ValueError
    with pytest.raises(error):
        data.download(target)
    assert list(target.parent.iterdir()) == []

    assert data.load(target).sales.tolist() == [4]
    assert target.read_bytes() == CSV
    assert data.download(target) == target
    assert attempts == [data.SOURCE, data.SOURCE]


def test_bad_preexisting_file_is_not_replaced(tmp_path, monkeypatch):
    target = tmp_path / "train.csv"
    target.write_bytes(b"user supplied")
    monkeypatch.setattr(data.urllib.request, "urlretrieve", lambda *args: pytest.fail("unexpected download"))
    with pytest.raises(ValueError, match="wrong or corrupted file"):
        data.download(target)
    assert target.read_bytes() == b"user supplied"
    assert list(tmp_path.iterdir()) == [target]
