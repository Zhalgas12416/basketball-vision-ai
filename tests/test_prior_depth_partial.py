import pytest
torch=pytest.importorskip("torch")
from evaluation.prior_depth_partial import install_checkpoint, summarize


class Mock:
    keys=["head","body"]
    params=[torch.zeros(2),torch.zeros(3)]


def test_exact_keys_and_no_unrequested_change():
    net=Mock()
    install_checkpoint(net,{"head":torch.ones(2)},2)
    assert torch.equal(net.params[0],torch.ones(2))
    assert not net.params[1].any()
    with pytest.raises(ValueError):install_checkpoint(net,{"unrecognized":torch.ones(2)},2)
    with pytest.raises(ValueError):install_checkpoint(net,{"head":torch.ones(3)},3)
    with pytest.raises(ValueError):install_checkpoint(net,{"head":torch.ones(2)},3)


def test_summary_counts_all_sources():
    rows=[dict(group=0,mode="frozen",threshold="0.35",status="none"),
          dict(group=1,mode="deep",threshold="0.35",status="tp"),
          dict(group=2,mode="deep",threshold="0.35",status="fp")]
    r=summarize(rows)
    assert r["totals"]["deep"]["0.35"]=={"tp":1,"fp":1,"none":0}
    assert r["totals"]["frozen"]["0.35"]=={"tp":0,"fp":0,"none":1}
