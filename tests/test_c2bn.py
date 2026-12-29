from evaluation.c2bn import near_far, static_match, reject

def row(n,box):
    return dict(n=n,boxes=[(box,.8)],gate=[0])

def test_boundary_strip():
    assert near_far([3000,80,3050,170])
    assert not near_far([3000,500,3050,650])

def test_static_not_moving():
    box=[3000,80,3050,170]
    assert static_match(box,[3001,80,3051,170])
    assert not static_match(box,[3100,80,3150,170])

def test_recurrence_requires_span():
    box=[3000,80,3050,170]
    assert reject(row(1,box),0,[row(1+i*40,box) for i in range(10)])
    assert not reject(row(1,box),0,[row(1+i,box) for i in range(10)])
    assert not reject(row(1,box),0,[row(1+i*40,[3000+i*100,80,3050+i*100,170]) for i in range(10)])
