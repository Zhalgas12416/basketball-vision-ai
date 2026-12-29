from evaluation import c2ba as a


def test_max_cardinality_can_reassign():
    # Flexible prediction overlaps both references; exclusive one overlaps only first.
    refs = [[0,0,10,10],[4,0,14,10]]
    boxes = [[2,0,12,10],[0,0,10,10]]
    assert a.ceiling(refs,boxes) == 2
    assert a.ceiling(refs,boxes[:1]) == 1
    assert a.ceiling(refs,[]) == 0


def test_duplicate_not_multiple_hits():
    refs = [[0,0,10,10],[20,0,30,10]]
    assert a.ceiling(refs,[refs[0],refs[0]]) == 1
    assert a.ceiling(refs,[refs[0],refs[1]]) == 2


def test_audit_separates_wrong_winner_and_seam_loss():
    refs={1:{0:('player',[0,0,10,10]),10:('BALL',[20,20,24,24])}}
    rows=[(1,[[('player',[0,0,10,10],.8),('basketball',[20,20,24,24],.5),('basketball',[80,80,84,84],.9)]])]
    region=(0,0,100,100)
    def merger(tiles,lab):
        if lab=='basketball':return [([80,80,84,84],.9)]
        return []
    got=a.audit(rows,refs,[region],lambda b,r:b,merger)
    assert got['ball_before_seam']==got['ball_after_seam']==1
    assert got['ball_winner']==0
    assert got['player_pre_seam_max']==got['player_post_seam_max']==1
    assert got['player_post_nms_max']==0
    got=a.audit(rows,refs,[region],lambda b,r:None,merger)
    assert got['ball_before_seam']==1 and got['ball_after_seam']==0
