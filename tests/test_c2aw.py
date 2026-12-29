from evaluation import c2aw as a

def test_coverage_and_overlap():
    assert len(a.REGIONS)==4 and a.REGIONS[0][0]==0 and a.REGIONS[-1][2]==3840
    assert all(r-l==b-t==1280 for l,t,r,b in a.REGIONS)
    assert all(i[2]>j[0] for i,j in zip(a.REGIONS,a.REGIONS[1:]))

def test_map_and_seams():
    assert a.map_box([20,20,40,40],a.REGIONS[1])==[916,404,936,424]
    assert a.map_box([0,20,40,40],a.REGIONS[0])==[0,404,40,424]
    assert a.map_box([0,20,40,40],a.REGIONS[1]) is None
    assert a.map_box([20,0,40,40],a.REGIONS[1]) is None

def test_duplicate_and_ball_max():
    rows=[
      [["player",[1000,100,1100,300],.7],["basketball",[500,500,530,530],.4]],
      [["player",[104,100,204,300],.8],["basketball",[300,500,330,530],.6]],
      [],[]]
    assert a.combine(rows,"player")==[[[1000,484,1100,684],.8]]
    assert a.combine(rows,"basketball")==[[[1196,884,1226,914],.6]]

