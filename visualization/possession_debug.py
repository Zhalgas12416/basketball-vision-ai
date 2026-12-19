"""Local possession review, including abstentions and unlabelled frames."""
from fractions import Fraction

import av
import cv2
import numpy as np

from events.ball_player_association import sources


def render(path, out, frames, rows, groups):
    ink, amber, teal, red = (230,235,237), (60,183,255), (185,231,75), (80,80,255)
    clock = Fraction(1,90000)
    target = out/"annotated_possession.mp4"
    with av.open(str(target),"w") as dst:
        rate = (len(rows)-1)/(rows[-1]["timestamp_s"]-rows[0]["timestamp_s"])
        stream = dst.add_stream("libx264", rate=Fraction(rate).limit_denominator(1000))
        stream.width, stream.height, stream.pix_fmt = 1920, 900, "yuv420p"
        stream.codec_context.options = {"preset":"veryfast","crf":"19"}
        stream.codec_context.time_base = clock
        for image, f, row, group in zip(sources(path,frames),frames,rows,groups,strict=True):
            canvas = np.full((900,1920,3),(37,26,16),np.uint8)
            canvas[:,:1440] = cv2.resize(image,(1440,900))
            def xy(x,y):
                return int(1440*x/image.shape[1]),int(900*y/image.shape[0])
            def text(x,y,s,col=ink,size=.65):
                cv2.putText(canvas,s,(x,y),0,size,col,1,cv2.LINE_AA)
            for p in f["people"]:
                x,y,r,b = p["box"]
                a,z = xy(x,y)
                color = amber if p["official"] else teal if p["id"]==row["controller"] else ink
                cv2.rectangle(canvas,(a,z),xy(r,b),color,1)
                text(a,z-6,p["id"]+" / "+("REF" if p["official"] else p["team"] or "?"),color,.47)
            if f["raw_u"] is not None:
                cv2.drawMarker(canvas,xy(f["raw_u"],f["raw_v"]),amber,cv2.MARKER_CROSS,24,2)
            if f["u"] is not None:
                ball = xy(f["u"],f["v"])
                for j,p in enumerate(group[:3]):
                    x,y,r,b = p["bounds"]
                    color = teal if j==0 else (160,130,100)
                    cv2.line(canvas,ball,xy((x+r)/2,y+.36*(b-y)),color,1)
                    for k in range(2):
                        if "wx"+str(k) in p:
                            cv2.circle(canvas,xy(p["wx"+str(k)],p["wy"+str(k)]),4,amber,1)
                cv2.circle(canvas,ball,10,teal if f["accepted"] else amber,2)
            text(1465,55,"POSSESSION REVIEW",teal,.85)
            text(1465,100,f'Frame {row["frame_id"]}     {row["timestamp_s"]:.3f} s')
            text(1465,160,row["state"],teal,.85)
            text(1465,200,"Track   "+(row["controller"] or "unassigned"))
            text(1465,240,row["reason"],amber)
            text(1465,280,f'Score   {str(row["confidence"])[:5]}     gap {row["gap_s"]} s')
            text(1465,340,"Ball   "+row["provenance"])
            text(1465,380,"+ raw    o estimate    dots: wrist proxy",amber,.54)
            text(1465,445,"Rank     Track            Cost (lower wins)",ink,.55)
            for j,p in enumerate(group[:4]):
                text(1465,480+j*36,f'{j+1}          {p["id"]:<12}  {p["cost"]:.3f}',teal if not j else ink)
            text(1465,660,"Visual reference",teal)
            text(1465,700,row["reference"]+"  "+(row["subject"] or ""))
            text(1465,745,row["verdict"],red if row["verdict"] in ("miss","wrong") else ink)
            text(1465,815,"Baseline   "+row["baseline_state"])
            frame = av.VideoFrame.from_ndarray(canvas,format="bgr24")
            frame.pts = round((row["timestamp_s"]-rows[0]["timestamp_s"])/clock)
            frame.time_base = clock
            dst.mux(stream.encode(frame))
        dst.mux(stream.encode())
    with av.open(str(target)) as video:
        if sum(1 for _ in video.decode(video=0)) != len(frames):
            raise ValueError("Incomplete output")


def plots(out, rows, groups, metrics):
    from PIL import Image, ImageDraw, ImageFont
    colors = ["#19b9a5","#ee9838","#ce4e73"]
    font = ImageFont.load_default(size=17)
    times = [r["timestamp_s"] for r in rows]
    def chart(name, title, series, limit, axis="Source time (s)", xs=times):
        im = Image.new("RGB",(1250,390),"#111f31")
        draw = ImageDraw.Draw(im)
        draw.text((50,12),title,font=font,fill="white")
        for j in range(6):
            y = 315-46*j
            draw.line((75,y,1200,y),fill="#324557")
            draw.text((12,y-8),f"{limit*j/5:.2f}",font=font)
            draw.text((65+j*225,327),f"{xs[0]+j*(xs[-1]-xs[0])/5:.2f}",font=font)
        draw.text((535,355),axis,font=font)
        for j,(key,values) in enumerate(series.items()):
            color = colors[j]
            draw.text((80+j*365,48),key,fill=color,font=font)
            last = None
            for t,v in zip(xs,values,strict=True):
                if v is None:
                    last = None
                    continue
                point = (75+1125*(t-xs[0])/(xs[-1]-xs[0]),315-230*min(v,limit)/limit)
                if last:
                    draw.line((last,point),fill=color,width=2)
                draw.ellipse((point[0]-2,point[1]-2,point[0]+2,point[1]+2),fill=color)
                last = point
        im.save(out/(name+".png"))
    chart("confidence","Possession evidence (heuristic score)",{"Evidence":[r["confidence"] for r in rows]},1)
    chart("competition","Association cost, clipped at 1",{
        name:[g[i]["cost"] if len(g)>i else None for g in groups]
        for i,name in enumerate(("Best","Runner-up"))},1)
    chart("separation","Nearest candidate chest distance, clipped at 2",{
        "Body heights":[g[0]["chest"] if g else None for g in groups]},2)
    chart("intervals","Player control intervals | reference gaps are unscored",{
        "Visual control (upper band)":[None if r["reference"]=="UNKNOWN" else 2+int(r["reference"]=="CONTROL") for r in rows],
        "Confirmed (lower band)":[int(r["state"]=="PLAYER_CONTROL") for r in rows],
        "Retained only":[.5 if r["state"]=="CONTROL_GRACE" else None for r in rows]},3)
    chart("reliability","Evidence calibration | occupied bins only",{
        "Ideal":[0,1], "Observed":[None,None]},1,"Mean score",[0,1])
    im = Image.open(out/"reliability.png")
    draw = ImageDraw.Draw(im)
    for b in metrics["reliability"]:
        x,y = 75+1125*b["mean"],315-230*b["actual"]
        draw.ellipse((x-5,y-5,x+5,y+5),fill=colors[1])
        draw.text((x+6,y),str(b["n"]),font=font)
    im.save(out/"reliability.png")
