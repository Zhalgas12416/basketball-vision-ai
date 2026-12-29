"""C2AN: build an offline view of existing C2V proposals and separate crop reports."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = "3521dab78d805842bd2df71ce624f3f60c99ebf165b13a1c41faf5c4ec0cb583"
REPORTS = {
    "aj": "8b2a4c2a1bc615296a4a71225fe8674034aebed2ed85a5c5ad9670fddbad112f",
    "al": "6ce6a1ae149aadfbd9c9c38e0a439e1d2422f6b6a6dc5a679f7de6a58ac28d92",
    "am": "013718d32ce542191ae682b256e4f5f337dbd3a412627abe1b7fe66d7d4aea8e",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, pin):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked asset: {path.name}")
    data = path.read_bytes()
    if digest(data) != pin:
        raise ValueError(f"Hash mismatch: {path.name}")
    return data


def clips(folder, pin):
    receipt = json.loads(checked(folder/"receipt.json", pin))
    panel = json.loads((folder/"panel.json").read_bytes())
    canonical = json.dumps(panel, sort_keys=True, separators=(",", ":")).encode()
    if digest(canonical) != receipt["panel_sha256"] or panel["fps"] != 30:
        raise ValueError("C2V panel mismatch")
    cases = panel["cases"]
    if len(cases) != 12 or len(receipt["clips"]) != 12:
        raise ValueError("Incomplete queue")
    for i, case in enumerate(cases, 1):
        name = f"shot-{i:03}.mp4"
        if case["clip"] != name:
            raise ValueError("Unexpected clip or order")
        asset = receipt["clips"][name]
        if (asset["width"], asset["height"], asset["frames"]) != (
                1920, 1080, case["clip_last"] - case["clip_first"] + 1):
            raise ValueError("Clip metadata mismatch")
        checked(folder/name, asset["sha256"])
    return cases


def metric_row(label, report):
    c = report["counts"]["0.35"]
    def count(kind, field):
        return c.get(f"old_positive:{kind}:{field}", 0)
    if (count("visible", "N"), count("partial", "N"), c["verified_background:absent:N"]) != (460, 29, 20):
        raise ValueError("Unexpected evaluation cohort")
    partial = count("partial", "TP")
    tp = count("visible", "TP") + partial
    alarms = c.get("verified_background:absent:FP", 0)
    fp = count("visible", "FP") + count("partial", "FP") + alarms
    return (f"<tr><th>{label}</th><td>{tp}/489 <small>{tp/489:.1%}</small></td>"
            f"<td>{tp}/{tp+fp} <small>{tp/(tp+fp):.2%}</small></td>"
            f"<td>{fp}</td><td>{partial}/29</td><td>{alarms}/20</td></tr>")


def build(root=ROOT):
    out = root/"runs/c2an/index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Invalidate only our generated entry before checking inputs.
    out.unlink(missing_ok=True)
    folder = root.parent/"c2v/runs/c2v/review"
    cases = clips(folder, RECEIPT)
    reports = {k: json.loads(checked(root.parent/f"c2{k}/runs/c2{k}/trial/report.json", pin))
               for k, pin in REPORTS.items()}
    arms = [("AJ · Control", reports["aj"]["control"]),
            ("AJ · Added labels", reports["aj"]["treatment"]),
            ("AL · Masked", reports["al"]["masked"]),
            ("AM · Quarter", reports["am"]),
            ("AL · Full", reports["al"]["complete"])]
    rows = "".join(metric_row(*arm) for arm in arms)
    links = []
    for i, case in enumerate(cases, 1):
        url = Path(os.path.relpath(folder/case["clip"], out.parent)).as_posix()
        seconds = case["evidence_first"] / 30
        duration = (case["clip_last"] - case["clip_first"] + 1) / 30
        links.append(f'<a href="{url}" data-mark="{(case["evidence_first"]-case["clip_first"])/30:.4f}">'
                     f'<b>{i:02}</b> {int(seconds//60):02}:{seconds%60:04.1f} <span>{duration:.1f}s</span></a>')
    page = (ROOT/"evaluation/local_demo.html").read_text(encoding="utf-8-sig")
    page = page.replace("{{links}}", "".join(links)).replace("{{rows}}", rows)
    temp = out.with_suffix(".tmp")
    temp.write_text(page, encoding="utf-8")
    temp.replace(out)
    return out


if __name__ == "__main__":
    print(build())
