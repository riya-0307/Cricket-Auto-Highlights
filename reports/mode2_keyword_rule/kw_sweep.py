import sys, io, contextlib, json, runpy
sys.path.insert(0, "."); import mode2
WORD = r"W[I1ÌÍÏÇ]?[CÇ]?K[LI]?ET|[A-Z]?[NW][I1Ç][CÇ]K[EL]|ICKET|WIC[KN]|\bCAUGHT\b|\bBOWLED\b|\bLBW\b|STUMPED|RUN[- ]?OUT"
V = {"word+card 95-200": (WORD + "|" + mode2.NEWBAT, (95, 200), 150),
     "word only 95-200": (WORD, (95, 200), 150),
     "card only 95-200": (mode2.NEWBAT, (95, 200), 150),
     "word+card 105-180": (WORD + "|" + mode2.NEWBAT, (105, 180), 150),
     "word+card 95-200, within 60s": (WORD + "|" + mode2.NEWBAT, (95, 200), 60)}
for name, (rx, gap, look) in V.items():
    mode2.WKWORD = rx; mode2.KWRULE.update(on=True, gap=gap, look=look)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): runpy.run_path(sys.argv[1], run_name="x")
    d = json.loads(buf.getvalue().strip().splitlines()[-1])
    print(f"{name:32s} val {d['val']['WICKET'][:5]} test {d['test']['WICKET'][:5]} | false val {d['val']['false']} test {d['test']['false']} train {d['train']['false']}")
