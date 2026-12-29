"""Post-hoc breakdown by font and raster scale. Keep the original ranking in every batch."""
from collections import Counter, defaultdict
from zipfile import ZipFile
from compare import HERE, load_model, scores, BATCHES, FORMATS
from diagnostics import METHODS, records
from replay import F, M, ARCHIVE, Observation, batch, collect, parse, write


def measure(label, n, obs, gold, truth, model, data):
    _, rem = collect(obs, gold, n, METHODS, scores(obs, model))
    first, second = ({i for i,f in rem[m]} for m in METHODS)
    failures = {i for i,f in obs.a if obs.a[i,f] != gold[i,f]}
    for r in truth:
        i = r["id"]
        c = data[label,r["font"],r["scale"]]
        c.update(dict(documents=1, initial=int(i in failures), rule=int(i in first),
                      model=int(i in second), better=int(i in first-second),
                      worse=int(i in second-first), number_errors=int(obs.a[i,"number"]!=gold[i,"number"])))


def main():
    data = defaultdict(Counter)
    weights = load_model()
    with ZipFile(ARCHIVE) as ar:
        for i in range(24,56):
            obs, gold, truth = batch(i,ar)
            group = "test" if i<48 else "fonts" if i<52 else "shift" if i<55 else "both"
            measure(group, i, obs, gold, truth, weights, data)
    with ZipFile(HERE/"pairs.zip") as src:
        for fmt in FORMATS:
            for n in BATCHES:
                prefix = f"{fmt}{n:02}"
                obs = Observation(records(src,prefix,"rapid"),records(src,prefix,"tesseract"),250)
                truth = records(src,prefix,"gold")
                gold = {(r["id"],f):parse(f,r[f]) for r in truth for f in F}
                measure(fmt, n, obs, gold, truth, weights, data)
    result = [dict(group=k[0], font=k[1], scale=k[2], **data[k]) for k in sorted(data)]
    write(HERE/"strata.csv",result)


if __name__=="__main__":
    main()

