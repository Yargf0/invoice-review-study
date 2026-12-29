"""Trace selected synthetic examples after the experiment. Field ranks start at one."""
from zipfile import ZipFile
from replay import ARCHIVE, F, ROOT, batch, review, write


def main():
    cases = [(None,"544607"), (0,"982336"), (6,"348152"), (33,"695226")]
    rows = []
    with ZipFile(ARCHIVE) as ar:
        for index,number in cases:
            obs,gold,truth = batch(index, ar if index is not None else None)
            page = next(r["id"] for r in truth if r["number"]==number)
            ranks = {}
            for mode in ("dual","balance","adaptive"):
                order = review(obs, mode, 1000, gold.__getitem__)
                ranks[mode] = {k:i+1 for i,k in enumerate(order)}
            for field in F:
                k = page,field
                rows.append(dict(batch="pilot" if index is None else f"b{index:02}",
                                 id=page, invoice=number, field=field, gold=gold[k], read=obs.a[k],
                                 selected=int(page in obs.selected), secondary=obs.b.get(k),
                                 **{mode:r.get(k) for mode,r in ranks.items()}))
    write(ROOT/"traces.csv",rows)
    print("Positions for",len(cases),"invoices, truncated after 1,000 steps.")


if __name__=="__main__":
    main()

