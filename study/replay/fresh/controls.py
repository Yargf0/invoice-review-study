"""Retrospective controls. No parameter tuning, refit on the original training split only."""
import sys
import csv
from collections import Counter
import numpy as np
from zipfile import ZipFile
from compare import HERE, load_model, scores, BATCHES, FORMATS
from diagnostics import records
from learned import TRAIN, features, NAMES
from replay import F, M, ARCHIVE, Observation, batch, collect, parse, review, write, outcome, bootstrap

# Exclude an input channel completely for each of the four refits.
EXCLUDE = {"no_type": F, "no_aux": ("second", "absent", "disagree"),
           "no_balance": ("broken",), "no_height": ("height",)}


def train(src):
    X, y = [], []
    for i in TRAIN:
        obs, gold, _ = batch(i,src)
        for k in sorted(obs.a):
            if obs.a[k] is not None:
                X.append(features(obs, k))
                y.append(int(obs.a[k] != gold[k]))
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    mu, sd = X[:,1:3].mean(axis=0), X[:,1:3].std(axis=0)
    X[:,1:3] = (X[:,1:3]-mu)/sd
    models = {}
    for tag, names in {**EXCLUDE, "all":()}.items():
        keep = np.array([n not in names for n in NAMES])
        a = X[:,keep]
        beta = np.zeros(a.shape[1])
        reg = np.eye(len(beta))
        reg[0,0] = 0
        beta[0] = np.log(y.mean()/(1-y.mean()))

        def loss(u):
            z = a@u
            return np.sum(np.logaddexp(0.,z)-y*z) + 0.5*u@reg@u

        for _ in range(80):
            z = a@beta
            p = np.exp(-np.logaddexp(0.,-z))
            g = a.T@(p-y)+reg@beta
            h = (a.T*(p*(1-p)))@a+reg
            d = np.linalg.solve(h,g)
            if g@d < 1e-12:
                break
            c, old = 1., loss(beta)
            while loss(beta-c*d)>old-1e-4*c*(g@d):
                c *= .5
                if c<1e-10:
                    raise RuntimeError(tag)
            beta -= c*d
        else:
            raise RuntimeError("no convergence")
        b = np.zeros(len(NAMES))
        b[keep] = beta
        models[tag]=(b,mu,sd)
    assert np.allclose(load_model()[0],models["all"][0],rtol=0,atol=1e-6)
    return {k:v for k,v in models.items() if k!="all"}


def rule(obs, early_number):
    # Ties use the same primary confidence and page/field order as the base rule.
    def level(k,bad):
        diff = obs.differs(k)
        if early_number and k[1]=="number" and diff:
            return 4
        return 3 if bad else 2 if diff else 1
    return {(k,w):level(k,w) for k in obs.a for w in (False,True)}


def measure(obs, gold, group, n, models, rows):
    ranks = {"balance":rule(obs,False), "numbers_first":rule(obs,True)}
    for label,model in models.items():
        ranks[label]=scores(obs,model)
    ranks["risk"]=scores(obs,load_model())
    for name,r in ranks.items():
        path=review(obs,"trained_update",100,gold.__getitem__,r)
        if name=="balance":
            assert path==review(obs,"adaptive",100,gold.__getitem__)
        stats, _ = outcome(obs,gold,path)
        rows.append(dict(group=group,batch=n,mode=name,**stats))


def main():
    rows=[]
    with ZipFile(ARCHIVE) as ar:
        models=train(ar)
        for i in range(24,56):
            obs,gold,_=batch(i,ar)
            group="test" if i<48 else "fonts" if i<52 else "shift" if i<55 else "both"
            measure(obs,gold,group,i,models,rows)
    with ZipFile(HERE/"pairs.zip") as src:
        for fmt in FORMATS:
            for n in BATCHES:
                prefix = f"{fmt}{n:02}"
                obs = Observation(records(src,prefix,"rapid"),records(src,prefix,"tesseract"),250)
                gold = {(r["id"],f):parse(f,r[f]) for r in records(src,prefix,"gold") for f in F}
                measure(obs,gold,fmt,n,models,rows)
    write(HERE/"controls_by_batch.csv",rows)
    result=[]
    for group in dict.fromkeys(r["group"] for r in rows):
        for method in dict.fromkeys(r["mode"] for r in rows):
            samples=[r for r in rows if r["group"]==group and r["mode"]==method]
            result.append(dict(group=group,mode=method,**{k:sum(r[k] for r in samples)
                                                         for k in list(rows[0])[3:]}))
    write(HERE/"controls.csv",result)
    intervals=[]
    for group in ("test","dot","comma"):
        def counts(mode):
            return [r["bad"] for r in rows if r["group"]==group and r["mode"]==mode]
        delta=[a-b for a,b in zip(counts("numbers_first"),counts("risk"),strict=True)]
        mean, low, high=bootstrap(delta)
        intervals.append(dict(group=group,base="numbers_first",other="risk",
                              mean=mean,low=low,high=high))
    write(HERE/"control_intervals.csv",intervals)


if __name__=="__main__":
    main()

