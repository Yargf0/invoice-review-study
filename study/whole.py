"""Read the same 200 whole-page JPEGs with a local OpenAI-compatible vision server."""
import argparse, base64, csv, json, time, urllib.request, urllib.error, re
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

PROMPT=("Read this Russian invoice. Return only a single JSON array of 5 strings, in this order: "
        "invoice number, invoice date DD.MM.YYYY, amount before VAT (Без НДС), VAT amount (НДС, not the rate), "
        "total due (К оплате). Use decimal point and two decimals for money, no grouping, no currency, "
        "no labels. If unreadable return an empty string in that position. Do not recalculate.")

def sample():
    count=Counter()
    with open("gold.csv",encoding="utf-8-sig") as file:
        for r in csv.DictReader(file):
            k=r["font"],r["scale"]
            count[k]+=1
            if count[k]<=10: yield r["id"]
    assert len(count)==20 and set(count.values())=={50}

def fetch(url,body=None):
    req=urllib.request.Request(url,None if body is None else json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=120) as s:return json.load(s)
    except urllib.error.HTTPError as e:
        raise RuntimeError((e.code,e.read(200)))

def run(args):
    addr="http://127.0.0.1:"+args.port+"/v1/"
    model=fetch(addr+"models")["data"][0]["id"]
    def read(entry):
        sid,data=entry
        image=base64.b64encode(data).decode()
        msg=[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+image}},{"type":"text","text":PROMPT}]
        req=dict(model=model,temperature=0,seed=0,max_tokens=120,messages=[dict(role="user",content=msg)],chat_template_kwargs={"enable_thinking":False})
        start=time.monotonic()
        resp=fetch(addr+"chat/completions",req)
        ans=resp["choices"][0]["message"].get("content") or ""
        raw=re.search(r"\[[^\[\]]*\]",ans)
        try:
            values=json.loads(raw[0]) if raw else []
        except ValueError:values=[]
        valid=isinstance(values,list) and len(values)==5 and all(isinstance(v,str) for v in values)
        return dict(id=sid,values=values if valid else [""]*5,valid=valid,seconds=round(time.monotonic()-start,4),
                    tokens=resp.get("usage",{}).get("completion_tokens"),raw=ans)
    if args.smoke:
        print(model,read(("pilot",Path("pilot.jpg").read_bytes())))
        return
    f=Path(args.output+".jsonl")
    done={json.loads(s)["id"] for s in f.read_text().splitlines()} if f.exists() else set()
    with ZipFile("pages.zip") as z:
        jobs=[(i,z.read(i+".jpg")) for i in sample() if i not in done]
    print(model,len(jobs),flush=True)
    with ThreadPoolExecutor(args.workers) as pool, f.open("a",encoding="utf-8") as out:
        for i,row in enumerate(pool.map(read,jobs),1):
            print(json.dumps(row,ensure_ascii=False),file=out,flush=True)
            if i%20==0:print(model,i,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("port")
    p.add_argument("output")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
